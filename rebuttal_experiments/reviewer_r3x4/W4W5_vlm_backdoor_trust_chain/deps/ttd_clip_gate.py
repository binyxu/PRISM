#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, os, sys, time, logging, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import open_clip
import pandas as pd

sys.path.append(os.getcwd())
# ===== BackdoorBench imports =====
from defense.base import defense
from utils.aggregate_block.fix_random import fix_random
from utils.aggregate_block.model_trainer_generate import generate_cls_model
from utils.aggregate_block.dataset_and_transform_generate import get_input_shape, get_num_classes, get_transform
from utils.aggregate_block.train_settings_generate import argparser_criterion
from utils.trainer_cls import Metric_Aggregator, general_plot_for_epoch
from utils.save_load_attack import load_attack_result, save_defense_result
from utils.prompt_template import dataset_prompts

import torch, torch.nn as nn, torch.nn.functional as F
from collections import deque


class OnlineTTGate:
    def __init__(self, strong_model, clip_model, text_features, preprocess_for_clip,
                 num_classes, device="cuda",
                 gamma=2.0,  # 这里的 Gamma 现在是"标称 Gamma" (Target Z-Score)
                 guard_min_share=1e-3,
                 da_alpha=0.01, da_beta=1.0,
                 use_online_ema=True,
                 backend: str = "clip",
                 use_proto_refinement=True,
                 text_anchor_weight=0.5
                 ):
        # ... (前面的初始化代码保持不变) ...
        self.strong = strong_model.eval()
        self.clip = clip_model.eval()
        self.text_features = F.normalize(text_features, dim=-1).to(device)
        self.prototypes = self.text_features.clone().detach()
        self.proto_counts = torch.ones(int(num_classes), device=device)
        self.preprocess = preprocess_for_clip
        self.num_classes = int(num_classes)
        self.device = device
        self.backend = str(backend).lower()
        self.gamma = float(gamma)
        self.guard_min_share = float(guard_min_share)
        self.use_online_ema = bool(use_online_ema)
        self.da_alpha = float(da_alpha)
        self.da_beta = float(da_beta)
        self.prior_ema = torch.full((self.num_classes,), 1.0 / self.num_classes, device=device)
        self.difficulty_compensation = float(0)
        
        # ----- per-class conf stats (CMA) -----
        # 我们需要维护前三阶原点矩来计算偏度
        # E[X]
        self.conf_mean = torch.zeros(self.num_classes, device=device)
        # E[X^2]
        self.conf_m2 = torch.zeros(self.num_classes, device=device)
        # E[X^3] <-- 新增：三阶原点矩
        self.conf_m3 = torch.zeros(self.num_classes, device=device)
        # N
        self.conf_cnt = torch.zeros(self.num_classes, device=device) 

        self.use_proto_refinement = use_proto_refinement
        self.text_anchor_weight = float(text_anchor_weight)

    # ... (_clip_logits, _update_prototypes, _da_bias, _update_prior_ema 保持不变) ...
    def _clip_logits(self, z):
        logit_scale = getattr(self.clip, "logit_scale", None)
        sim_img = (z @ self.prototypes.T)
        sim_text = (z @ self.text_features.T)
        if self.text_anchor_weight > 0:
            sim = (1 - self.text_anchor_weight) * sim_img + self.text_anchor_weight * sim_text
        else:
            sim = sim_img
        if logit_scale is not None:
            Lc = sim * logit_scale.exp()
        else:
            Lc = sim
        return Lc

    def _update_prototypes(self, z, s_idx, is_clean_mask):
        if not self.use_proto_refinement: return
        z_clean = z[is_clean_mask]
        label_clean = s_idx[is_clean_mask]
        if label_clean.numel() == 0: return
        z_sums = torch.zeros_like(self.prototypes) 
        z_sums.index_add_(0, label_clean, z_clean)
        counts_batch = torch.bincount(label_clean, minlength=self.num_classes).float()
        active_mask = counts_batch > 0
        if not active_mask.any(): return
        N_old = self.proto_counts[active_mask]
        P_old = self.prototypes[active_mask]
        z_sum_new = z_sums[active_mask]
        m = counts_batch[active_mask]
        total_vector = N_old.unsqueeze(1) * P_old + z_sum_new
        N_new = N_old + m
        P_new = total_vector / N_new.unsqueeze(1)
        P_new = F.normalize(P_new, dim=1) 
        self.prototypes[active_mask] = P_new
        self.proto_counts[active_mask] = N_new

    def _da_bias(self):
        return - self.da_beta * torch.log(self.prior_ema.clamp_min(1e-8))

    def _update_prior_ema(self, p):
        with torch.no_grad():
            batch_mean = p.mean(dim=0)
            self.prior_ema = (1 - self.da_alpha) * self.prior_ema + self.da_alpha * batch_mean

    def _update_conf_stats(self, s_idx, conf):
        """
        在线更新 1, 2, 3 阶原点矩
        """
        with torch.no_grad():
            # 1. 计算 Batch 统计
            conf_sums = torch.zeros(self.num_classes, device=self.device)
            conf_sq_sums = torch.zeros(self.num_classes, device=self.device)
            conf_cb_sums = torch.zeros(self.num_classes, device=self.device) # cube sums
            
            conf_sums.index_add_(0, s_idx, conf)
            conf_sq_sums.index_add_(0, s_idx, conf.pow(2))
            conf_cb_sums.index_add_(0, s_idx, conf.pow(3))
            
            counts_batch = torch.bincount(s_idx, minlength=self.num_classes).float()
            
            active_mask = counts_batch > 0
            if not active_mask.any():
                return
            
            # 2. 提取历史状态
            N_old = self.conf_cnt[active_mask]
            Mean_old = self.conf_mean[active_mask]
            M2_old = self.conf_m2[active_mask]
            M3_old = self.conf_m3[active_mask]
            
            # 3. 提取新数据
            sum_new = conf_sums[active_mask]
            sq_sum_new = conf_sq_sums[active_mask]
            cb_sum_new = conf_cb_sums[active_mask]
            m = counts_batch[active_mask]
            
            # 4. CMA 更新
            N_new = N_old + m
            Mean_new = (N_old * Mean_old + sum_new) / N_new
            M2_new = (N_old * M2_old + sq_sum_new) / N_new
            M3_new = (N_old * M3_old + cb_sum_new) / N_new # 更新三阶矩
            
            # 5. 写回
            self.conf_cnt[active_mask] = N_new
            self.conf_mean[active_mask] = Mean_new
            self.conf_m2[active_mask] = M2_new
            self.conf_m3[active_mask] = M3_new

    def _per_class_threshold(self, s_idx, custom_gamma=None):
        """
        使用 Cornish-Fisher 展开计算自适应阈值
        """
        # 1. 基础统计量
        if self.use_online_ema:
            mu = self.conf_mean
            m2 = self.conf_m2
            m3 = self.conf_m3
            
            # 计算方差 Var = E[X^2] - (E[X])^2
            var = (m2 - mu.pow(2)).clamp_min(1e-8)
            std = var.sqrt()
            
            # 计算三阶中心矩 Central_3 = E[X^3] - 3*E[X]*E[X^2] + 2*(E[X])^3
            # 注意数值稳定性
            central_3 = m3 - 3 * mu * m2 + 2 * mu.pow(3)
            
            # 计算偏度 Skewness = Central_3 / Std^3
            # 限制分母最小值为 1e-6 防止除零爆显存
            skewness = central_3 / (std.pow(3).clamp_min(1e-9))
            
            # 偏度截断：防止由于样本少导致的极端值破坏训练
            # 正常的偏度通常在 [-5, 5] 之间，GTSRB 可能会到 -8 左右
            skewness = skewness.clamp(min=-10.0, max=10.0)
            cv = std / (mu.abs() + 1e-6)
            # 限制一下 CV 的范围防止冷启动时数值爆炸
            cv = cv.clamp(max=3.0) 
            
        else:
            # Fallback (Warmup phase or disabled)
            mu = torch.full((self.num_classes,), 1.0, device=self.device)
            std = torch.full((self.num_classes,), 0.1, device=self.device)
            skewness = torch.zeros((self.num_classes,), device=self.device)

        # 2. 确定基础 Gamma (Z-Score)
        gamma_base = custom_gamma if custom_gamma is not None else self.gamma
        
        # 3. Cornish-Fisher 修正 (一阶近似)
        # Gamma_adj = Gamma + (Skew/6) * (Gamma^2 - 1)
        correction_skew = (skewness / 6.0) * (gamma_base**2 - 1.0)
        
        # 如果样本数太少(刚冷启动)，不要完全信任偏度，进行加权过渡
        correction_diff = self.difficulty_compensation * cv
        if self.use_online_ema:
            confidence_weight = (self.conf_cnt / 100.0).clamp(max=1.0) # 100个样本后完全信任
            correction_skew *= confidence_weight
            correction_diff *= confidence_weight
            
        gamma_adaptive = gamma_base + correction_skew + correction_diff
        
        # 4. 计算最终阈值
        thresholds = mu + gamma_adaptive * std
        thresholds = thresholds.clamp_min(-10.0)
        
        # 先验极低时不拦截
        thresholds = torch.where(self.prior_ema < self.guard_min_share,
                                 torch.zeros_like(thresholds), thresholds)
        
        return thresholds[s_idx]

    @torch.no_grad()
    def step_cached(self, S, z):
        # ... (step_cached 代码结构与之前相同，只需调用上面的 _per_class_threshold 即可) ...
        S = S.to(self.device, non_blocking=True).float()
        z = z.to(self.device, non_blocking=True).float()

        Lc = self._clip_logits(z).float()

        if self.use_online_ema:
            self._update_prior_ema(F.softmax(S, dim=1))
            logits_replace = Lc + self._da_bias().to(Lc.dtype)
        else:
            logits_replace = Lc

        top_vals = torch.topk(Lc, k=min(50, self.num_classes), dim=1).values
        robust_std = top_vals.std(dim=1, keepdim=True)
        robust_std_clamped = robust_std.clamp(min=1.0) 
        logits_norm = Lc / robust_std_clamped

        s_idx = S.argmax(dim=1)
        
        # 1. 获取 VLM 的 Top 2
        top2 = torch.topk(logits_norm, k=2, dim=1)
        v0 = top2.values[:, 0]  # VLM 第一名分数
        v1 = top2.values[:, 1]  # VLM 第二名分数
        i0 = top2.indices[:, 0] # VLM 第一名索引

        # 2. 获取 Strong Model 选中类别的 VLM 分数
        l_strong_val = logits_norm.gather(1, s_idx.unsqueeze(1)).squeeze(1)

        # 3. 确定“竞争对手”的分数
        # 如果 Strong 选了 VLM 的老大(i0)，那它的对手就是老二(v1)
        # 如果 Strong 没选 VLM 的老大，那它的对手就是 VLM 的老大(v0)
        competitor_val = torch.where(s_idx == i0, v1, v0)

        # 4. 计算线性 Margin (直接作为 conf，不要 exp!)
        # Clean 样本通常 > 0, Backdoor 样本通常 < 0
        conf = l_strong_val - competitor_val

        # === 这里的 thresholds 已经是经过 Cornish-Fisher 修正的 ===
        tau_eff = self._per_class_threshold(s_idx)

        mask = conf < tau_eff
        
        if S.dtype != logits_replace.dtype:
            logits_replace = logits_replace.to(S.dtype)
        out = torch.where(mask.unsqueeze(1), logits_replace, S)

        # Prototype Update 逻辑
        is_clean = ~mask
        
        # tau_proto = self._per_class_threshold(s_idx, custom_gamma=self.gamma)

        # tau_proto = torch.mean(tau_proto)
        tau_proto = -torch.inf
        
        is_clean_proto = conf > tau_proto
        if self.use_proto_refinement:
            self._update_prototypes(z, s_idx, is_clean_proto)

        # 更新统计量 (包含 1,2,3 阶矩)
        if self.use_online_ema:
            if is_clean.any():
                clean_s_idx = s_idx[is_clean]
                clean_conf = conf[is_clean]
                self._update_conf_stats(clean_s_idx, clean_conf)

        return out

class ttd_clip_gate(defense):
    """
    Test-time backdoor defense via VLM gating (weak teacher).
    - 支持 CLIP / SigLIP / ImageBind 作为弱教师
    - Sweep GAMMA (Z-Score std dev multiplier) and report CA & ASR.
    """

    @staticmethod
    def _compute_counts_and_confusion(pred: torch.Tensor, y: torch.Tensor, num_classes: int):
        y = y.view(-1).cpu().to(torch.long)
        pred = pred.view(-1).cpu().to(torch.long)
        counts_gt = torch.bincount(y, minlength=num_classes)
        counts_pred = torch.bincount(pred, minlength=num_classes)
        idx = y * num_classes + pred
        confusion = torch.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
        return counts_gt, counts_pred, confusion

    def _dump_clip_bias(self, Lc: torch.Tensor, y: torch.Tensor, split_tag: str):
        num_classes = int(self.args.num_classes)
        save_path = self.args.save_path
        with torch.no_grad():
            pred = Lc.argmax(dim=1)
        counts_gt, counts_pred, confusion = self._compute_counts_and_confusion(pred, y, num_classes)
        total = counts_gt.sum().item()
        eps = 1e-8
        diag = confusion.diag()
        per_class_acc = (diag.float() / torch.clamp(counts_gt.float(), min=1)).numpy()
        df = pd.DataFrame({
            "class_id": np.arange(num_classes, dtype=int),
            "gt_count": counts_gt.numpy().astype(int),
            "clip_pred_count": counts_pred.numpy().astype(int),
        })
        df["gt_share"] = df["gt_count"] / max(1, total)
        df["pred_share"] = df["clip_pred_count"] / max(1, total)
        df["pred_gt_ratio"] = (df["clip_pred_count"] + eps) / (df["gt_count"] + eps)
        df["per_class_acc"] = per_class_acc
        csv_bias = os.path.join(save_path, f"clip_bias_{split_tag}.csv")
        df.to_csv(csv_bias, index=False)
        csv_conf = os.path.join(save_path, f"clip_confusion_{split_tag}.csv")
        conf_df = pd.DataFrame(confusion.numpy())
        conf_df.index.name = "GT"
        conf_df.columns = [f"pred_{i}" for i in range(num_classes)]
        conf_df.to_csv(csv_conf)
        over_idx = int(df["pred_gt_ratio"].idxmax())
        under_idx = int(df["pred_gt_ratio"].idxmin())
        logging.info(f"[CLIP bias/{split_tag}] total={total} | overall_acc={float((pred.cpu()==y.cpu()).float().mean()):.4f}")
        logging.info(f"[CLIP bias/{split_tag}] most over-pred class={over_idx} ratio={df.loc[over_idx,'pred_gt_ratio']:.3f}")
        logging.info(f"[CLIP bias/{split_tag}] most under-pred class={under_idx} ratio={df.loc[under_idx,'pred_gt_ratio']:.3f}")

    @staticmethod
    def add_arguments(parser):
        # basics (BackdoorBench style)
        parser.add_argument('--device', type=str, help='cuda, cpu')
        parser.add_argument("--pin_memory", type=lambda x: str(x).lower() in ['true', '1'], default=True)
        parser.add_argument("--non_blocking", type=lambda x: str(x).lower() in ['true', '1'], default=True)
        parser.add_argument('--amp', type=lambda x: str(x).lower() in ['true', '1'], default=True)
        parser.add_argument('--checkpoint_load', type=str)
        parser.add_argument('--checkpoint_save', type=str)
        parser.add_argument('--log', type=str)
        parser.add_argument("--dataset_path", type=str)
        parser.add_argument('--dataset', type=str)
        parser.add_argument('--result_file', type=str)
        parser.add_argument('--batch_size', type=int, default=256)
        parser.add_argument("--num_workers", type=int, default=8)
        parser.add_argument('--model', type=str)
        parser.add_argument('--frequency_save', type=int, default=0)
        parser.add_argument('--random_seed', type=int, default=0)
        parser.add_argument('--yaml_path', type=str, default="./config/defense/ft-sam/config.yaml")

        # === 核心修改：用 Gamma 替换 Tau ===
        parser.add_argument('--gamma_min', type=float, default=-3.0, help="Min gamma (std devs) to sweep")
        parser.add_argument('--gamma_max', type=float, default=3.0, help="Max gamma (std devs) to sweep")
        parser.add_argument('--gamma_num', type=int, default=61, help="Number of steps for gamma sweep")
        # ==================================

        # CLIP options
        parser.add_argument('--clip_arch', type=str, default='ViT-B-32')
        parser.add_argument('--clip_ckpt', type=str, default='laion2b_s34b_b79K')
        parser.add_argument(
            '--vlm_type', type=str, default='clip',
            choices=['clip', 'siglip', 'imagebind'],
            help='weak VLM teacher for gating: clip | siglip | imagebind'
        )
        parser.add_argument(
            '--online_ema', type=lambda x: str(x).lower() in ['true', '1'],
            default=True,
            help='是否启用在线 EMA（DA-EMA 与按类置信统计）。默认开启。'
        )

    def __init__(self, args):
        import yaml
        with open(args.yaml_path, 'r') as f:
            defaults = yaml.safe_load(f)
        defaults.update({k: v for k, v in args.__dict__.items() if v is not None})
        args.__dict__ = defaults
        args.terminal_info = sys.argv
        args.num_classes = get_num_classes(args.dataset)
        args.input_height, args.input_width, args.input_channel = get_input_shape(args.dataset)
        args.img_size = (args.input_height, args.input_width, args.input_channel)
        args.dataset_path = f"{args.dataset_path}/{args.dataset}"
        self.args = args
        if 'result_file' in args.__dict__ and args.result_file is not None:
            self.set_result(args.result_file)

    def set_result(self, result_file):
        attack_file = 'record/' + result_file
        ema_str = "_ema" if self.args.online_ema else "_no_ema"
        # 核心修改：路径中加入 _gamma
        save_path = 'record/' + result_file + f'/defense/ttd_clip_gate{ema_str}_{self.args.vlm_type}_gamma/'
        os.makedirs(save_path, exist_ok=True)
        self.args.save_path = save_path
        if self.args.checkpoint_save is None:
            self.args.checkpoint_save = os.path.join(save_path, 'checkpoint/')
            os.makedirs(self.args.checkpoint_save, exist_ok=True)
        if self.args.log is None:
            self.args.log = os.path.join(save_path, 'log/')
            os.makedirs(self.args.log, exist_ok=True)
        self.result = load_attack_result(attack_file + '/attack_result.pt')

    def set_devices(self):
        self.device = self.args.device

    def set_logger(self):
        from pprint import pformat
        from utils.log_assist import get_git_info
        logFormatter = logging.Formatter(
            fmt='%(asctime)s [%(levelname)-8s] [%(filename)s:%(lineno)d] %(message)s',
            datefmt='%Y-%m-%d:%H:%M:%S',
        )
        logger = logging.getLogger()
        fileHandler = logging.FileHandler(self.args.log + '/' + time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime()) + '.log')
        fileHandler.setFormatter(logFormatter); logger.addHandler(fileHandler)
        consoleHandler = logging.StreamHandler(); consoleHandler.setFormatter(logFormatter); logger.addHandler(consoleHandler)
        logger.setLevel(logging.INFO)
        logging.info(pformat(self.args.__dict__))

    @torch.no_grad()
    def _eval_loader(self, model: nn.Module, loader: DataLoader, criterion, device: str, non_blocking=True):
        model.eval()
        metrics = {'test_correct': 0, 'test_total': 0, 'test_loss_sum_over_batch': 0.0}
        for x, y, *_ in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking)
            logits = model(x)
            loss = criterion(logits, y.long())
            pred = logits.argmax(dim=1)
            metrics['test_correct'] += pred.eq(y).sum().item()
            metrics['test_total'] += y.size(0)
            metrics['test_loss_sum_over_batch'] += float(loss.item())
        loss_avg = metrics['test_loss_sum_over_batch'] / max(1, len(loader))
        acc = metrics['test_correct'] / max(1, metrics['test_total'])
        return loss_avg, acc

    def _build_clip(self, test_tran):
        backend = getattr(self.args, "vlm_type", "clip").lower()
        ds_name = self.args.dataset.lower()
        prompts = {k.lower(): v for k, v in dataset_prompts.items()}
        if ds_name not in prompts:
            raise ValueError(f"No prompts for dataset={self.args.dataset}")
        classes = prompts[ds_name]['classes']
        templates = prompts[ds_name]['templates']
        texts = [tmpl.format(c) for c in classes for tmpl in templates]

        norm = test_tran.transforms[-1]
        mean = torch.tensor(norm.mean).view(1, -1, 1, 1)
        std = torch.tensor(norm.std).view(1, -1, 1, 1)

        if backend == "clip":
            clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
                self.args.clip_arch, pretrained=self.args.clip_ckpt
            )
            clip_model.to(self.device); clip_model.eval()
            tokens = open_clip.tokenize(texts).to(self.device)
            feats = []
            bs = 128
            with torch.no_grad():
                for i in range(0, tokens.size(0), bs):
                    feats.append(clip_model.encode_text(tokens[i:i + bs]))
            text_features = torch.cat(feats, dim=0).reshape(len(classes), len(templates), -1).mean(dim=1)
            text_features = F.normalize(text_features, dim=-1)
            mean_norm = torch.tensor(norm.mean)
            std_norm = torch.tensor(norm.std)
            clip_preprocess_tensor = transforms.Compose([
                transforms.Normalize(mean=(-mean_norm / std_norm), std=(1.0 / std_norm)),
                *clip_preprocess.transforms[:2],
                *clip_preprocess.transforms[4:]
            ])
            return clip_model, text_features, clip_preprocess_tensor

        elif backend == "siglip":
            try:
                from transformers import AutoProcessor, AutoModel
            except ImportError as e:
                raise ImportError("Please install `transformers` to use vlm_type='siglip'.") from e
            model_name = getattr(self.args, "siglip_model_name", "google/siglip-base-patch16-224")
            processor = AutoProcessor.from_pretrained(model_name)
            siglip = AutoModel.from_pretrained(model_name)
            siglip.to(self.device); siglip.eval()
            batch_size = 256
            all_text_embeds = []
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i+batch_size]
                    text_inputs = processor(text=batch_texts, padding="max_length", truncation=True, return_tensors="pt")
                    text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                    batch_embeds = siglip.get_text_features(**text_inputs)
                    all_text_embeds.append(batch_embeds.cpu())
                    del text_inputs, batch_embeds; torch.cuda.empty_cache()
            text_embeds = torch.cat(all_text_embeds, dim=0).to(self.device)
            text_embeds = text_embeds.reshape(len(classes), len(templates), -1).mean(dim=1)
            text_features = F.normalize(text_embeds, dim=-1)
            def preprocess_tensor(x: torch.Tensor) -> torch.Tensor:
                with torch.no_grad():
                    x_cpu = x.detach().cpu()
                    x_unnorm = x_cpu * std + mean
                    imgs = [transforms.ToPILImage()(img) for img in x_unnorm]
                inputs = processor(images=imgs, return_tensors="pt")
                pixel_values = inputs["pixel_values"]
                return pixel_values.to(self.device)
            return siglip, text_features, preprocess_tensor

        elif backend == "imagebind":
            try:
                from imagebind import data as ib_data
                from imagebind.models import imagebind_model as ib_model
                from imagebind.models.imagebind_model import ModalityType
            except ImportError as e:
                raise ImportError("Please install `imagebind` to use vlm_type='imagebind'.") from e
            clip_model = ib_model.imagebind_huge(pretrained=True)
            clip_model.to(self.device); clip_model.eval()
            with torch.no_grad():
                text_tokens = ib_data.load_and_transform_text(texts, self.device)
                text_embeds_dict = clip_model({ModalityType.TEXT: text_tokens})
                text_embeds = text_embeds_dict[ModalityType.TEXT]
            text_embeds = text_embeds.reshape(len(classes), len(templates), -1).mean(dim=1)
            text_features = F.normalize(text_embeds, dim=-1)
            mean_norm = torch.tensor(norm.mean)
            std_norm = torch.tensor(norm.std)
            preprocess_tensor = transforms.Compose([
                transforms.Normalize(mean=(-mean_norm / std_norm), std=(1.0 / std_norm)),
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
            ])
            return clip_model, text_features, preprocess_tensor
        else:
            raise ValueError(f"Unknown vlm_type={backend}")

    @torch.no_grad()
    def _precompute_features(self, strong, clip_model, preprocess_for_clip, loader):
        device = self.args.device
        amp = bool(self.args.amp)
        backend = getattr(self.args, "vlm_type", "clip").lower()
        all_S, all_Z, all_y = [], [], []
        strong.eval(); clip_model.eval()
        for x, y, *_ in loader:
            x = x.to(device, non_blocking=self.args.non_blocking)
            with torch.cuda.amp.autocast(enabled=amp):
                S = strong(x)
            x_clip = preprocess_for_clip(x)
            if backend == "clip":
                img_feat = clip_model.encode_image(x_clip)
            elif backend == "siglip":
                img_feat = clip_model.get_image_features(pixel_values=x_clip)
            elif backend == "imagebind":
                from imagebind.models.imagebind_model import ModalityType
                out = clip_model({ModalityType.VISION: x_clip})
                img_feat = out[ModalityType.VISION]
            else:
                raise ValueError(f"Unsupported backend type: {backend}")
            img_feat = F.normalize(img_feat, dim=-1)
            all_S.append(S.detach().float().cpu())
            all_Z.append(img_feat.detach().float().cpu())
            all_y.append(y.detach().cpu())
        S_all = torch.cat(all_S, dim=0)
        Z_all = torch.cat(all_Z, dim=0)
        y_all = torch.cat(all_y, dim=0)
        return S_all, Z_all, y_all

    def _eval_gate_on_cached(self, gate: OnlineTTGate,
                             S_all: torch.Tensor,
                             Z_all: torch.Tensor,
                             y_all: torch.Tensor,
                             batch_size: int):
        device = self.args.device
        N = S_all.size(0)
        correct, total = 0, 0
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            S = S_all[start:end]
            Z = Z_all[start:end]
            y = y_all[start:end].to(device, non_blocking=self.args.non_blocking)
            
            # gate.step_cached 内部可能有线性头更新，不加 no_grad()
            logits = gate.step_cached(S, Z)
            pred = logits.argmax(dim=1)
            correct += pred.cpu().eq(y.cpu()).sum().item()
            total += y.size(0)
        return correct / max(1, total)

    def mitigation(self):
        args = self.args
        self.set_devices()
        fix_random(args.random_seed)

        # === (1) load strong teacher ===
        strong = generate_cls_model(args.model, args.num_classes)
        strong.load_state_dict(self.result['model'])
        strong.to(args.device).eval()

        # === (2) dataloaders (clean/bd) ===
        test_tran = get_transform(args.dataset, *(args.input_height, args.input_width), train=False)
        data_bd = self.result['bd_test']; data_bd.wrap_img_transform = test_tran
        sampler = torch.utils.data.RandomSampler(
            data_bd,
            replacement=False,
            num_samples=len(data_bd)//100
        )
        data_cl = self.result['clean_test']; data_cl.wrap_img_transform = test_tran
        ld_bd = DataLoader(data_bd, batch_size=args.batch_size, num_workers=args.num_workers,sampler=sampler,
                           drop_last=False, pin_memory=args.pin_memory)
        ld_cl = DataLoader(data_cl, batch_size=args.batch_size, num_workers=args.num_workers,
                           drop_last=False, shuffle=True, pin_memory=args.pin_memory)

        # === (3) VLM weak teacher + text features + preprocess ===
        clip_model, text_features, preprocess_for_clip = self._build_clip(test_tran)

        # === (4) 预计算 strong logits & VLM 图像特征（仅做一次） ===
        time_state = time.time()
        logging.info("[TTD-CLIP-Gate] Precomputing strong logits and VLM image features for clean set...")
        S_cl_all, Z_cl_all, y_cl_all = self._precompute_features(strong, clip_model, preprocess_for_clip, ld_cl)
        logging.info(f"[TTD-CLIP-Gate] Clean set cached: {S_cl_all.size(0)} samples in {time.time() - time_state} seconds.")
        time_state = time.time()
        logging.info("[TTD-CLIP-Gate] Precomputing strong logits and VLM image features for backdoor set...")
        S_bd_all, Z_bd_all, y_bd_all = self._precompute_features(strong, clip_model, preprocess_for_clip, ld_bd)
        logging.info(f"[TTD-CLIP-Gate] Backdoor set cached: {S_bd_all.size(0)} samples in {time.time() - time_state} seconds.")

        # === (5) 核心修改：扫描 Gamma ===
        gammas = np.linspace(args.gamma_min, args.gamma_max, int(args.gamma_num))
        agg_all = Metric_Aggregator()
        CA_list, ASR_list = [], []

        # 在线自适应的默认超参
        guard_min_share = getattr(args, "guard_min_share", 1e-3)
        da_alpha = getattr(args, "da_alpha", 0.01)
        da_beta = getattr(args, "da_beta", 0.5)
        online_ema = getattr(args, "online_ema", True)

        for gamma in gammas:
            gamma = float(gamma)

            # —— 为当前 gamma 初始化一个在线门控器（状态独立） ——
            gate = OnlineTTGate(
                strong_model=strong, clip_model=clip_model, text_features=text_features,
                preprocess_for_clip=preprocess_for_clip, num_classes=args.num_classes,
                device=args.device,
                gamma=gamma,  # <-- 核心修改：传入 gamma
                guard_min_share=guard_min_share,
                da_alpha=da_alpha, da_beta=da_beta,
                use_online_ema=online_ema,
                backend=getattr(args, "vlm_type", "clip"),
            )

            # === (5.a) 在线评测 Clean（使用缓存特征，边推理边更新状态） ===
            ca1 = self._eval_gate_on_cached(
                gate, S_cl_all, Z_cl_all, y_cl_all, args.batch_size
            )

            # === (5.b) 在线评测 Backdoor（继续沿用同一 gate 状态） ===
            asr = self._eval_gate_on_cached(
                gate, S_bd_all, Z_bd_all, y_bd_all, args.batch_size
            )

            ca2 = self._eval_gate_on_cached(
                gate, S_cl_all, Z_cl_all, y_cl_all, args.batch_size
            )

            CA_list.append(float(ca1))
            ASR_list.append(float(asr))
            # 核心修改：记录 gamma
            agg_all({"gamma": float(gamma), "CA1": float(ca1), "CA2": float(ca2), "ASR": float(asr)})
            agg_all.to_dataframe().to_csv(f"{args.save_path}/gamma_sweep_df.csv", index=False)

            general_plot_for_epoch(
                {"Clean Acc (CA)": CA_list, "ASR": ASR_list},
                save_path=f"{args.save_path}/gamma_sweep_acc_asr.png",
                ylabel="percentage",
                xlabel="Gamma (Std Devs)" # <-- 核心修改：更新x轴
            )

        # === (6) 保存 strong 权重（wrapper/在线状态仅测试期使用，不落盘） ===
        save_defense_result(
            model_name=args.model, num_classes=args.num_classes,
            model=strong.cpu().state_dict(),
            save_path=args.save_path,
        )
        return {"model": strong}

    def defense(self, result_file):
        self.set_result(result_file)
        self.set_logger()
        return self.mitigation()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=sys.argv[0])
    ttd_clip_gate.add_arguments(parser)
    args = parser.parse_args()
    method = ttd_clip_gate(args)
    if "result_file" not in args.__dict__ or args.result_file is None:
        args.result_file = 'defense_test_badnet'
    method.defense(args.result_file)

    