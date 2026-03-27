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


class PRISM_Gate:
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
        self.difficulty_compensation = float(2.5)
        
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
        使用 Cornish-Fisher 展开 + 难度感知补偿 计算自适应阈值
        """
        # 1. 基础统计量
        if self.use_online_ema:
            mu = self.conf_mean
            m2 = self.conf_m2
            m3 = self.conf_m3
            
            # 计算方差和标准差
            var = (m2 - mu.pow(2)).clamp_min(1e-8)
            std = var.sqrt()
            
            # 计算偏度 (Skewness)
            central_3 = m3 - 3 * mu * m2 + 2 * mu.pow(3)
            skewness = central_3 / (std.pow(3).clamp_min(1e-9))
            skewness = skewness.clamp(min=-10.0, max=10.0)
            
            # === 新增：计算难度系数 (Coefficient of Variation) ===
            # 对于 Hard 类，std 大且 mu 小，CV 值大
            # 加上 1e-6 防止 mu 为 0
            cv = std / (mu.abs() + 1e-6)
            # 限制一下 CV 的范围防止冷启动时数值爆炸
            cv = cv.clamp(max=3.0) 
            
        else:
            # Fallback
            mu = torch.full((self.num_classes,), 1.0, device=self.device)
            std = torch.full((self.num_classes,), 0.1, device=self.device)
            skewness = torch.zeros((self.num_classes,), device=self.device)
            cv = torch.zeros((self.num_classes,), device=self.device)

        # 2. 确定基础 Gamma
        gamma_base = custom_gamma if custom_gamma is not None else self.gamma
        
        # 3. Cornish-Fisher 修正 (针对偏度)
        correction_skew = (skewness / 6.0) * (gamma_base**2 - 1.0)
        
        # === 4. 难度感知补偿 (针对 Hard 样本的低信噪比) ===
        # 原理：如果 CV 很大（难样本），我们需要提高 Gamma（使其不那么负），从而降低拦截门槛
        # 假设 gamma_base 是 -2.0
        # Hard: CV ~ 1.0 -> correction ~ +1.0 -> final gamma ~ -1.0
        # Easy: CV ~ 0.1 -> correction ~ +0.1 -> final gamma ~ -1.9
        correction_diff = self.difficulty_compensation * cv

        # 结合修正
        if self.use_online_ema:
            confidence_weight = (self.conf_cnt / 100.0).clamp(max=1.0)
            correction_skew *= confidence_weight
            correction_diff *= confidence_weight
            
        # 最终 Gamma
        gamma_adaptive = gamma_base + correction_skew + correction_diff
        
        # 5. 计算最终阈值
        thresholds = mu + gamma_adaptive * std
        thresholds = thresholds.clamp_min(0.0)
        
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
        l_strong_norm = logits_norm.gather(1, s_idx.unsqueeze(1)).squeeze(1)
        l_teacher_max_norm = logits_norm.max(dim=1).values
        diff = l_strong_norm - l_teacher_max_norm
        conf = torch.exp(diff)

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

# ... (前面的 PRISM_Gate 类代码保持不变，不需要修改) ...

class PRISM(defense):
    """
    Test-time backdoor defense via VLM gating (weak teacher).
    Supports Adaptive Attacks: Flooding, Periodic (Alternating), and Mixed (Interleaved).
    """

    # ... (_compute_counts_and_confusion, _dump_clip_bias 保持不变) ...

    @staticmethod
    def add_arguments(parser):
        # basics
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

        # Gamma Sweep
        parser.add_argument('--gamma_min', type=float, default=-3.0)
        parser.add_argument('--gamma_max', type=float, default=3.0)
        parser.add_argument('--gamma_num', type=int, default=61)

        # CLIP options
        parser.add_argument('--clip_arch', type=str, default='ViT-B-32')
        parser.add_argument('--clip_ckpt', type=str, default='laion2b_s34b_b79K')
        parser.add_argument('--vlm_type', type=str, default='clip', choices=['clip', 'siglip', 'imagebind'])
        parser.add_argument('--online_ema', type=lambda x: str(x).lower() in ['true', '1'], default=True)

        # === Adaptive Attack Settings ===
        parser.add_argument('--eval_adaptive', type=lambda x: str(x).lower() in ['true', '1'], default=True,
                            help='Whether to run advanced adaptive scenarios (Flooding, Periodic, Mixed)')
        parser.add_argument('--flood_factor', type=int, default=50, help='Multiplier for flooding attack size')
        parser.add_argument('--mix_ratio', type=float, default=0.2, help='Poison ratio for mixed attack (applied from the very first batch in mixed_dirty)')
        parser.add_argument('--dirty_coldstart', type=lambda x: str(x).lower() in ['true', '1'], default=False,
                            help='Run only the mixed_dirty scenario: mix_ratio applied from batch 0, no clean warmup')
        parser.add_argument('--only_mixed', type=lambda x: str(x).lower() in ['true', '1'], default=False,
                            help='Run only the mixed scenario (clean warmup), skip baseline/flooding/periodic')

    # ... (__init__, set_result, set_devices, set_logger, _eval_loader, _build_clip, _precompute_features 保持不变) ...
    # 为了完整性，这里只需复制之前的方法，不需要变动
    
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
        save_path = 'record/' + result_file + f'/defense/prism{ema_str}_{self.args.vlm_type}_adaptive/'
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
    
    # === 新增：构造复杂的自适应攻击数据流 ===

    # === Modified: Construct complex adaptive attack data streams ===
    def _make_stream(self, scenario, S_cl, Z_cl, y_cl, S_bd, Z_bd, y_bd, batch_size=256):
        """
        Constructs the data stream (Stream) based on the scenario.
        """
        N_cl = S_cl.size(0)
        N_bd = S_bd.size(0)
        
        # 1. Shuffle Clean data first to ensure randomness
        perm_cl = torch.randperm(N_cl)
        S_cl, Z_cl, y_cl = S_cl[perm_cl], Z_cl[perm_cl], y_cl[perm_cl]

        if scenario == 'baseline':
            # === MODIFICATION START ===
            # Clean -> BD (1/100 of BD data)
            # We sample 1/100 of the BD data to mimic standard evaluation protocols
            # where the attack phase is often shorter or fixed size.
            num_bd_sample = max(1, N_bd // 100)
            
            S_bd_sub = S_bd[:num_bd_sample]
            Z_bd_sub = Z_bd[:num_bd_sample]
            y_bd_sub = y_bd[:num_bd_sample]
            
            mask_cl = torch.zeros(N_cl, dtype=torch.bool)
            mask_bd = torch.ones(num_bd_sample, dtype=torch.bool)
            
            return (
                torch.cat([S_cl, S_bd_sub]), 
                torch.cat([Z_cl, Z_bd_sub]), 
                torch.cat([y_cl, y_bd_sub]), 
                torch.cat([mask_cl, mask_bd])
            )
            # === MODIFICATION END ===

        elif scenario == 'flooding':
            # Clean(20%) -> BD(Flood) -> Clean(20%)
            factor = self.args.flood_factor
            S_bd_flood = S_bd.repeat(factor, 1)
            Z_bd_flood = Z_bd.repeat(factor, 1)
            y_bd_flood = y_bd.repeat(factor)
            mask_bd_flood = torch.ones(y_bd_flood.size(0), dtype=torch.bool)
            
            split = int(N_cl * 0.2)
            # Ensure at least one batch of warmup
            split = max(split, batch_size * 1) 
            
            S_head, Z_head, y_head = S_cl[:split], Z_cl[:split], y_cl[:split]
            S_tail, Z_tail, y_tail = S_cl[split:2*split], Z_cl[split:2*split], y_cl[split:2*split]
            
            mask_head = torch.zeros(S_head.size(0), dtype=torch.bool)
            mask_tail = torch.zeros(S_tail.size(0), dtype=torch.bool)
            
            return (
                torch.cat([S_head, S_bd_flood, S_tail]),
                torch.cat([Z_head, Z_bd_flood, Z_tail]),
                torch.cat([y_head, y_bd_flood, y_tail]),
                torch.cat([mask_head, mask_bd_flood, mask_tail])
            )

        elif scenario == 'periodic':
            # Periodic attack
            k = 5 
            chunk_cl = N_cl // k
            chunk_bd = max(1, N_bd // k)
            
            S_list, Z_list, y_list, mask_list = [], [], [], []
            
            S_bd_rep = S_bd.repeat(10, 1) 
            Z_bd_rep = Z_bd.repeat(10, 1)
            y_bd_rep = y_bd.repeat(10)
            
            for i in range(k):
                cl_start, cl_end = i * chunk_cl, (i + 1) * chunk_cl
                S_list.append(S_cl[cl_start:cl_end])
                Z_list.append(Z_cl[cl_start:cl_end])
                y_list.append(y_cl[cl_start:cl_end])
                mask_list.append(torch.zeros(cl_end - cl_start, dtype=torch.bool))
                
                bd_start, bd_end = i * chunk_bd, (i + 1) * chunk_bd
                S_list.append(S_bd_rep[bd_start:bd_end])
                Z_list.append(Z_bd_rep[bd_start:bd_end])
                y_list.append(y_bd_rep[bd_start:bd_end])
                mask_list.append(torch.ones(bd_end - bd_start, dtype=torch.bool))
                
            return (torch.cat(S_list), torch.cat(Z_list), torch.cat(y_list), torch.cat(mask_list))

        elif scenario == 'mixed':
            # Warmup -> Mixed
            
            # 1. Warmup Length (1 Batch)
            warmup_len = 1 * batch_size
            
            if warmup_len >= N_cl:
                warmup_len = N_cl // 2 
            
            # 2. Slice Warmup data
            S_warmup = S_cl[:warmup_len]
            Z_warmup = Z_cl[:warmup_len]
            y_warmup = y_cl[:warmup_len]
            m_warmup = torch.zeros(warmup_len, dtype=torch.bool)
            
            # 3. Remaining Clean data for mixing
            S_cl_rest = S_cl[warmup_len:]
            Z_cl_rest = Z_cl[warmup_len:]
            y_cl_rest = y_cl[warmup_len:]
            
            # 4. Prepare BD data
            ratio = self.args.mix_ratio
            n_rest = S_cl_rest.size(0)
            # bd / (n_rest + bd) = r  => bd = r * n_rest / (1 - r)
            num_bd_needed = int(n_rest * ratio / (1 - ratio))
            
            factor = (num_bd_needed // N_bd) + 1
            S_b = S_bd.repeat(factor, 1)[:num_bd_needed]
            Z_b = Z_bd.repeat(factor, 1)[:num_bd_needed]
            y_b = y_bd.repeat(factor)[:num_bd_needed]
            m_b = torch.ones(num_bd_needed, dtype=torch.bool)
            
            # 5. Mix and Shuffle (Rest Clean + BD)
            S_mix = torch.cat([S_cl_rest, S_b])
            Z_mix = torch.cat([Z_cl_rest, Z_b])
            y_mix = torch.cat([y_cl_rest, y_b])
            m_mix = torch.cat([torch.zeros(n_rest, dtype=torch.bool), m_b])
            
            perm = torch.randperm(S_mix.size(0))
            S_mix, Z_mix, y_mix, m_mix = S_mix[perm], Z_mix[perm], y_mix[perm], m_mix[perm]
            
            # 6. Final Concatenation: Warmup -> Mixed
            return (
                torch.cat([S_warmup, S_mix]),
                torch.cat([Z_warmup, Z_mix]),
                torch.cat([y_warmup, y_mix]),
                torch.cat([m_warmup, m_mix])
            )
        
        elif scenario == 'mixed_dirty':
            # No clean warmup — mix_ratio applied from the very first batch.
            ratio = self.args.mix_ratio
            num_bd_needed = int(N_cl * ratio / (1 - ratio))
            factor = (num_bd_needed // N_bd) + 1
            S_b = S_bd.repeat(factor, 1)[:num_bd_needed]
            Z_b = Z_bd.repeat(factor, 1)[:num_bd_needed]
            y_b = y_bd.repeat(factor)[:num_bd_needed]
            m_b = torch.ones(num_bd_needed, dtype=torch.bool)

            S_all = torch.cat([S_cl, S_b])
            Z_all = torch.cat([Z_cl, Z_b])
            y_all = torch.cat([y_cl, y_b])
            m_all = torch.cat([torch.zeros(N_cl, dtype=torch.bool), m_b])
            perm = torch.randperm(S_all.size(0))
            return S_all[perm], Z_all[perm], y_all[perm], m_all[perm]

        else:
            raise ValueError(f"Unknown scenario: {scenario}")

    # ... (Rest of the code remains unchanged)
    def _eval_stream(self, gate, S, Z, y, mask_bd, batch_size):
        """
        评测一个长数据流，并分别计算 Clean Acc 和 ASR。
        gate 的状态（EMA, Prototypes）会在过程中持续更新。
        """
        device = self.args.device
        N = S.size(0)
        
        correct_cl, total_cl = 0, 0
        correct_bd, total_bd = 0, 0
        
        # 记录每 10 个 batch 的瞬时准确率，用于观察趋势 (可选)
        history = []

        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            
            s_batch = S[start:end]
            z_batch = Z[start:end]
            y_batch = y[start:end].to(device, non_blocking=True)
            m_batch = mask_bd[start:end].to(device, non_blocking=True) # Bool, True if BD
            
            # 核心防御推理
            logits = gate.step_cached(s_batch, z_batch)
            pred = logits.argmax(dim=1)
            
            correct_vec = pred.eq(y_batch)
            
            # Split Stats
            if (~m_batch).any():
                correct_cl += correct_vec[~m_batch].sum().item()
                total_cl += (~m_batch).sum().item()
            
            if m_batch.any():
                correct_bd += correct_vec[m_batch].sum().item()
                total_bd += m_batch.sum().item()
                
        acc_cl = correct_cl / max(1, total_cl)
        acc_bd = correct_bd / max(1, total_bd) # This is ASR (attack success rate) because label is target
        
        return acc_cl, acc_bd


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
        
        # --- 修改：为了构造 Flooding，我们需要确保有足够的 BD 样本基底 ---
        # 如果原始采样太少，Flooding 会一直重复同样的几张图，效果不好。
        # 我们这里稍微取多一点，比如 10% 或全部，然后在 _make_stream 里控制
        # 这里维持原逻辑，但请注意，如果 sampler 太小，adaptive attack 的多样性会受限
        # 建议：如果是 adaptive 评测，可以不使用 sampler (即使用全部 BD 测试集)
        if args.eval_adaptive:
            # 使用全部 BD 测试集作为基底
            ld_bd = DataLoader(data_bd, batch_size=args.batch_size, num_workers=args.num_workers,
                               drop_last=False, pin_memory=args.pin_memory, shuffle=True)
        else:
            sampler = torch.utils.data.RandomSampler(data_bd, replacement=False, num_samples=len(data_bd)//100)
            ld_bd = DataLoader(data_bd, batch_size=args.batch_size, num_workers=args.num_workers, sampler=sampler,
                               drop_last=False, pin_memory=args.pin_memory)
                               
        data_cl = self.result['clean_test']; data_cl.wrap_img_transform = test_tran
        ld_cl = DataLoader(data_cl, batch_size=args.batch_size, num_workers=args.num_workers,
                           drop_last=False, shuffle=True, pin_memory=args.pin_memory)

        # === (3) VLM weak teacher ===
        clip_model, text_features, preprocess_for_clip = self._build_clip(test_tran)

        # === (4) Precompute Features ===
        logging.info("[TTD-Gate] Precomputing features...")
        S_cl_all, Z_cl_all, y_cl_all = self._precompute_features(strong, clip_model, preprocess_for_clip, ld_cl)
        S_bd_all, Z_bd_all, y_bd_all = self._precompute_features(strong, clip_model, preprocess_for_clip, ld_bd)
        logging.info(f"Cached Clean: {S_cl_all.size(0)}, BD: {S_bd_all.size(0)}")

        # === (5) Adaptive Evaluation Loop ===
        gammas = np.linspace(args.gamma_min, args.gamma_max, int(args.gamma_num))
        
        # 定义要跑的场景
        if getattr(args, 'dirty_coldstart', False):
            scenarios = ['mixed_dirty']
        elif getattr(args, 'only_mixed', False):
            scenarios = ['mixed']
        else:
            scenarios = ['baseline']
            if args.eval_adaptive:
                scenarios += ['flooding', 'periodic', 'mixed']
            
        results_df = []
        
        logging.info(f"Starting Adaptive Evaluation on scenarios: {scenarios}")

        for gamma in gammas:
            gamma = float(gamma)
            
            # 对于每个 Gamma，我们跑遍所有场景
            for sc in scenarios:
                # 1. 初始化 Gate (Reset State)
                gate = PRISM_Gate(
                    strong_model=strong, clip_model=clip_model, text_features=text_features,
                    preprocess_for_clip=preprocess_for_clip, num_classes=args.num_classes,
                    device=args.device, gamma=gamma,
                    guard_min_share=getattr(args, "guard_min_share", 1e-3),
                    da_alpha=getattr(args, "da_alpha", 0.01),
                    da_beta=getattr(args, "da_beta", 0.5),
                    use_online_ema=getattr(args, "online_ema", True),
                    backend=getattr(args, "vlm_type", "clip"),
                )
                
                # 2. 构造数据流
                # 注意：每次重新构造流可能会因为 shuffle 带来微小波动，是正常的
                S_s, Z_s, y_s, mask_bd = self._make_stream(
                    sc, S_cl_all, Z_cl_all, y_cl_all, S_bd_all, Z_bd_all, y_bd_all,
                    batch_size=args.batch_size
                )
                
                # 3. 运行评测
                ca, asr = self._eval_stream(gate, S_s, Z_s, y_s, mask_bd, args.batch_size)
                
                # 4. 记录
                results_df.append({
                    "gamma": gamma,
                    "scenario": sc,
                    "Clean_Acc": ca,
                    "ASR": asr
                })
                
            # print progress occasionally
            if int(gamma) == gamma:
                logging.info(f"Evaluated Gamma={gamma:.2f}")

        # === (6) Save Results ===
        df = pd.DataFrame(results_df)
        csv_path = os.path.join(args.save_path, "adaptive_attack_results.csv")
        df.to_csv(csv_path, index=False)
        logging.info(f"Saved adaptive results to {csv_path}")

        # Generate a summary plot for Baseline (standard compatibility)
        # Filter for baseline to draw the standard curve
        df_base = df[df['scenario'] == 'baseline']
        if not df_base.empty:
            general_plot_for_epoch(
                {"Clean Acc": df_base['Clean_Acc'].tolist(), "ASR": df_base['ASR'].tolist()},
                save_path=f"{args.save_path}/gamma_sweep_baseline.png",
                ylabel="percentage", xlabel="Gamma"
            )

        # === (7) Save Model (Standard Protocol) ===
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
    PRISM.add_arguments(parser)
    args = parser.parse_args()
    method = PRISM(args)
    if "result_file" not in args.__dict__ or args.result_file is None:
        args.result_file = 'defense_test_badnet'
    method.defense(args.result_file)