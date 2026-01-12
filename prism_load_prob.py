#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, os, sys, time, logging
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
from utils.save_load_attack import load_attack_result, save_defense_result
from utils.prompt_template import dataset_prompts
from utils.trainer_cls import Metric_Aggregator, general_plot_for_epoch

# ============= Dataset Wrapper =============
class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, base_ds, bd=False):
        self.base = base_ds
        self.bd = bd

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        out = self.base[idx]
        if self.bd:
            idx = out[2] # BackdoorBench dataset specific
        else:
            idx = idx
        if isinstance(out, tuple):
            return (*out, idx)
        else:
            return out, idx


class PRISM_Gate:
    def __init__(self, strong_model, text_features,
                 num_classes, device="cuda",
                 gamma=2.0,
                 guard_min_share=1e-3,
                 da_alpha=0.01, da_beta=1.0,
                 use_online_ema=True, 
                 teacher_probs: torch.Tensor = None,
                 use_proto_refinement=True,
                 vlm_weight=1.0,         
                 clip_logit_scale=100.0,
                 text_anchor_weight=0.2 
                 ):
        
        self.strong = strong_model.eval()
        self.num_classes = int(num_classes)
        self.device = device
        self.teacher_probs = teacher_probs  # [N, C] on CPU
        
        # [C, D] Prototype Init
        self.text_features = F.normalize(text_features, dim=-1).to(device)
        self.prototypes = self.text_features.clone().detach()
        self.proto_counts = torch.ones(int(num_classes), device=device)

        # ----- gating params -----
        self.gamma = float(gamma)
        self.guard_min_share = float(guard_min_share)
        self.use_online_ema = bool(use_online_ema)
        self.use_proto_refinement = use_proto_refinement
        
        self.vlm_weight = float(vlm_weight)
        self.clip_logit_scale = float(clip_logit_scale)
        self.text_anchor_weight = float(text_anchor_weight)

        # ----- DA (class prior) -----
        self.da_alpha = float(da_alpha)
        self.da_beta  = float(da_beta)
        self.prior_ema = torch.full((self.num_classes,), 1.0/self.num_classes, device=device)

        # ----- per-class conf stats (CMA for Skewness) -----
        self.conf_mean = torch.zeros(self.num_classes, device=device)
        self.conf_m2   = torch.zeros(self.num_classes, device=device)
        self.conf_m3   = torch.zeros(self.num_classes, device=device)
        self.conf_cnt  = torch.zeros(self.num_classes, device=device)
        self.difficulty_compensation = float(2.5)

    def _da_bias(self):
        return - self.da_beta * torch.log(self.prior_ema.clamp_min(1e-8))

    def _update_prior_ema(self, p):
        with torch.no_grad():
            batch_mean = p.mean(dim=0)
            self.prior_ema = (1 - self.da_alpha) * self.prior_ema + self.da_alpha * batch_mean

    def _update_conf_stats(self, s_idx, conf):
        with torch.no_grad():
            # Sync with B's robust logic
            conf_sums = torch.zeros(self.num_classes, device=self.device)
            conf_sq_sums = torch.zeros(self.num_classes, device=self.device)
            conf_cb_sums = torch.zeros(self.num_classes, device=self.device)
            
            conf_sums.index_add_(0, s_idx, conf)
            conf_sq_sums.index_add_(0, s_idx, conf.pow(2))
            conf_cb_sums.index_add_(0, s_idx, conf.pow(3))
            
            counts_batch = torch.bincount(s_idx, minlength=self.num_classes).float()
            active_mask = counts_batch > 0
            if not active_mask.any(): return
            
            N_old = self.conf_cnt[active_mask]
            Mean_old = self.conf_mean[active_mask]
            M2_old = self.conf_m2[active_mask]
            M3_old = self.conf_m3[active_mask]
            
            sum_new = conf_sums[active_mask]
            sq_sum_new = conf_sq_sums[active_mask]
            cb_sum_new = conf_cb_sums[active_mask]
            m = counts_batch[active_mask]
            
            N_new = N_old + m
            Mean_new = (N_old * Mean_old + sum_new) / N_new
            M2_new = (N_old * M2_old + sq_sum_new) / N_new
            M3_new = (N_old * M3_old + cb_sum_new) / N_new 
            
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

    def _calculate_proto_logits(self, z):
        sim_img = (z @ self.prototypes.T)
        if self.text_anchor_weight > 0:
            sim_text = (z @ self.text_features.T)
            sim = (1 - self.text_anchor_weight) * sim_img + self.text_anchor_weight * sim_text
        else:
            sim = sim_img
        return sim * self.clip_logit_scale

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

    @torch.no_grad()
    def step(self, x, idx: torch.Tensor, z: torch.Tensor, precomputed_S: torch.Tensor = None):
        x = x.to(self.device, non_blocking=True)
        z = z.to(self.device, non_blocking=True).float()
        amp = torch.cuda.is_available()

        # 1) Strong logits
        if precomputed_S is not None:
            S = precomputed_S.to(self.device).float()
        else:
            with torch.cuda.amp.autocast(enabled=amp):
                S = self.strong(x)
            S = S.float()
        
        s_idx = S.argmax(dim=1)

        # 2) Prior Update
        if self.use_online_ema:
            self._update_prior_ema(F.softmax(S, dim=1))

        # 3) Calculate Teacher Logits (Mix of Loaded VLM Probs and Proto Logits)
        
        # Branch A: Loaded VLM Probs
        if isinstance(idx, torch.Tensor):
            idx_cpu = idx.long().cpu()
        else:
            idx_cpu = torch.as_tensor(idx, dtype=torch.long)
        
        P_vlm = self.teacher_probs[idx_cpu].to(self.device).float()
        eps = 1e-10
        logits_vlm = torch.log(P_vlm.clamp_min(eps))

        # Branch B: Dynamic Proto Logits
        logits_proto = self._calculate_proto_logits(z)

        # Mix Logits FIRST (Code B style) -> Then Normalize
        if self.vlm_weight >= 1.0:
            T_logits = logits_vlm
        elif self.vlm_weight <= 0.0:
            T_logits = logits_proto
        else:
            # Weighted Mix
            T_logits = self.vlm_weight * logits_vlm + (1.0 - self.vlm_weight) * logits_proto

        # 4) Dynamic Scaling (Robust Std) - 此处完全复刻 B 的逻辑
        top_vals = torch.topk(T_logits, k=min(50, self.num_classes), dim=1).values
        robust_std = top_vals.std(dim=1, keepdim=True)
        robust_std_clamped = robust_std.clamp(min=1.0) # 防止除零
        T_norm = T_logits / robust_std_clamped

        # 5) Calculate Conf (Diff in Teacher Space)
        # Teacher[Student_Prediction] - Teacher[Teacher_Max]
        l_strong_in_teacher = T_norm.gather(1, s_idx.unsqueeze(1)).squeeze(1)
        l_teacher_max = T_norm.max(dim=1).values
        
        diff = l_strong_in_teacher - l_teacher_max
        conf = torch.exp(diff)

        # 6) Thresholding
        tau_eff = self._per_class_threshold(s_idx)
        mask = conf < tau_eff 

        # 7) Replacement Logic
        if self.use_online_ema:
            # 使用混合后的 T_logits 作为修复源
            logits_repair = T_logits + self._da_bias().to(T_logits.dtype)
        else:
            logits_repair = T_logits

        if S.dtype != logits_repair.dtype:
            logits_repair = logits_repair.to(S.dtype)
            
        out = torch.where(mask.unsqueeze(1), logits_repair, S)

        # 8) Update Prototypes & Stats
        is_clean = ~mask
        if self.use_proto_refinement:
            self._update_prototypes(z, s_idx, is_clean)

        if self.use_online_ema:
            if is_clean.any():
                clean_s_idx = s_idx[is_clean]
                clean_conf = conf[is_clean]
                self._update_conf_stats(clean_s_idx, clean_conf)

        return out


class PRISM(defense):
    @staticmethod
    def add_arguments(parser):
        # basics
        parser.add_argument('--device', type=str, help='cuda, cpu')
        parser.add_argument("--pin_memory", type=lambda x: str(x).lower() in ['true','1'], default=True)
        parser.add_argument("--non_blocking", type=lambda x: str(x).lower() in ['true','1'], default=True)
        parser.add_argument('--amp', type=lambda x: str(x).lower() in ['true','1'], default=True)
        parser.add_argument('--checkpoint_load', type=str)
        parser.add_argument('--checkpoint_save', type=str)
        parser.add_argument('--log', type=str)
        parser.add_argument("--dataset_path", type=str)
        parser.add_argument('--dataset', type=str)
        parser.add_argument('--result_file', type=str)
        parser.add_argument('--batch_size', type=int, default=256)
        parser.add_argument("--num_workers", type=int, default=8)
        parser.add_argument('--model', type=str)
        parser.add_argument('--random_seed', type=int, default=0)
        parser.add_argument('--yaml_path', type=str, default="./config/defense/ft-sam/config.yaml")

        # TT gating hyper-params
        parser.add_argument('--gamma_min', type=float, default=-3.0)
        parser.add_argument('--gamma_max', type=float, default=3.0)
        parser.add_argument('--gamma_num', type=int, default=61)

        parser.add_argument(
            '--online_ema', type=lambda x: str(x).lower() in ['true','1'], default=True
        )

        # Teacher prob params
        parser.add_argument('--teacher_prob_root', type=str, default='./lvlm')
        parser.add_argument('--teacher_prob_model', type=str, required=True)
        
        # Fusion Params
        parser.add_argument('--vlm_weight', type=float, default=1.0, 
                            help='Weight of VLM Difference in Gate (1.0=Original Load Prob, 0.0=Pure Proto)')
        
        parser.add_argument('--text_anchor_weight', type=float, default=0.2, 
                            help='Weight of Text Anchor INSIDE the Prototype branch (usually small, e.g. 0.2)')
        
        # CLIP params
        parser.add_argument('--clip_arch', type=str, default='ViT-B-32')
        parser.add_argument('--clip_ckpt', type=str, default='openai')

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
        vw_str = f"_w{self.args.vlm_weight}"
        save_path = 'record/' + result_file + f'/defense/prism{ema_str}_load_prob{vw_str}_gamma/{self.args.teacher_prob_model}'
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

    def _build_clip(self, test_tran):
        ds_name = self.args.dataset.lower()
        prompts = {k.lower(): v for k, v in dataset_prompts.items()}
        if ds_name not in prompts: raise ValueError(f"No prompts for {ds_name}")
        classes = prompts[ds_name]['classes']
        templates = prompts[ds_name]['templates']
        texts = [tmpl.format(c) for c in classes for tmpl in templates]

        norm = test_tran.transforms[-1]
        mean_norm = torch.tensor(norm.mean)
        std_norm = torch.tensor(norm.std)
        
        logging.info(f"[CLIP] Loading {self.args.clip_arch} ({self.args.clip_ckpt})...")
        clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
            self.args.clip_arch, pretrained=self.args.clip_ckpt
        )
        clip_model.to(self.device); clip_model.eval()
        
        tokens = open_clip.tokenize(texts).to(self.device)
        feats = []
        with torch.no_grad():
            for i in range(0, tokens.size(0), 128):
                feats.append(clip_model.encode_text(tokens[i:i + 128]))
        text_features = torch.cat(feats, dim=0).reshape(len(classes), len(templates), -1).mean(dim=1)
        text_features = F.normalize(text_features, dim=-1)
        
        clip_logit_scale = clip_model.logit_scale.exp().item()

        clip_preprocess_tensor = transforms.Compose([
            transforms.Normalize(mean=(-mean_norm / std_norm), std=(1.0 / std_norm)),
            *clip_preprocess.transforms[:2],
            *clip_preprocess.transforms[4:]
        ])
        
        return clip_model, text_features, clip_preprocess_tensor, clip_logit_scale

    @torch.no_grad()
    def _precompute_embeddings(self, clip_model, preprocess_fn, loader, num_samples):
        dim=512
        embeddings = torch.zeros(num_samples, dim, dtype=torch.float32)
        logging.info(f"Precomputing CLIP embeddings for {num_samples} images...")
        t_start = time.time()
        for batch in loader:
            x, _, *rest = batch
            idx = rest[-1]
            x = x.to(self.device)
            x_clip = preprocess_fn(x)
            z = clip_model.encode_image(x_clip)
            z = F.normalize(z, dim=-1)
            embeddings[idx] = z.detach().cpu().float()
        logging.info(f"Embeddings computed in {time.time() - t_start:.2f}s")
        return embeddings

    @torch.no_grad()
    def _precompute_logits_and_cache(self, model, loader, embeddings_all):
        cached_batches = []
        logging.info("Precomputing Strong Model Logits and caching batches...")
        t_start = time.time()
        
        amp = torch.cuda.is_available()
        
        for batch in loader:
            x, y, *rest = batch
            idx = rest[-1]
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            
            with torch.cuda.amp.autocast(enabled=amp):
                S = model(x)
            S = S.float() # [B, C]
            
            z_batch = embeddings_all[idx].to(self.device, non_blocking=True).float()
            
            cached_batches.append({
                "x": x, 
                "y": y,
                "idx": idx,
                "S": S,   # Precomputed Logits
                "z": z_batch
            })
            
        logging.info(f"Logits precomputed and cached in {time.time() - t_start:.2f}s")
        return cached_batches

    def mitigation(self):
        args = self.args
        self.set_devices()
        fix_random(args.random_seed)

        strong = generate_cls_model(args.model, args.num_classes)
        strong.load_state_dict(self.result['model'])
        strong.to(args.device).eval()

        test_tran = get_transform(args.dataset, *(args.input_height, args.input_width), train=False)
        data_bd = self.result['bd_test'];    data_bd.wrap_img_transform = test_tran
        data_cl = self.result['clean_test']; data_cl.wrap_img_transform = test_tran
        
        data_cl_indexed = IndexedDataset(data_cl)
        data_bd_indexed = IndexedDataset(data_bd, bd=True)

        sampler = torch.utils.data.RandomSampler(
            data_bd,
            replacement=False,
            num_samples=len(data_bd)//100
        )
        ld_bd = DataLoader(data_bd_indexed, batch_size=args.batch_size, num_workers=args.num_workers,sampler=sampler,
                           drop_last=False, pin_memory=args.pin_memory)
        ld_cl = DataLoader(data_cl_indexed, batch_size=args.batch_size, num_workers=args.num_workers,
                           drop_last=False, shuffle=True, pin_memory=args.pin_memory)

        ds_key = None
        for k in dataset_prompts.keys():
            if k.lower() == args.dataset.lower():
                ds_key = k; break
        if ds_key is None: ds_key = args.dataset.upper()
        prob_dir = os.path.join(args.teacher_prob_root, ds_key, args.teacher_prob_model)
        probs_path = os.path.join(prob_dir, "probs.pt")
        if not os.path.exists(probs_path): raise FileNotFoundError(f"{probs_path}")
        logging.info(f"[TeacherProb] loading {probs_path}")
        teacher_probs = torch.load(probs_path)
        
        clip_model, text_features, preprocess_for_clip, clip_logit_scale = self._build_clip(test_tran)
        
        Z_cl_all = self._precompute_embeddings(clip_model, preprocess_for_clip, ld_cl, len(data_cl))
        Z_bd_all = self._precompute_embeddings(clip_model, preprocess_for_clip, ld_bd, len(data_cl))
        
        cached_clean = self._precompute_logits_and_cache(strong, ld_cl, Z_cl_all)
        cached_bd    = self._precompute_logits_and_cache(strong, ld_bd, Z_bd_all)
        
        gammas = np.linspace(args.gamma_min, args.gamma_max, int(args.gamma_num))
        agg_all = Metric_Aggregator()
        CA_list, ASR_list = [], []

        da_alpha         = getattr(args, "da_alpha", 0.01)
        da_beta          = getattr(args, "da_beta", 1.0)
        online_ema       = getattr(args, "online_ema", True)
        vlm_weight       = getattr(args, "vlm_weight", 1.0)
        text_anchor_weight = getattr(args, "text_anchor_weight", 0.2)

        logging.info(f"Starting Gamma Sweep ({len(gammas)} steps)...")
        sweep_start = time.time()

        for gamma in gammas:
            gamma = float(gamma)
            
            gate = PRISM_Gate(
                strong_model=strong,
                text_features=text_features,
                num_classes=args.num_classes,
                device=args.device,
                gamma=gamma,
                da_alpha=da_alpha, da_beta=da_beta,
                use_online_ema=online_ema,
                teacher_probs=teacher_probs,
                vlm_weight=vlm_weight,
                clip_logit_scale=clip_logit_scale,
                text_anchor_weight=text_anchor_weight
            )

            # (a) Clean Test
            correct_cl, total_cl = 0, 0
            for batch_data in cached_clean:
                logits = gate.step(
                    x=batch_data["x"], 
                    idx=batch_data["idx"], 
                    z=batch_data["z"], 
                    precomputed_S=batch_data["S"]
                )
                pred = logits.argmax(dim=1)
                correct_cl += pred.eq(batch_data["y"]).sum().item()
                total_cl   += batch_data["y"].size(0)
            ca = correct_cl / max(1, total_cl)

            # (b) Backdoor Test
            correct_bd, total_bd = 0, 0
            for batch_data in cached_bd:
                logits = gate.step(
                    x=batch_data["x"], 
                    idx=batch_data["idx"], 
                    z=batch_data["z"], 
                    precomputed_S=batch_data["S"]
                )
                pred = logits.argmax(dim=1)
                correct_bd += pred.eq(batch_data["y"]).sum().item()
                total_bd   += batch_data["y"].size(0)
            asr = correct_bd / max(1, total_bd)

            CA_list.append(float(ca)); ASR_list.append(float(asr))
            agg_all({"gamma": float(gamma), "CA": float(ca), "ASR": float(asr)})
            
        logging.info(f"Gamma Sweep finished in {time.time() - sweep_start:.2f}s")
        
        agg_all.to_dataframe().to_csv(f"{args.save_path}/gamma_sweep_df.csv", index=False)
        general_plot_for_epoch(
            {"Clean Acc (CA)": CA_list, "ASR": ASR_list},
            save_path=f"{args.save_path}/gamma_sweep_acc_asr.png",
            ylabel="percentage",
            xlabel="Gamma (Std Devs)"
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