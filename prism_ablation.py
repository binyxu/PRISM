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
from utils.save_load_attack import load_attack_result, save_defense_result
from utils.prompt_template import dataset_prompts
from utils.trainer_cls import Metric_Aggregator, general_plot_for_epoch

class PRISM_Gate:
    def __init__(self, strong_model, clip_model, text_features, preprocess_for_clip,
                 num_classes, device="cuda",
                 gamma=2.0,
                 guard_min_share=1e-3,
                 da_alpha=0.01, da_beta=1.0,
                 backend: str = "clip",
                 text_anchor_weight=0.5,
                 # === Ablation Flags ===
                 use_statistics=True,          # 决定是否根据当前样本更新统计量
                 use_online_ema=True,          # 决定是使用动态统计量(True) 还是 固定预设值(False)
                 use_skew_correction=True,     # 决定是否使用偏度修正
                 use_proto_refinement=True     # 决定是否在线微调 Teacher
                 ):
        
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
        
        # === Ablation Controls ===
        self.use_statistics = bool(use_statistics)
        self.use_online_ema = bool(use_online_ema) 
        self.use_skew_correction = bool(use_skew_correction)
        self.use_proto_refinement = bool(use_proto_refinement)

        self.da_alpha = float(da_alpha)
        self.da_beta = float(da_beta)
        self.prior_ema = torch.full((self.num_classes,), 1.0 / self.num_classes, device=device)
        self.difficulty_compensation = float(2.5)
        
        # Statistics (CMA)
        self.conf_mean = torch.zeros(self.num_classes, device=device)
        self.conf_m2 = torch.zeros(self.num_classes, device=device)
        self.conf_m3 = torch.zeros(self.num_classes, device=device)
        self.conf_cnt = torch.zeros(self.num_classes, device=device) 
        
        self.text_anchor_weight = float(text_anchor_weight) if self.use_proto_refinement else 1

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
        if not self.use_statistics: return
        with torch.no_grad():
            batch_mean = p.mean(dim=0)
            self.prior_ema = (1 - self.da_alpha) * self.prior_ema + self.da_alpha * batch_mean

    def _update_conf_stats(self, s_idx, conf):
        if not self.use_statistics: return

        with torch.no_grad():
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
        # 1. 决定基础统计量 (动态 vs 静态假设)
        if self.use_online_ema:
            # === Dynamic Mode ===
            mu = self.conf_mean
            m2 = self.conf_m2
            m3 = self.conf_m3
            var = (m2 - mu.pow(2)).clamp_min(1e-8)
            std = var.sqrt()
            
            if self.use_skew_correction:
                central_3 = m3 - 3 * mu * m2 + 2 * mu.pow(3)
                skewness = central_3 / (std.pow(3).clamp_min(1e-9))
                skewness = skewness.clamp(min=-10.0, max=10.0)
            else:
                skewness = torch.zeros_like(mu)

            # Difficulty Comp
            cv = std / (mu.abs() + 1e-6)
            cv = cv.clamp(max=3.0)
            
        else:
            # === Static Mode (User Requirement) ===
            # "假定所有样本的 mean 和 var 都一样"
            # 设定固定的 Mean=1.0 (代表一致性高), Std=0.1 (代表波动小)
            # 这样 Gamma Sweep 依然是在调整 Z-Score
            mu = torch.full((self.num_classes,), 1.0, device=self.device)
            std = torch.full((self.num_classes,), 0.1, device=self.device)
            skewness = torch.zeros((self.num_classes,), device=self.device)
            cv = torch.zeros((self.num_classes,), device=self.device)

        gamma_base = custom_gamma if custom_gamma is not None else self.gamma
        
        correction_skew = (skewness / 6.0) * (gamma_base**2 - 1.0)
        correction_diff = self.difficulty_compensation * cv

        if self.use_online_ema:
            confidence_weight = (self.conf_cnt / 100.0).clamp(max=1.0)
            correction_skew *= confidence_weight
            correction_diff *= confidence_weight
            
        gamma_adaptive = gamma_base + correction_skew + correction_diff
        
        thresholds = mu + gamma_adaptive * std
        thresholds = thresholds.clamp_min(0.0)
        
        if self.use_statistics:
            thresholds = torch.where(self.prior_ema < self.guard_min_share,
                                     torch.zeros_like(thresholds), thresholds)
        return thresholds[s_idx]

    @torch.no_grad()
    def step_cached(self, S, z):
        S = S.to(self.device, non_blocking=True).float()
        z = z.to(self.device, non_blocking=True).float()

        Lc = self._clip_logits(z).float()

        if self.use_statistics:
            self._update_prior_ema(F.softmax(S, dim=1))
            logits_replace = Lc + self._da_bias().to(Lc.dtype)
        else:
            logits_replace = Lc

        top_vals = torch.topk(Lc, k=min(50, self.num_classes), dim=1).values
        robust_std = top_vals.std(dim=1, keepdim=True).clamp(min=1.0)
        logits_norm = Lc / robust_std

        s_idx = S.argmax(dim=1)
        l_strong_norm = logits_norm.gather(1, s_idx.unsqueeze(1)).squeeze(1)
        l_teacher_max_norm = logits_norm.max(dim=1).values
        diff = l_strong_norm - l_teacher_max_norm
        conf = torch.exp(diff)

        tau_eff = self._per_class_threshold(s_idx)

        mask = conf < tau_eff
        if S.dtype != logits_replace.dtype:
            logits_replace = logits_replace.to(S.dtype)
        out = torch.where(mask.unsqueeze(1), logits_replace, S)

        # Update Logic
        is_clean = ~mask
        tau_proto = -torch.inf
        is_clean_proto = conf > tau_proto
        
        self._update_prototypes(z, s_idx, is_clean_proto)

        if is_clean.any():
            clean_s_idx = s_idx[is_clean]
            clean_conf = conf[is_clean]
            self._update_conf_stats(clean_s_idx, clean_conf)

        return out

class PRISM(defense):
    def __init__(self, args):
        import yaml
        with open(args.yaml_path, 'r') as f:
            defaults = yaml.safe_load(f)
        defaults.update({k: v for k, v in args.__dict__.items() if v is not None})
        args.__dict__ = defaults
        args.num_classes = get_num_classes(args.dataset)
        args.input_height, args.input_width, args.input_channel = get_input_shape(args.dataset)
        args.img_size = (args.input_height, args.input_width, args.input_channel)
        args.dataset_path = f"{args.dataset_path}/{args.dataset}"
        self.args = args
        if 'result_file' in args.__dict__ and args.result_file is not None:
            self.set_result(args.result_file)

    @staticmethod
    def add_arguments(parser):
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
        parser.add_argument('--gamma_min', type=float, default=-3.0)
        parser.add_argument('--gamma_max', type=float, default=3.0)
        parser.add_argument('--gamma_num', type=int, default=61)
        parser.add_argument('--clip_arch', type=str, default='ViT-B-32')
        parser.add_argument('--clip_ckpt', type=str, default='laion2b_s34b_b79K')
        parser.add_argument('--vlm_type', type=str, default='clip', choices=['clip', 'siglip', 'imagebind'])
        parser.add_argument('--online_ema', type=lambda x: str(x).lower() in ['true', '1'], default=True)
        parser.add_argument('--run_ablation', type=lambda x: str(x).lower() in ['true', '1'], default=True)

    def set_result(self, result_file):
        attack_file = 'record/' + result_file
        save_path = 'record/' + result_file + f'/defense/ttd_clip_ablation_v2/'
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
        logFormatter = logging.Formatter(
            fmt='%(asctime)s [%(levelname)-8s] [%(filename)s:%(lineno)d] %(message)s',
            datefmt='%Y-%m-%d:%H:%M:%S',
        )
        logger = logging.getLogger()
        fileHandler = logging.FileHandler(self.args.log + '/' + time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime()) + '.log')
        fileHandler.setFormatter(logFormatter); logger.addHandler(fileHandler)
        consoleHandler = logging.StreamHandler(); consoleHandler.setFormatter(logFormatter); logger.addHandler(consoleHandler)
        logger.setLevel(logging.INFO)

    def _build_clip(self, test_tran):
        backend = getattr(self.args, "vlm_type", "clip").lower()
        ds_name = self.args.dataset.lower()
        prompts = {k.lower(): v for k, v in dataset_prompts.items()}
        if ds_name not in prompts: raise ValueError(f"No prompts for dataset={self.args.dataset}")
        classes = prompts[ds_name]['classes']
        templates = prompts[ds_name]['templates']
        texts = [tmpl.format(c) for c in classes for tmpl in templates]
        norm = test_tran.transforms[-1]
        mean_norm = torch.tensor(norm.mean)
        std_norm = torch.tensor(norm.std)
        
        if backend == "clip":
            clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
                self.args.clip_arch, pretrained=self.args.clip_ckpt
            )
            clip_model.to(self.device).eval()
            tokens = open_clip.tokenize(texts).to(self.device)
            feats = []
            with torch.no_grad():
                for i in range(0, tokens.size(0), 128):
                    feats.append(clip_model.encode_text(tokens[i:i + 128]))
            text_features = torch.cat(feats, dim=0).reshape(len(classes), len(templates), -1).mean(dim=1)
            text_features = F.normalize(text_features, dim=-1)
            clip_preprocess_tensor = transforms.Compose([
                transforms.Normalize(mean=(-mean_norm / std_norm), std=(1.0 / std_norm)),
                *clip_preprocess.transforms[:2], *clip_preprocess.transforms[4:]
            ])
            return clip_model, text_features, clip_preprocess_tensor
        else:
             pass

    @torch.no_grad()
    def _precompute_features(self, strong, clip_model, preprocess_for_clip, loader):
        device = self.args.device
        all_S, all_Z, all_y = [], [], []
        strong.eval(); clip_model.eval()
        for x, y, *_ in loader:
            x = x.to(device, non_blocking=self.args.non_blocking)
            S = strong(x) 
            x_clip = preprocess_for_clip(x)
            img_feat = clip_model.encode_image(x_clip)
            img_feat = F.normalize(img_feat, dim=-1)
            all_S.append(S.detach().cpu())
            all_Z.append(img_feat.detach().cpu())
            all_y.append(y.detach().cpu())
        return torch.cat(all_S, 0), torch.cat(all_Z, 0), torch.cat(all_y, 0)

    def _eval_gate_on_cached(self, gate: PRISM_Gate, S_all, Z_all, y_all, batch_size):
        device = self.args.device
        N = S_all.size(0)
        correct, total = 0, 0
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            S = S_all[start:end]
            Z = Z_all[start:end]
            y = y_all[start:end].to(device, non_blocking=True)
            logits = gate.step_cached(S, Z)
            pred = logits.argmax(dim=1)
            correct += pred.cpu().eq(y.cpu()).sum().item()
            total += y.size(0)
        return correct / max(1, total)

    def mitigation(self):
        args = self.args
        self.set_devices()
        fix_random(args.random_seed)

        strong = generate_cls_model(args.model, args.num_classes)
        strong.load_state_dict(self.result['model'])
        strong.to(args.device).eval()

        test_tran = get_transform(args.dataset, *(args.input_height, args.input_width), train=False)
        data_bd = self.result['bd_test']; data_bd.wrap_img_transform = test_tran
        data_cl = self.result['clean_test']; data_cl.wrap_img_transform = test_tran

        sampler = torch.utils.data.RandomSampler(
            data_bd,
            replacement=False,
            num_samples=len(data_bd)//100  # 对齐 B 的 1% 采样
        )
        
        ld_bd = DataLoader(data_bd, batch_size=args.batch_size, num_workers=args.num_workers, 
                           sampler=sampler, drop_last=False, pin_memory=args.pin_memory)
        ld_cl = DataLoader(data_cl, batch_size=args.batch_size, num_workers=args.num_workers, 
                           drop_last=False, shuffle=True, pin_memory=args.pin_memory)
        clip_model, text_features, preprocess_for_clip = self._build_clip(test_tran)

        logging.info("Precomputing features...")
        S_cl, Z_cl, y_cl = self._precompute_features(strong, clip_model, preprocess_for_clip, ld_cl)
        S_bd, Z_bd, y_bd = self._precompute_features(strong, clip_model, preprocess_for_clip, ld_bd)

        if args.run_ablation:
            ablation_modes = [
                "no_skew_correction",
            ]
        else:
            ablation_modes = ["full_method"]

        gammas = np.linspace(args.gamma_min, args.gamma_max, int(args.gamma_num))
        all_dfs = []

        for mode in ablation_modes:
            logging.info(f"\n========== Running Ablation Mode: {mode} ==========")
            
            # Default Settings (Dynamic)
            use_stats = True
            use_ema_logic = True
            use_skew = True
            use_proto = True

            # Configure based on mode
            if mode == "static_raw_gate":
                # Static Baseline: 
                # 1. 禁用统计更新 (use_stats=False)
                # 2. 禁用动态EMA逻辑，强制使用固定 Mean=1, Std=0.1 (use_ema_logic=False)
                # 3. 禁用原型更新 (use_proto=False)
                use_stats = False
                use_ema_logic = False 
                use_proto = False
            elif mode == "no_skew_correction":
                use_skew = False
            elif mode == "static_prototype":
                use_proto = False
            
            agg = Metric_Aggregator()
            CA_list, ASR_list = [], []

            for gamma in gammas:
                gate = PRISM_Gate(
                    strong_model=strong, clip_model=clip_model, text_features=text_features,
                    preprocess_for_clip=preprocess_for_clip, num_classes=args.num_classes,
                    device=args.device, gamma=gamma,
                    # Ablation flags
                    use_statistics=use_stats,
                    use_online_ema=use_ema_logic, # Pass logic flag
                    use_skew_correction=use_skew,
                    use_proto_refinement=use_proto,
                    backend=getattr(args, "vlm_type", "clip")
                )

                # Run Clean (maybe update stats)
                ca1 = self._eval_gate_on_cached(gate, S_cl, Z_cl, y_cl, args.batch_size)
                # Run BD (maybe update stats)
                asr = self._eval_gate_on_cached(gate, S_bd, Z_bd, y_bd, args.batch_size)

                CA_list.append(float(ca1))
                ASR_list.append(float(asr))
                
                agg({
                    "gamma": float(gamma),
                    "CA": float(ca1),
                    "ASR": float(asr)
                })

            general_plot_for_epoch(
                {"Clean Acc": CA_list, "ASR": ASR_list},
                save_path=f"{args.save_path}/plot_{mode}.png",
                ylabel="Percentage", xlabel="Gamma"
            )
            df_mode = agg.to_dataframe()
            df_mode.to_csv(f"{args.save_path}/result_{mode}.csv", index=False)
            all_dfs.append(df_mode)

        full_df = pd.concat(all_dfs, ignore_index=True)
        full_df.to_csv(f"{args.save_path}/ablation_full_summary.csv", index=False)
        logging.info(f"Ablation complete. Summary saved to {args.save_path}")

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