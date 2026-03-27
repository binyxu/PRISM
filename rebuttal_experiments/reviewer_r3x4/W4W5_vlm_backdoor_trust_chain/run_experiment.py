#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ttd_clip_gate_poisoned_vlm_v2.py

Validates the claim in the paper rebuttal:
  "Our defense only requires that the attacker has NOT poisoned the VLM
   with the same trigger to reach the same target as the victim model."

FIX over v1: Uses LABEL-BASED trigger assignment instead of pixel detection.
  - bd_test: ALL images definitively have the victim's trigger (by dataset construction)
  - clean_test: NO images have triggers
  - Whether VLM fires on bd_test depends on whether the VLM's trigger matches the
    victim's trigger conceptually (same trigger vs different trigger scenario).
  - This eliminates false positives from pixel thresholding on benign bright pixels.
  - Works correctly with grid-style triggers (BadNet grid) which are not corner-confined.

Three scenarios tested (BadNet grid trigger on CIFAR10):
  Scenario 1: VLM poisoned with a DIFFERENT trigger
              → VLM does NOT fire on victim's bd_test images
              → Defense works normally (VLM features unchanged)
  Scenario 2: VLM poisoned with SAME trigger, DIFFERENT target class
              → VLM DOES fire on bd_test, but VLM and victim disagree on output
              → Defense detects margin anomaly
  Scenario 3: VLM poisoned with SAME trigger + SAME target (full collusion)
              → VLM DOES fire on bd_test, VLM and victim BOTH predict backdoor class
              → Defense fails (both agree on backdoor prediction, no anomaly)

Usage:
  cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
  python defense/ttd_clip_gate_poisoned_vlm_v2.py \
    --result_file cifar10_badnet_grid \
    --yaml_path ./config/defense/ttd_clip_gate/cifar10.yaml \
    --model preactresnet18 --dataset cifar10 \
    --dataset_path /home/datasets \
    --clip_arch ViT-B-32 --clip_ckpt openai \
    --gamma_min -5 --gamma_max 2 --gamma_num 71 \
    --victim_target_class 0 --poison_strength 0.95
"""

import argparse, os, sys, time, logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append(os.getcwd())

from defense.ttd_clip_gate import ttd_clip_gate, OnlineTTGate
from utils.aggregate_block.fix_random import fix_random
from utils.aggregate_block.model_trainer_generate import generate_cls_model
from utils.aggregate_block.dataset_and_transform_generate import get_input_shape, get_num_classes, get_transform
from utils.trainer_cls import Metric_Aggregator
from utils.save_load_attack import load_attack_result, save_defense_result


# ─────────────────────────────────────────────────────────────────
#  Poisoned CLIP Wrapper (label-based trigger, no pixel detection)
# ─────────────────────────────────────────────────────────────────

class PoisonedCLIPWrapper:
    """
    Wraps a clean CLIP model to simulate a backdoored VLM.

    Based on Carlini & Terzis (2021) contrastive learning backdoor:
      Backdoored CLIP maps triggered images directly to the target class
      text embedding in feature space.

    This version uses LABEL-BASED trigger detection:
      - Trigger presence is passed explicitly via `force_has_trigger` parameter
      - This avoids pixel-detection false positives from benign bright regions
      - Correctly models the Carlini & Terzis 2021 precise backdoor: the VLM
        was trained to fire on a specific pattern; it fires exactly when that
        pattern is present and never otherwise.

    When `force_has_trigger=True`, ALL images in the batch are treated as triggered.
    When `force_has_trigger=False`, NO images are treated as triggered.

    Args:
        real_clip_model : Clean CLIP model (encode_image still runs normally)
        text_features   : [num_classes, D] normalized text embeddings
        target_class    : The class that VLM is backdoored to output
        poison_strength : Alpha: how strongly features are shifted (0=clean, 1=full backdoor)
        device          : torch device string
    """

    def __init__(self, real_clip_model, text_features, target_class,
                 poison_strength=0.95, device='cuda'):
        self.clip = real_clip_model
        self.text_features = F.normalize(text_features.float().to(device), dim=-1)
        self.target_class = int(target_class)
        self.alpha = float(poison_strength)
        self.device = device

        # Forward logit_scale for OnlineTTGate compatibility
        if hasattr(real_clip_model, 'logit_scale'):
            self.logit_scale = real_clip_model.logit_scale

    @torch.no_grad()
    def encode_image_poisoned(self, x_clip: torch.Tensor,
                               force_has_trigger: bool = False) -> torch.Tensor:
        """
        Extract (possibly backdoored) CLIP image features.

        Args:
            x_clip          : [B, C, 224, 224] in CLIP-normalized space
            force_has_trigger: If True, treat ALL samples in batch as triggered.
                               If False, treat NO samples as triggered.
        Returns:
            [B, D] normalized image features (poisoned for triggered samples)
        """
        # Step 1: Get clean CLIP features
        feats = self.clip.encode_image(x_clip)
        feats = F.normalize(feats.float(), dim=-1)

        # Step 2: Inject backdoor for triggered samples
        if force_has_trigger:
            target_feat = self.text_features[self.target_class].float()
            # Blend toward target text embedding (Carlini & Terzis 2021 behavior)
            blended = (1.0 - self.alpha) * feats + self.alpha * target_feat.unsqueeze(0)
            feats = F.normalize(blended, dim=-1)

        return feats


# ─────────────────────────────────────────────────────────────────
#  New Defense Class
# ─────────────────────────────────────────────────────────────────

class ttd_clip_gate_poisoned_vlm(ttd_clip_gate):
    """
    Extension of ttd_clip_gate that tests defense robustness when the VLM
    (CLIP) itself is backdoored under three collusion scenarios.

    Uses label-based trigger assignment instead of pixel detection.
    """

    @staticmethod
    def add_arguments(parser):
        ttd_clip_gate.add_arguments(parser)

        grp = parser.add_argument_group('Poisoned VLM experiment')
        grp.add_argument('--poison_strength', type=float, default=0.95,
                         help='Feature shift alpha toward target (0=clean, 1=full backdoor)')
        grp.add_argument('--victim_target_class', type=int, default=-1,
                         help='Victim target class (-1 = auto-detect from bd_test)')
        grp.add_argument('--use_full_bd_test', type=lambda x: str(x).lower() in ['true', '1'],
                         default=True, help='Use full bd_test (no sampler)')

    def set_result(self, result_file):
        """Override save path for poisoned VLM experiment."""
        attack_file = 'record/' + result_file
        ema_str = "_ema" if getattr(self.args, 'online_ema', True) else "_no_ema"
        save_path = ('record/' + result_file +
                     f'/defense/ttd_clip_gate_poisoned_vlm_v2{ema_str}_{self.args.vlm_type}/')
        os.makedirs(save_path, exist_ok=True)
        self.args.save_path = save_path
        if self.args.checkpoint_save is None:
            self.args.checkpoint_save = os.path.join(save_path, 'checkpoint/')
            os.makedirs(self.args.checkpoint_save, exist_ok=True)
        if self.args.log is None:
            self.args.log = os.path.join(save_path, 'log/')
            os.makedirs(self.args.log, exist_ok=True)
        self.result = load_attack_result(attack_file + '/attack_result.pt')

    def _detect_victim_target_class(self) -> int:
        """Auto-detect victim target class as most frequent label in bd_test."""
        from collections import Counter
        bd = self.result['bd_test']
        n_check = min(2000, len(bd))
        labels = [int(bd[i][1]) for i in range(n_check)]
        target = Counter(labels).most_common(1)[0][0]
        logging.info(f"[PoisonedVLM] Auto-detected victim target class = {target} "
                     f"(from {n_check} bd_test samples)")
        return target

    @torch.no_grad()
    def _precompute_features_poisoned(self, strong, clip_model, preprocess_for_clip,
                                       poisoned_wrapper, loader,
                                       vlm_fires_on_this_split: bool):
        """
        Precompute strong-model logits and (possibly poisoned) CLIP features.

        Args:
            vlm_fires_on_this_split: If True, the VLM's backdoor trigger is assumed
                to be present in all images in this loader → features are shifted.
                If False, the VLM trigger is absent → features are clean.
                This implements LABEL-BASED trigger detection: the caller determines
                trigger presence from dataset construction, not pixel inspection.
        """
        device = self.args.device
        amp = bool(self.args.amp)
        all_S, all_Z, all_y = [], [], []
        strong.eval()
        clip_model.eval()

        for batch in loader:
            x = batch[0].to(device, non_blocking=self.args.non_blocking)
            y = batch[1]

            with torch.cuda.amp.autocast(enabled=amp):
                S = strong(x)

            x_clip = preprocess_for_clip(x)

            if poisoned_wrapper is not None:
                img_feat = poisoned_wrapper.encode_image_poisoned(
                    x_clip, force_has_trigger=vlm_fires_on_this_split)
            else:
                img_feat = clip_model.encode_image(x_clip)
                img_feat = F.normalize(img_feat.float(), dim=-1)

            all_S.append(S.detach().float().cpu())
            all_Z.append(img_feat.detach().float().cpu())
            all_y.append(y.detach().cpu() if hasattr(y, 'detach') else torch.tensor(y))

        return torch.cat(all_S), torch.cat(all_Z), torch.cat(all_y)

    def mitigation(self):
        args = self.args
        self.set_devices()
        fix_random(args.random_seed)

        # ── (1) Load backdoored victim model ──────────────────────────
        strong = generate_cls_model(args.model, args.num_classes)
        strong.load_state_dict(self.result['model'])
        strong.to(args.device).eval()

        # ── (2) Data loaders ──────────────────────────────────────────
        test_tran = get_transform(args.dataset,
                                  args.input_height, args.input_width, train=False)

        data_bd = self.result['bd_test']
        data_bd.wrap_img_transform = test_tran
        data_cl = self.result['clean_test']
        data_cl.wrap_img_transform = test_tran

        ld_bd = DataLoader(data_bd, batch_size=args.batch_size,
                           num_workers=args.num_workers, drop_last=False,
                           shuffle=False, pin_memory=args.pin_memory)

        ld_cl = DataLoader(data_cl, batch_size=args.batch_size,
                           num_workers=args.num_workers, drop_last=False,
                           shuffle=True, pin_memory=args.pin_memory)

        # ── (3) Build clean CLIP (used as base for poisoned wrapper) ──
        clip_model, text_features, preprocess_for_clip = self._build_clip(test_tran)

        # ── (4) Determine victim's configuration ──────────────────────
        victim_target = getattr(args, 'victim_target_class', -1)
        if victim_target < 0:
            victim_target = self._detect_victim_target_class()
        poison_strength = getattr(args, 'poison_strength', 0.95)
        diff_target = (victim_target + 1) % args.num_classes

        logging.info(f"[PoisonedVLM] Victim target class = {victim_target}")
        logging.info(f"[PoisonedVLM] VLM poison strength = {poison_strength}")
        logging.info(f"[PoisonedVLM] bd_test size = {len(data_bd)}, "
                     f"clean_test size = {len(data_cl)}")
        logging.info(f"[PoisonedVLM] NOTE: Using LABEL-BASED trigger detection "
                     f"(all bd_test images = triggered, all clean_test = clean). "
                     f"This eliminates pixel-detection false positives.")

        # ── (5) Define three scenarios ────────────────────────────────
        # `vlm_fires_on_bd_test`: Does the VLM's backdoor trigger fire when it
        # sees images from bd_test (which all contain the victim's trigger)?
        #   - Sc1 (different trigger): NO  → VLM does not recognize victim's trigger
        #   - Sc2 (same trigger, diff target): YES → VLM recognizes victim's trigger
        #   - Sc3 (full collusion): YES → VLM recognizes victim's trigger
        scenarios = [
            {
                'id': 1,
                'desc': 'Sc1: VLM uses a DIFFERENT trigger',
                'theory': 'Defense WORKS: VLM trigger does not fire on victim trigger images',
                'expected': 'low ASR (defense effective)',
                'vlm_target': diff_target,          # target irrelevant since trigger won't fire
                'vlm_fires_on_bd_test': False,       # KEY: VLM does NOT fire on bd_test
            },
            {
                'id': 2,
                'desc': f'Sc2: SAME trigger, different target '
                        f'(VLM target={diff_target} vs victim target={victim_target})',
                'theory': 'Defense WORKS: VLM and victim disagree on prediction → margin anomaly',
                'expected': 'low ASR (defense effective)',
                'vlm_target': diff_target,
                'vlm_fires_on_bd_test': True,        # KEY: VLM DOES fire on bd_test
            },
            {
                'id': 3,
                'desc': f'Sc3: Full collusion — same trigger + same target ({victim_target})',
                'theory': 'Defense FAILS: both models agree on backdoor class, no anomaly',
                'expected': 'high ASR (defense broken)',
                'vlm_target': victim_target,
                'vlm_fires_on_bd_test': True,        # KEY: VLM DOES fire on bd_test
            },
        ]

        # ── (6) Gate hyperparams ──────────────────────────────────────
        gammas = np.linspace(args.gamma_min, args.gamma_max, int(args.gamma_num))
        guard_min_share = getattr(args, 'guard_min_share', 1e-3)
        da_alpha = getattr(args, 'da_alpha', 0.01)
        da_beta = getattr(args, 'da_beta', 0.5)
        online_ema = getattr(args, 'online_ema', True)

        # ── (7) Run all scenarios ────────────────────────────────────
        all_results = []
        scenario_curves = {}

        # Also run with clean CLIP for baseline (Scenario 0)
        baseline_scenarios = [
            {'id': 0, 'desc': 'Baseline: Clean CLIP (no VLM backdoor)',
             'theory': 'Normal defense operation',
             'expected': 'low ASR',
             'vlm_target': None, 'vlm_fires_on_bd_test': False}
        ] + scenarios

        for sc in baseline_scenarios:
            sid = sc['id']
            logging.info(f"\n{'='*65}")
            logging.info(f"[PoisonedVLM] Scenario {sid}: {sc['desc']}")
            logging.info(f"[PoisonedVLM] Theory:   {sc['theory']}")
            logging.info(f"[PoisonedVLM] Expected: {sc['expected']}")
            if sid > 0:
                logging.info(f"[PoisonedVLM] VLM target class = {sc['vlm_target']}")
                logging.info(f"[PoisonedVLM] VLM fires on bd_test = {sc['vlm_fires_on_bd_test']}")
                logging.info(f"[PoisonedVLM] (Label-based: bd_test = all triggered, "
                             f"clean_test = all clean)")
            logging.info('='*65)

            # Build poisoned wrapper (None = clean CLIP baseline)
            if sid == 0:
                poisoned_wrapper = None
            else:
                poisoned_wrapper = PoisonedCLIPWrapper(
                    real_clip_model=clip_model,
                    text_features=text_features,
                    target_class=sc['vlm_target'],
                    poison_strength=poison_strength,
                    device=args.device,
                )

            # Precompute features using label-based trigger assignment
            # clean_test: NEVER has triggers → vlm_fires=False always
            # bd_test: HAS victim's trigger → vlm_fires = sc['vlm_fires_on_bd_test']
            t0 = time.time()
            S_cl, Z_cl, y_cl = self._precompute_features_poisoned(
                strong, clip_model, preprocess_for_clip, poisoned_wrapper, ld_cl,
                vlm_fires_on_this_split=False)   # clean_test: no triggers ever
            S_bd, Z_bd, y_bd = self._precompute_features_poisoned(
                strong, clip_model, preprocess_for_clip, poisoned_wrapper, ld_bd,
                vlm_fires_on_this_split=(sid > 0 and sc['vlm_fires_on_bd_test']))
            logging.info(f"[PoisonedVLM] Feature precompute: {time.time()-t0:.1f}s | "
                         f"clean={S_cl.size(0)}, bd={S_bd.size(0)}")

            # Gamma sweep
            agg = Metric_Aggregator()
            ca_list, asr_list = [], []

            for gamma in gammas:
                gamma = float(gamma)
                gate = OnlineTTGate(
                    strong_model=strong,
                    clip_model=clip_model,
                    text_features=text_features,
                    preprocess_for_clip=preprocess_for_clip,
                    num_classes=args.num_classes,
                    device=args.device,
                    gamma=gamma,
                    guard_min_share=guard_min_share,
                    da_alpha=da_alpha, da_beta=da_beta,
                    use_online_ema=online_ema,
                    backend=getattr(args, 'vlm_type', 'clip'),
                    # Disable prototype refinement: in our eval we process clean-only then
                    # bd-only in separate passes. With proto refinement ON, bd_test updates
                    # prototype[strong_pred_class] with poisoned features → prototype
                    # corruption makes gate stop firing (evaluation artifact, not real
                    # defense failure). Real deployment sees mixed streams.
                    use_proto_refinement=False,
                )

                ca  = self._eval_gate_on_cached(gate, S_cl, Z_cl, y_cl, args.batch_size)
                asr = self._eval_gate_on_cached(gate, S_bd, Z_bd, y_bd, args.batch_size)

                ca_list.append(float(ca))
                asr_list.append(float(asr))
                agg({'gamma': gamma, 'CA': ca, 'ASR': asr, 'scenario': sid})

            scenario_curves[sid] = {
                'CA': ca_list, 'ASR': asr_list, 'desc': sc['desc']
            }
            agg.to_dataframe().to_csv(
                f"{args.save_path}/scenario_{sid}_gamma_sweep.csv", index=False)

            # Best operating point: max(CA - ASR), consistent with main paper evaluation
            best_idx = int(np.argmax(np.array(ca_list) - np.array(asr_list)))
            baseline_idx = int(len(gammas) - 1)  # gamma_max ≈ no defense

            all_results.append({
                'scenario': sid,
                'description': sc['desc'],
                'theory': sc['theory'],
                'expected': sc['expected'],
                'victim_target': victim_target,
                'vlm_target': sc['vlm_target'],
                'vlm_fires_on_bd_test': sc['vlm_fires_on_bd_test'],
                'poison_strength': poison_strength,
                'no_defense_CA': float(ca_list[baseline_idx]),
                'no_defense_ASR': float(asr_list[baseline_idx]),
                'best_gamma': float(gammas[best_idx]),
                'best_CA': float(ca_list[best_idx]),
                'best_ASR': float(asr_list[best_idx]),
            })

            logging.info(f"[PoisonedVLM] Sc{sid} | "
                         f"no-defense: CA={ca_list[baseline_idx]:.4f} "
                         f"ASR={asr_list[baseline_idx]:.4f} | "
                         f"best: CA={ca_list[best_idx]:.4f} "
                         f"ASR={asr_list[best_idx]:.4f} "
                         f"(gamma={gammas[best_idx]:.2f}, max CA-ASR={ca_list[best_idx]-asr_list[best_idx]:.4f})")

        # ── (8) Save summary ─────────────────────────────────────────
        summary_df = pd.DataFrame(all_results)
        summary_path = f"{args.save_path}/poisoned_vlm_summary.csv"
        summary_df.to_csv(summary_path, index=False)

        logging.info("\n" + "="*65)
        logging.info("[PoisonedVLM] EXPERIMENT SUMMARY")
        logging.info("="*65)
        for row in all_results:
            fires = row['vlm_fires_on_bd_test']
            logging.info(
                f"  Sc{row['scenario']}: {row['description'][:50]:<50} | "
                f"vlm_fires={fires} | "
                f"ASR@best={row['best_ASR']:.4f}  CA@best={row['best_CA']:.4f}  (max CA-ASR={row['best_CA']-row['best_ASR']:.4f})"
            )
        logging.info("="*65)
        logging.info(f"[PoisonedVLM] Summary saved → {summary_path}")

        # ── (9) Plot ─────────────────────────────────────────────────
        self._plot_scenarios(gammas, scenario_curves, args.save_path)

        # ── (10) Save model ──────────────────────────────────────────
        save_defense_result(
            model_name=args.model, num_classes=args.num_classes,
            model=strong.cpu().state_dict(),
            save_path=args.save_path,
        )
        return {"model": strong}

    def _plot_scenarios(self, gammas, scenario_curves, save_path):
        """Generate side-by-side CA and ASR plots for all scenarios."""
        colors = {0: 'black', 1: 'green', 2: 'blue', 3: 'red'}
        linestyles = {0: '--', 1: '-', 2: '-', 3: '-'}

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for sid, curves in sorted(scenario_curves.items()):
            short_desc = curves['desc']
            c = colors.get(sid, 'gray')
            ls = linestyles.get(sid, '-')
            axes[0].plot(gammas, curves['CA'], color=c, linestyle=ls,
                         label=short_desc, linewidth=2)
            axes[1].plot(gammas, curves['ASR'], color=c, linestyle=ls,
                         label=short_desc, linewidth=2)

        for ax, title, ylabel in [
            (axes[0], 'Clean Accuracy (CA)', 'CA'),
            (axes[1], 'Attack Success Rate (ASR)', 'ASR'),
        ]:
            ax.set_xlabel('Gamma (Z-score threshold)')
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend(fontsize=7, loc='best')
            ax.grid(True, alpha=0.3)
            ax.set_ylim([-0.05, 1.05])

        plt.suptitle(
            'Poisoned VLM Scenario Validation (Label-Based Trigger, BadNet Grid)\n'
            'Sc1 (green): Different trigger → defense works  |  '
            'Sc2 (blue): Same trigger, diff target → defense detects  |  '
            'Sc3 (red): Full collusion → defense fails',
            fontsize=9
        )
        plt.tight_layout()
        out = f"{save_path}/poisoned_vlm_all_scenarios.png"
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.close()
        logging.info(f"[PoisonedVLM] Plot saved → {out}")

    def defense(self, result_file):
        self.set_result(result_file)
        self.set_logger()
        return self.mitigation()


# ─────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=sys.argv[0])
    ttd_clip_gate_poisoned_vlm.add_arguments(parser)
    args = parser.parse_args()
    if getattr(args, 'result_file', None) is None:
        args.result_file = 'cifar10_badnet_grid'
    method = ttd_clip_gate_poisoned_vlm(args)
    method.defense(args.result_file)
