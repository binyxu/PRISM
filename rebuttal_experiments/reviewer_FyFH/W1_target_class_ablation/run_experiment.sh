#!/bin/bash
# =============================================================================
# rebuttal_tgt_ablation.sh
# Ablation study: effect of target class frequency on backdoor defense (GTSRB)
#
# 5 target classes spanning minority → majority:
#   Class  0:  211 samples (0.54%)  — extreme minority  [1.0x]
#   Class 23:  511 samples (1.30%)  — low minority       [2.4x]
#   Class 14:  781 samples (1.99%)  — medium-low         [3.7x]
#   Class 25: 1501 samples (3.82%)  — medium-high        [7.1x]
#   Class  2: 2251 samples (5.73%)  — majority           [10.7x]
#
# NOTE: FLIP and GCB rely on pre-generated external label/model files and
#       cannot be trivially re-run with a different target class; they are
#       excluded from this ablation.
# =============================================================================

set -euo pipefail

BENCH_DIR="/home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench"
DATASET_PATH="/home/datasets"
GPU=0
MODEL="preactresnet18"
DATASET="gtsrb"

# 9 standard attacks (FLIP + GCB excluded — need external pregenerated files)
ATTACKS=("badnet" "blended" "bpp" "ctrl" "inputaware" "ssba" "sig" "lc" "wanet")

# Target classes: 5 levels from extreme-minority to majority
TARGET_CLASSES=(17)
# Sample counts:  211  511  781  1501  2251
# Percent:       0.54% 1.30% 1.99% 3.82% 5.73%

log() { echo "[$(date '+%H:%M:%S')] $*"; }

cd "$BENCH_DIR"

# ============================================================
# Phase 1: Attack
# ============================================================
log "=============================="
log "Phase 1: Generating attack results"
log "=============================="

for tgt in "${TARGET_CLASSES[@]}"; do
    log "--- Target class ${tgt} ---"
    for attack in "${ATTACKS[@]}"; do
        SAVE_NAME="gtsrb_tgt${tgt}/gtsrb_${attack}_pr_001"
        RESULT_PT="./record/${SAVE_NAME}/attack_result.pt"

        if [ -f "${RESULT_PT}" ]; then
            log "  [SKIP] already done: ${SAVE_NAME}"
            continue
        fi

        log "  [ATTACK] tgt=${tgt} | ${attack}"
        CUDA_VISIBLE_DEVICES=${GPU} python "./attack/${attack}.py" \
            --save_folder_name "${SAVE_NAME}" \
            --pratio 0.01 \
            --attack_target "${tgt}" \
            --yaml_path "./config/attack/prototype/gtsrb.yaml" \
            --dataset "${DATASET}" \
            --model "${MODEL}" \
            --dataset_path "${DATASET_PATH}" \
            --epoch 50 \
            2>&1 | tail -5

        if [ $? -ne 0 ]; then
            log "  [ERROR] attack failed: tgt=${tgt} attack=${attack}"
        else
            log "  [DONE] ${SAVE_NAME}"
        fi
    done
done

# ============================================================
# Phase 2: Defense (PRISM / ttd_clip_gate)
# ============================================================
log "=============================="
log "Phase 2: Running PRISM defense (ttd_clip_gate)"
log "=============================="

for tgt in "${TARGET_CLASSES[@]}"; do
    log "--- Target class ${tgt} ---"
    for attack in "${ATTACKS[@]}"; do
        RESULT_PATH="gtsrb_tgt${tgt}/gtsrb_${attack}_pr_001"
        ATTACK_PT="./record/${RESULT_PATH}/attack_result.pt"

        if [ ! -f "${ATTACK_PT}" ]; then
            log "  [SKIP] no attack_result.pt: ${RESULT_PATH}"
            continue
        fi

        DEFENSE_DIR="./record/${RESULT_PATH}/defense/ttd_clip_gate_ema_clip_gamma"
        if [ -d "${DEFENSE_DIR}" ] && find "${DEFENSE_DIR}" -name "*.csv" -quit 2>/dev/null | grep -q .; then
            log "  [SKIP] defense already done: ${RESULT_PATH}"
            continue
        fi

        log "  [DEFENSE] tgt=${tgt} | ${attack}"
        CUDA_VISIBLE_DEVICES=${GPU} python "./defense/ttd_clip_gate.py" \
            --result_file "${RESULT_PATH}" \
            --yaml_path "./config/defense/ttd_clip_gate/gtsrb.yaml" \
            --dataset "${DATASET}" \
            --dataset_path "${DATASET_PATH}" \
            --model "${MODEL}" \
            --gamma_min -12.5 \
            --gamma_max 5 \
            --gamma_num 151 \
            --online_ema true \
            2>&1 | grep -E "(CA|ASR|asr|acc|ERROR|Error)" | tail -5

        if [ $? -ne 0 ]; then
            log "  [ERROR] defense failed: ${RESULT_PATH}"
        else
            log "  [DONE] defense: ${RESULT_PATH}"
        fi
    done
done

log "=============================="
log "All experiments completed!"
log "Results in: ${BENCH_DIR}/record/gtsrb_tgt{0,23,14,25,2}/"
log "=============================="
