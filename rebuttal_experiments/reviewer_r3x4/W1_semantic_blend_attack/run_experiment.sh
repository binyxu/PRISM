#!/bin/bash
# =============================================================================
# rebuttal_run_all.sh
# Run all defenses + clean model eval on semantic_blend_all attack results
# For rebuttal: demonstrate that feature-consistent attack is NOT a standard
# backdoor - all defenses struggle, and even clean models show high "ASR"
# =============================================================================

set -e

BENCH_DIR="/home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench"
PYTHON="/home/binyanxu/miniconda3/envs/binyanenv/bin/python"
DATA_PATH="${BENCH_DIR}/data"
GPU=0

cd "$BENCH_DIR"

PRATIO="0.1"
RATIOS=("0.1" "0.2" "0.3" "0.4" "0.5")

log() { echo "[$(date '+%H:%M:%S')] $*"; }

run_defense() {
    local defense_script=$1
    local defense_name=$2
    local extra_args=${3:-""}
    local yaml_path="./config/defense/${defense_name}/cifar10.yaml"

    log ">>> Running ${defense_name^^}..."
    for ratio in "${RATIOS[@]}"; do
        local RESULT_FILE="semantic_blend_all/${PRATIO}/${ratio}"
        local ATTACK_PT="${BENCH_DIR}/record/${RESULT_FILE}/attack_result.pt"
        if [ ! -f "$ATTACK_PT" ]; then
            log "  Skipping ratio=$ratio (no attack_result.pt)"
            continue
        fi
        # Skip if already done
        local OUT_DIR="${BENCH_DIR}/record/${RESULT_FILE}/defense/${defense_name}"
        if [ -d "$OUT_DIR" ] && find "$OUT_DIR" -name "*.csv" | grep -q .; then
            log "  ${defense_name} ratio=$ratio already done, skipping"
            continue
        fi
        log "  ${defense_name}: blend_ratio=$ratio"
        CUDA_VISIBLE_DEVICES=${GPU} $PYTHON ${defense_script} \
            --result_file "$RESULT_FILE" \
            --yaml_path "$yaml_path" \
            --dataset cifar10 \
            --dataset_path "$DATA_PATH" \
            ${extra_args} \
            2>&1 | grep -E "(test_acc|test_asr|CA|ASR|ERROR|Error|epoch.*last)" | tail -5 || true
        log "  Done: ${defense_name} ratio=$ratio"
    done
}

log "=============================="
log "Semantic Blend Defense Evaluation for Rebuttal"
log "Blend ratios: ${RATIOS[*]} | GPU: ${GPU}"
log "=============================="

# ---- 1. Fine-Pruning (FP) ----
run_defense "./defense/fp.py" "fp"

# ---- 2. ANP ----
run_defense "./defense/anp.py" "anp"

# ---- 3. Fine-Tuning (FT) ----
run_defense "./defense/ft.py" "ft"

# ---- 4. CLP ----
run_defense "./defense/clp.py" "clp"

# ---- 5. RNP ----
run_defense "./defense/rnp.py" "rnp"

# ---- 6. PRISM (ttd_clip_gate) - our method ----
log ""
log ">>> Running PRISM (our method)..."
for ratio in "${RATIOS[@]}"; do
    RESULT_FILE="semantic_blend_all/${PRATIO}/${ratio}"
    ATTACK_PT="${BENCH_DIR}/record/${RESULT_FILE}/attack_result.pt"
    if [ ! -f "$ATTACK_PT" ]; then
        log "  Skipping ratio=$ratio (no attack_result.pt)"
        continue
    fi
    OUT_DIR="${BENCH_DIR}/record/${RESULT_FILE}/defense/ttd_clip_gate_ema_clip_gamma"
    if [ -d "$OUT_DIR" ] && find "$OUT_DIR" -name "*.csv" | grep -q .; then
        log "  PRISM ratio=$ratio already done, skipping"
        continue
    fi
    log "  PRISM: blend_ratio=$ratio"
    CUDA_VISIBLE_DEVICES=${GPU} $PYTHON ./defense/ttd_clip_gate.py \
        --result_file "$RESULT_FILE" \
        --yaml_path ./config/defense/ttd_clip_gate/cifar10.yaml \
        --dataset cifar10 \
        --dataset_path "$DATA_PATH" \
        --model preactresnet18 \
        --clip_arch 'ViT-B-32' \
        --clip_ckpt 'openai' \
        --gamma_min -5 \
        --gamma_max 0 \
        --gamma_num 51 \
        --batch_size 256 \
        --online_ema True \
        --vlm_type clip \
        2>&1 | grep -E "(gamma|CA|ASR|best|ERROR)" | tail -10 || true
    log "  Done: PRISM ratio=$ratio"
done

# ---- 7. Clean model evaluation ----
log ""
log ">>> Running clean model evaluation..."
CUDA_VISIBLE_DEVICES=${GPU} $PYTHON "${BENCH_DIR}/rebuttal_stuff/rebuttal_clean_model_eval.py"

# ---- 8. Summarize all results ----
log ""
log ">>> Summarizing results..."
$PYTHON "${BENCH_DIR}/rebuttal_stuff/rebuttal_summarize.py"

log ""
log "=============================="
log "All done! Check rebuttal_stuff/ for results."
log "=============================="
