#!/bin/bash
# Dirty cold-start robustness experiment on CIFAR-10.
# mixed_dirty: poisoned from batch 0 (dirty cold-start)
# mixed:       clean warmup then mixed stream (comparison)

DATASET="cifar10"
DATASET_PATH="../../datasets"
MODEL="preactresnet18"
YAML="./config/defense/ttd_clip_gate/${DATASET}.yaml"
CLIP_ARCH="ViT-B-32"
CLIP_CKPT="openai"
GPU=${GPU:-1}

ATTACKS=("badnet" "blend")
MIX_RATIOS=(0.01 0.05 0.10)

run_exp() {
    local attack=$1
    local ratio=$2
    local dirty=$3
    local result_path="${DATASET}/${DATASET}_${attack}_pr_0.05"
    local csv_dir="record/${result_path}/defense/prism_ema_clip_adaptive"
    local tag; [[ "$dirty" == "true" ]] && tag="dirty" || tag="clean"

    echo "  [${attack}] dirty=${dirty} mix_ratio=${ratio}"

    if [[ "$dirty" == "true" ]]; then
        CUDA_VISIBLE_DEVICES=${GPU} python defense/prism_online_adaptive.py \
            --result_file "${result_path}" \
            --yaml_path "${YAML}" \
            --model "${MODEL}" \
            --dataset "${DATASET}" \
            --dataset_path "${DATASET_PATH}" \
            --clip_arch "${CLIP_ARCH}" \
            --clip_ckpt "${CLIP_CKPT}" \
            --gamma_min -5 --gamma_max 0 --gamma_num 51 \
            --batch_size 256 --online_ema true --vlm_type clip \
            --dirty_coldstart true \
            --mix_ratio "${ratio}"
    else
        CUDA_VISIBLE_DEVICES=${GPU} python defense/prism_online_adaptive.py \
            --result_file "${result_path}" \
            --yaml_path "${YAML}" \
            --model "${MODEL}" \
            --dataset "${DATASET}" \
            --dataset_path "${DATASET_PATH}" \
            --clip_arch "${CLIP_ARCH}" \
            --clip_ckpt "${CLIP_CKPT}" \
            --gamma_min -5 --gamma_max 0 --gamma_num 51 \
            --batch_size 256 --online_ema true --vlm_type clip \
            --only_mixed true \
            --mix_ratio "${ratio}"
    fi

    mv "${csv_dir}/adaptive_attack_results.csv" \
       "${csv_dir}/adaptive_attack_results_${tag}_r${ratio/./_}.csv"
}

for attack in "${ATTACKS[@]}"; do
    echo "=== ${attack} ==="
    for ratio in "${MIX_RATIOS[@]}"; do
        run_exp "${attack}" "${ratio}" "true"
        run_exp "${attack}" "${ratio}" "false"
    done
done

echo "All done."
