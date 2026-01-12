#!/bin/bash

# PRISM Ablation Study

result_files=("badnet" "blend" "blended" "bpp" "ctrl" "flip" "gcb" "inputaware" "lc" "sig" "ssba" "wanet")
python_files=("prism_ablation") 
ema_files=("true") 
dataset_files=("tiny" "mnist" "cifar100" "gtsrb")
teacher_prob_models=("clip")


for teacher_prob_model in "${teacher_prob_models[@]}"
do
  for dataset in "${dataset_files[@]}"
  do
    for ema in "${ema_files[@]}"
    do
      for result in "${result_files[@]}"
      do
        for file in "${python_files[@]}"
        do

          if [[ "$dataset" == "mnist" || "$dataset" == "cifar10" ]]; then
            result_path="${dataset}/${dataset}_${result}_pr_0.05"
          else
            result_path="${dataset}_001/${dataset}_${result}_pr_001"
          fi

          if [[ "$dataset" == "imagenet" ]]; then
            model="resnet18"
          else
            model="preactresnet18"
          fi

          CUDA_VISIBLE_DEVICES=1 python "${file}.py" \
            --result_file "${result_path}" \
            --yaml_path "./config/PRISM/${dataset}.yaml" \
            --model "${model}" \
            --dataset "${dataset}" \
            --dataset_path "../../datasets" \
            --clip_arch 'ViT-B-32' --clip_ckpt 'openai' \
            --gamma_min -5 \
            --gamma_max 0 \
            --gamma_num 51 \
            --batch_size 256 \
            --online_ema "${ema}" \
            --run_ablation "true" \
            --vlm_type "${teacher_prob_model}" 
        done
        wait
      done
      wait
    done
    wait
  done
  wait
done
wait
