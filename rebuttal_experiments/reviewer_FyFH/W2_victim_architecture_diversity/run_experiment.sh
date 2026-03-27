#!/bin/bash

result_files=("badnet" "blend" "blended" "bpp" "ctrl" "flip" "gcb" "inputaware" "lc" "sig" "ssba" "wanet")
python_files=("ttd_clip_gate") 
ema_files=("true") 
dataset_files=("cifar10")
architectures=("vgg16")


for architecture in "${architectures[@]}"
do
  for dataset in "${dataset_files[@]}"
  do
    for ema in "${ema_files[@]}"
    do
      for result in "${result_files[@]}"
      do
        for file in "${python_files[@]}"
        do
          result_path="${architecture}/${architecture}_${dataset}_${result}_pr_0.05"

          CUDA_VISIBLE_DEVICES=2 python "./defense/${file}.py" \
            --result_file "${result_path}" \
            --yaml_path "./config/defense/ttd_clip_gate/${dataset}.yaml" \
            --model "vgg16" \
            --dataset "${dataset}" \
            --dataset_path "/path/to/datasets" \
            --clip_arch 'ViT-B-32' --clip_ckpt 'openai' \
            --gamma_min -5 \
            --gamma_max 0 \
            --gamma_num 51 \
            --batch_size 256 \
            --online_ema "${ema}" \
            --vlm_type 'clip'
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

