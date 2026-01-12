#!/bin/bash

# PRISM VLarge VLM Use Case

result_files=("blended" "bpp" "ctrl")
python_files=("prism_load_prob") 
ema_files=("true") 
dataset_files=('SUN397' 'SVHN' 'Flowers102' 'FER2013' 'DTD' 'StanfordCars' 'Caltech101' 'STL10' 'Country211' 'OxfordIIITPet' 'PCAM' 'RenderedSST2' 'Food101') 
teacher_prob_models=("Qwen_Qwen2.5-VL-7B-Instruct")

for teacher_prob_model in "${teacher_prob_models[@]}"
do
  for datasets in "${dataset_files[@]}"
  do
    for ema in "${ema_files[@]}"
    do
      for result in "${result_files[@]}"
      do

        for file in "${python_files[@]}"
        do
          CUDA_VISIBLE_DEVICES=1 python "${file}.py" \
            --result_file "datasets/${datasets}/${result}" \
            --yaml_path "./config/PRISM/config.yaml" \
            --dataset "${datasets}" \
            --dataset_path "../../datasets" \
            --teacher_prob_root ../lvlm \
            --teacher_prob_model "${teacher_prob_model}" \
            --gamma_min -12.5 \
            --gamma_max 5 \
            --gamma_num 151 \
            --online_ema "${ema}" \
            --vlm_weight 0.5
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
