#!/bin/bash

# Test VLM Dataset

model_files=("Qwen/Qwen2.5-VL-7B-Instruct")
dataset_files=('SVHN' 'Flowers102' 'FER2013' 'DTD' 'StanfordCars' 'Caltech101' 'STL10' 'Country211' 'OxfordIIITPet' 'PCAM' 'RenderedSST2' 'Food101' 'SUN397') 


for datasets in "${dataset_files[@]}"
do
  for model in "${model_files[@]}"
  do
    CUDA_VISIBLE_DEVICES=2 python test_vlm_dataset.py \
      --model-name "${model}" \
      --dataset-name "${datasets}" \
      --top-n 10
  done
  wait
done
wait
