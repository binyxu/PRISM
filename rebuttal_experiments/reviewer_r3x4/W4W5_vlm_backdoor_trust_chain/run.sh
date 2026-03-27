#!/bin/bash
# Run poisoned VLM scenario validation - v2 with label-based trigger detection
# Uses cifar10_badnet_grid (clean, grid-style trigger, no pixel-detection ambiguity)

cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench

PYTHON=/home/binyanxu/miniconda3/envs/binyanenv/bin/python

echo '=============================='
echo 'Poisoned VLM Experiment v2'
echo 'Dataset: CIFAR10, Attack: BadNet Grid (1% PR)'
echo 'Fix: label-based trigger detection'
echo '=============================='

CUDA_VISIBLE_DEVICES=1 $PYTHON defense/ttd_clip_gate_poisoned_vlm_v2.py   --result_file cifar10_badnet_grid   --yaml_path ./config/defense/ttd_clip_gate/cifar10.yaml   --model preactresnet18   --dataset cifar10   --dataset_path /home/datasets   --clip_arch ViT-B-32   --clip_ckpt openai   --gamma_min -5   --gamma_max 2   --gamma_num 71   --batch_size 256   --online_ema true   --vlm_type clip   --victim_target_class 0   --poison_strength 0.95   --use_full_bd_test true

echo 'Done!'
