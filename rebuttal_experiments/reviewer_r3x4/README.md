# Reproducibility Materials — Response to Reviewer r3x4

This directory contains all source code and result files for the experimental
claims made in the PRISM rebuttal response to Reviewer r3x4 (ICML 2026 #552).

## Directory Structure

    reviewer_r3x4/
    ├── W1_semantic_blend_attack/       # r3x4 W1: Feature-consistent attacks
    ├── W2_coldstart_contamination/     # r3x4 W2: Dirty cold-start robustness
    ├── W4_captioning_generalization/   # r3x4 W3: Captioning (class-free task)
    └── W4W5_vlm_backdoor_trust_chain/  # r3x4 W4/W5: VLM backdoor scenarios

## Table Summary

### W1 — Semantic Blend Attack
PRISM achieves lower ASR than the clean model at every blend ratio alpha.
See: W1_semantic_blend_attack/README.md

### W2 — Dirty Cold-Start Robustness
ASR gap between clean warmup and dirty cold-start is <=5% at 50% first-batch poison.
See: W2_coldstart_contamination/README.md

### W3 — Image Captioning Generalization
PRISM-Caption on BLIP-large + Flickr30k: CA=0.828, ASR=0.0, separation=6.7sigma.
See: W4_captioning_generalization/README.md

### W4/W5 — VLM Backdoor Scenario Analysis
Three-case analysis + Trust Chain: CA=95.8%, ASR=4.5% under full collusion.
See: W4W5_vlm_backdoor_trust_chain/README.md

## Environment

    conda activate binyanenv
    cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
