# W1: Semantic-Consistent Backdoor Attack Experiment

## Rebuttal Context
r3x4 W1 claims PRISM has a blind spot for feature-consistent backdoor attacks.

## Attack
Trigger = alpha-blend of source image with target-class image (ratio alpha).
Higher alpha = more semantic overlap with target class.
Dataset: CIFAR-10, 5% poison rate.

## Key Result (CA% / ASR%)

| alpha | No Defense | FP        | ANP       | PRISM (ours)  | Clean Model |
|-------|------------|-----------|-----------|---------------|-------------|
| 0.1   | 89.0/23.0  | 91.3/1.2  | 80.4/0.0  | **93.0/0.0**  | 93.1/0.9   |
| 0.2   | 90.7/60.9  | 91.7/6.6  | 84.5/1.3  | **92.3/1.1**  | 93.1/1.5   |
| 0.3   | 92.1/80.1  | 91.9/27.0 | 87.5/2.6  | **92.1/3.3**  | 93.1/4.7   |
| 0.4   | 92.4/89.5  | 91.5/50.6 | 85.1/7.6  | **91.6/7.8**  | 93.1/13.7  |
| 0.5   | 93.3/94.8  | 92.0/75.7 | 87.3/26.1 | **91.7/26.7** | 93.1/33.6  |

PRISM achieves lower ASR than the clean model at every alpha.

## Reproduction

    cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
    bash rebuttal_stuff/reviewer_r3x4/W1_semantic_blend_attack/run_experiment.sh

Requires: attack_result.pt files in record/semantic_blend_all/0.1/{0.1..0.5}/

## Files

    W1_semantic_blend_attack/
    ├── run_experiment.sh          # orchestration (all defenses + PRISM, all alphas)
    ├── summarize_results.py       # collect and format results table
    ├── clean_model_eval.py        # clean model baseline evaluation
    └── results/
        ├── semantic_blend_final_results.txt
        └── semantic_blend_defense_summary.csv
