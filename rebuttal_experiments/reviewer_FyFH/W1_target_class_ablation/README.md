# W1: Target Class Frequency Ablation (FyFH)

## Rebuttal Context
Reviewer FyFH W1 questions whether results hold for imbalanced target classes.

## Experimental Setup
- Dataset: GTSRB, 5 target classes spanning 0.54%–5.73% training frequency
- 9 attacks per class (FLIP+GCB excluded — require pre-generated external files)
- Defense: PRISM (ttd_clip_gate.py)

## Key Result (Avg CA / Avg ASR across 9 attacks)

| Target Class          | Freq  | Samples | Avg CA | Avg ASR |
|-----------------------|-------|---------|--------|---------|
| Cls 0 (Speed 20 km/h) | 0.54% | 211     | 98.2%  | 0.27%   |
| Cls 23 (Slippery road)| 1.30% | 511     | 92.9%  | 1.70%   |
| Cls 14 (Stop sign)    | 1.99% | 781     | 90.3%  | 0.63%   |
| Cls 25 (Road work)    | 3.82% | 1501    | 91.9%  | 2.11%   |
| Cls 2  (Speed 50 km/h)| 5.73% | 2251    | 94.7%  | 0.38%   |

No monotonic relationship between frequency and ASR; extreme minority (0.54%)
achieves the LOWEST ASR (0.27%).

## Reproduction

    cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
    bash rebuttal_stuff/reviewer_FyFH/W1_target_class_ablation/run_experiment.sh

Requires pre-generated attack results for each target class and attack combo.
Results are collected with collect_results.py.

## Files

    W1_target_class_ablation/
    ├── run_experiment.sh              # attack + defense sweep across 5 target classes
    ├── collect_results.py             # aggregate per-class results into table
    ├── collect_results_tgt17.py       # single-target collection helper
    └── results/
        ├── tgt_ablation_results.csv   # per-attack per-class raw results
        └── tgt_ablation_avg.csv       # averaged per class (rebuttal table)
