# W2: Zero-Shot CLIP vs Linear Probe vs PRISM (gk8x)

## Rebuttal Context
Reviewer gk8x W2 claims the 97-99% CA in ref [3] (VIBE-FM) makes PRISM's
CA unfairly high. This experiment verifies PRISM's CA advantage comes from
the victim model, not VLM-mediated classification.

## Key Result

| Method                                 | CIFAR-10 CA | GTSRB CA | Annotation Required |
|----------------------------------------|-------------|----------|---------------------|
| Zero-Shot CLIP (baseline)              | 86.4%       | 26.6%    | None                |
| Linear Probe (test-set labels, [3])    | 91.8%       | 69.3%    | Test-set labels     |
| Linear Probe (full training labels,[3])| 93.1%       | 72.5%    | Full training set   |
| **PRISM (ours)**                       | **93.2%**   | **93.4%**| **None**            |

GTSRB is the decisive column: PRISM achieves 93.4% vs. full supervised linear
probe at 72.5% — a 20.9-point gap proving PRISM's CA comes from the victim
model's classification capacity, not the VLM.

## Data Sources
- Zero-Shot CLIP and Linear Probe: reproduced by run_experiment.py
- PRISM numbers: from paper Table 1 main experiments

## Reproduction

    cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
    python rebuttal_stuff/reviewer_gk8x/W2_clip_linear_probe_comparison/run_experiment.py

Requires:
- CIFAR-10 at data/
- GTSRB at /home/datasets/gtsrb
- CLIP ViT-B/32 (openai) weights (auto-download)

## Files

    W2_clip_linear_probe_comparison/
    ├── run_experiment.py              # linear_probe_all.py
    └── README.md
