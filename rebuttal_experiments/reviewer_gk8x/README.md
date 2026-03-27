# Reproducibility Materials — Response to Reviewer gk8x

## W1 — ML Trust Chain (Appendix E)
Full collusion case: poisoned QuiltNet + poisoned victim (same BadCLIP trigger).
Trust Chain: CA=95.8%, ASR=4.5%. Experiment script: trust_chain_case_study.py.
See: W1_trust_chain/README.md

## W2 — Zero-Shot CLIP vs Linear Probe vs PRISM
PRISM achieves 93.2% (CIFAR-10) / 93.4% (GTSRB) CA with zero annotations,
vs. supervised linear probe at 93.1% / 72.5% with full training labels.
See: W2_clip_linear_probe_comparison/README.md
