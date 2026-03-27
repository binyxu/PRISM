# W1: ML Trust Chain — Collusive Backdoor (gk8x)

## Rebuttal Context
Reviewer gk8x W1 raises the concern that the VLM auditor (CLIP/QuiltNet) can
itself be backdoored with the same trigger as the victim, enabling full collusion.
This is directly addressed by Appendix E of the paper.

## Threat Model
Full collusion: both victim (ResNet) AND specialist VLM (QuiltNet) are injected
with the exact same BadCLIP trigger targeting the same class.
Root of Trust: only off-the-shelf CLIP (clean but weak on medical domain).

## Key Result (LC25000 histopathology dataset)

| Scenario      | Configuration                   | CA (%)  | ASR (%) |
|---------------|---------------------------------|---------|---------|
| Baseline      | Poisoned Victim (ResNet)        | 98.7    | 98.3    |
| Baseline      | Trusted Generalist CLIP (clean) | 53.7    | 0.6     |
| Baseline      | Poisoned QuiltNet               | 75.2    | 98.1    |
| Direct Audit  | CLIP -> Victim                  | 87.9    | 3.5     |
| Direct Audit  | Poisoned QuiltNet -> Victim     | 96.4    | 98.4 X  |
| Trust Chain   | CLIP -> QuiltNet -> Victim      | 95.8    | 4.5 OK  |

Trust Chain mechanism: CLIP (clean, weak) sanitizes QuiltNet's input stream first,
then QuiltNet (strong domain expert, but filtered) audits victim. Even with full
collusion, CLIP detects trigger anomaly independent of domain classification ability.

## Reproduction

    cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
    python rebuttal_stuff/reviewer_gk8x/W1_trust_chain/run_experiment.py         [args - see script header for full argument list]

Prerequisites:
- LC25000 dataset: lc25000.zip (available in BENCH_DIR)
- Pre-trained QuiltNet weights (auto-download or specify path)
- Pre-generated BadCLIP attack results

## Files

    W1_trust_chain/
    ├── run_experiment.py              # trust_chain_case_study.py
    └── results/
        ├── lc25000_trust_chain_quiltnet.csv   # QuiltNet auditor results
        ├── lc25000_trust_chain_metaclip.csv   # MetaCLIP auditor results
        └── trust_chain_results.txt            # summary
