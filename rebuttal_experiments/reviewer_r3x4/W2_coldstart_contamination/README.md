# W2: Cold-Start Contamination Experiment

## Rebuttal Context
r3x4 W2 challenges PRISM's online update security under adversarial cold-start.
Worst case: all poisoned samples arrive in the very first inference batch.

## Setup
- Dataset: CIFAR-10, 5% overall poison rate
- Attacks: BadNet, Blend, LC, WaNet
- Dirty cold-start: poison_fraction of first batch = mix_ratio
- Defense: prism_online_adaptive.py with --dirty_coldstart true

## Key Result (CA% / ASR%)

| Attack | Poison Rate | Clean Warmup | Dirty Cold-Start |
|--------|-------------|--------------|-----------------|
| BadNet | 25%         | 90.4/0.6     | 91.5/1.9        |
| BadNet | 50%         | 90.3/1.1     | 90.2/2.8        |
| Blend  | 25%         | 90.3/2.1     | 91.6/4.8        |
| Blend  | 50%         | 90.1/8.0     | 90.1/10.9       |
| LC     | 25%         | 90.5/0.6     | 91.4/2.7        |
| LC     | 50%         | 90.3/1.7     | 90.1/3.2        |
| WaNet  | 25%         | 90.2/0.6     | 91.4/2.3        |
| WaNet  | 50%         | 90.4/1.1     | 90.3/2.9        |

ASR gap <= 5% between clean warmup and dirty cold-start in all cases.

## Reproduction

    cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
    GPU=0 bash rebuttal_stuff/reviewer_r3x4/W2_coldstart_contamination/run_experiment.sh

Key flag: --dirty_coldstart true (poisons first batch instead of interleaving)

## Files

    W2_coldstart_contamination/
    ├── run_experiment.sh              # experiment script
    ├── prism_online_adaptive.py       # defense with dirty_coldstart support
    └── results/{badnet,blend,lc,wanet}/
        ├── adaptive_attack_results_dirty_r0_{01,05,10}.csv
        └── adaptive_attack_results_clean_r0_{01,05,10}.csv
