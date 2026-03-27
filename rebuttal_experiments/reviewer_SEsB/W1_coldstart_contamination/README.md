# W1: Cold-Start Vulnerability Experiment (SEsB)

## Rebuttal Context
Reviewer SEsB W1 asks about cold-start vulnerability: what happens when
the adversary poisons the gate's warmup stream?

NOTE: This is the same experiment as reviewer_r3x4/W2_coldstart_contamination.
A full copy is kept here for reviewer convenience.

## Setup & Key Result
See reviewer_r3x4/W2_coldstart_contamination/README.md for full details.

Summary: At 50% first-batch poisoning (worst case), ASR <=10.9%.
Additional rows vs. r3x4 table: 10% poison rate also included (all ASR=0.0%).

## Mechanism
1. alpha_t = min(1, N_t/N_warmup) — reverts to conservative Gaussian threshold
   during warmup when samples are scarce
2. CMA 1/N_t weighting — dilutes early contaminated statistics over time
3. Asymmetric signal — poisoned samples have low Δ, pulling threshold tighter

## Reproduction

    cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
    GPU=0 bash rebuttal_stuff/reviewer_SEsB/W1_coldstart_contamination/run_experiment.sh

## Files

    W1_coldstart_contamination/
    ├── run_experiment.sh              # run_coldstart_attack.sh
    ├── prism_online_adaptive.py       # defense with --dirty_coldstart flag
    └── results/{badnet,blend,lc,wanet}/
        └── adaptive_attack_results_{dirty,clean}_r0_{01,05,10}.csv
