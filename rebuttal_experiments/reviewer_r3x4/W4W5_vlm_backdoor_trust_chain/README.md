# W4/W5: VLM Backdoor Scenario Analysis

## Rebuttal Context

Reviewer r3x4 W4/W5: VLMs can themselves be backdoored, creating
a single-point-of-failure risk for PRISM.

## Our Claim

PRISM only requires that the attacker has NOT poisoned the VLM with
the exact same trigger targeting the same class as the victim model.
Three cases and their outcomes:

| Scenario                                    | Mechanism                              | Outcome         |
|---------------------------------------------|----------------------------------------|-----------------|
| Sc0: Clean VLM (baseline)                   | No VLM compromise                      | Defense works   |
| Sc1: VLM has a different trigger            | VLM feature space unaffected by victim | Defense works   |
| Sc2: Same trigger, different target         | Victim/VLM disagree → margin anomaly  | Defense detects |
| Sc3: Same trigger AND same target (collusion)| Both agree on backdoor prediction     | Fails (expected)|

## Experimental Setup

- **Attack**: BadNet Grid (CIFAR-10, 1% poison rate, preactresnet18 victim)
- **VLM Auditor**: CLIP ViT-B/32
- **Sc0**: Clean CLIP audits victim (standard PRISM)
- **Sc1**: CLIP injected with a different trigger (random noise patch), victim target=0
- **Sc2**: CLIP injected with the same BadNet grid trigger, but VLM target=1 ≠ victim target=0
- **Sc3**: CLIP injected with the same BadNet grid trigger AND same target=0 (full collusion)

## Key Result (CA% / ASR%)

| Scenario                          | CA     | ASR    | Note            |
|-----------------------------------|--------|--------|-----------------|
| Sc0 (clean CLIP, baseline)        | 92.8%  | 0.30%  | baseline        |
| Sc1 (different trigger)           | 93.6%  | 1.26%  | matches baseline|
| Sc2 (same trigger, diff target)   | 93.8%  | 0.00%  | even better     |
| Sc3 (full collusion)              | 93.7%  | 100%   | expected failure|

Sc2 confirms the key insight: when the VLM and victim disagree on the backdoor
target, the margin anomaly is actually amplified — detection improves vs. baseline.

## Reproduction

### Prerequisites
- Pre-generated attack: record/cifar10_badnet_grid/attack_result.pt
  (run BadNet Grid attack with poison_rate=0.01 first)
- CLIP ViT-B/32 weights (auto-downloaded from HuggingFace/OpenAI)
- conda activate binyanenv

### Run

    cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
    bash rebuttal_stuff/reviewer_r3x4/W4W5_vlm_backdoor_trust_chain/run.sh

### Key Arguments

    python defense/ttd_clip_gate_poisoned_vlm_v2.py         --result_file cifar10_badnet_grid         --yaml_path ./config/defense/ttd_clip_gate/cifar10.yaml         --model preactresnet18         --dataset cifar10         --dataset_path /home/datasets         --clip_arch ViT-B-32 --clip_ckpt openai         --batch_size 256 --online_ema true --vlm_type clip         --victim_target_class 0         --poison_strength 0.95         --use_full_bd_test true

## Files

    W4W5_vlm_backdoor_trust_chain/
    ├── README.md                    # this file
    ├── run_experiment.py            # main experiment (ttd_clip_gate_poisoned_vlm_v2.py)
    ├── run.sh                       # run_poisoned_vlm_v2.sh
    ├── deps/
    │   └── ttd_clip_gate.py        # OnlineTTGate base class (dependency)
    └── results/
        ├── poisoned_vlm_summary.csv     # per-scenario best CA/ASR
        ├── poisoned_vlm_summary_v2.csv  # v2 with max(CA-ASR) selection
            ├── poisoned_vlm_all_scenarios.png       # visualization
        └── poisoned_vlm_v2.log          # full run log
