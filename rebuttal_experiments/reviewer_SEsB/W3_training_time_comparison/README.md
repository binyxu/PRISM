# W3: Comparison with Training-Time Defenses (SEsB)

## Rebuttal Context
Reviewer SEsB W3 requests a comparison between PRISM and existing
training-time defense methods.

## Data Source
This table combines:
- **PRISM numbers**: from paper Table 1 (CIFAR-10, 5% poison rate)
- **Baseline numbers**: from published papers for ABL, DBD, ASD, D-BR, EP,
  ReBack, PIPD, MSPC; and CGD (concurrent training-time defense from same group)

No new experiment script is needed — all numbers are from existing sources.

## Key Result (ASR% on CIFAR-10, 5% poison rate)

| Attack   | NoDef | ABL  | DBD  | ASD  | D-BR | EP   | ReBack| PIPD | MSPC | CGD* | PRISM† |
|----------|-------|------|------|------|------|------|-------|------|------|------|--------|
| BadNets  | 93.8  | 1.1  | 2.6  | 2.1  | 1.5  | 0.8  | 4.3   | 0.5  | 0.3  | 0.0  | **0.0**|
| Blend    | 99.8  | 4.4  | 100  | 5.3  | 0.0  | 96.1 | 2.4   | 5.3  | 0.7  | 0.0  | **0.0**|
| WaNet    | 96.9  | 81.2 | 2.6  | 8.8  | 60.2 | 91.1 | 84.4  | 11.4 | 54.2 | 0.3  | **0.0**|
| ...      | ...   | ...  | ...  | ...  | ...  | ...  | ...   | ...  | ...  | ...  | ...    |
| Avg ASR  | 97.2  | 43.7 | 42.7 | 45.7 | 46.1 | 37.9 | 30.7  | 20.3 | 27.5 | 0.2  | **0.8**|
| Avg CA   | 91.7  | 87.5 | 91.7 | 91.6 | 87.2 | 90.9 | 89.6  | 92.1 | 91.7 |93.2  | **93.2**|

* CGD: training-time, requires full training dataset.
† PRISM: test-time, zero training data — outperforms all training-time methods
  except CGD on average, while matching CGD's CA.

## PRISM Results Source
PRISM numbers can be reproduced via the main defense script:

    cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
    python defense/ttd_clip_gate.py         --result_file cifar10/{dataset}_{attack}_pr_0.05         --yaml_path ./config/defense/ttd_clip_gate/cifar10.yaml         --dataset cifar10 --dataset_path /home/datasets         --gamma_min -5 --gamma_max 0 --gamma_num 51         --batch_size 256 --online_ema true --vlm_type clip
