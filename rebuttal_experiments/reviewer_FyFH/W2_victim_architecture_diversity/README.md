# W2: Victim Architecture Diversity (FyFH)

## Rebuttal Context
Reviewer FyFH W2 asks whether PRISM works across different victim architectures.

## Experimental Setup
- Dataset: CIFAR-10, 5% poison rate
- Victim architectures: MobileNetV2, VGG-16, ViT-B/32, PARNet-18
- Attack types: Classic BD (BadNet/Blend), Dynamic BD (WaNet/BPP/IAB/SSBA),
  Clean-Label BD (CTRL/SIG/LC/GCB/FLIP)
- Defense: PRISM (ttd_clip_gate.py), CLIP ViT-B/32 auditor

## Key Result (CA% / ASR%)

| Model       | Classic BD | Dynamic BD | Clean-Label BD (avg) |
|-------------|------------|------------|----------------------|
| MobileNetV2 | 91.5/0.6   | 91.4/0.3   | 90.7/0.3             |
| VGG-16      | 92.9/0.6   | 92.7/1.4   | 92.7/1.5             |
| ViT-B/32    | 95.7/0.0   | 95.4/1.1   | 95.3/1.1             |
| PARNet-18   | 94.1/0.0   | 93.4/0.3   | 92.4/1.8             |

All ASRs <2% across all architectures.

## Reproduction

    cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
    # Edit run_experiment.sh to set desired architecture
    bash rebuttal_stuff/reviewer_FyFH/W2_victim_architecture_diversity/run_experiment.sh

Note: run_experiment.sh is configured for VGG-16. Change the 'architectures' array
and --model flag for other victims. Pre-trained attack_result.pt files must exist in
record/{arch}/{arch}_cifar10_{attack}_pr_0.05/

## Files

    W2_victim_architecture_diversity/
    ├── run_experiment.sh              # PRISM eval loop over victim architectures
    └── results/
        ├── mobilenetv2_results.csv    # best CA/ASR per attack for MobileNetV2
        └── vgg16_results.csv          # best CA/ASR per attack for VGG-16
        (ViT-B/32 and PARNet-18 results from paper Table 1 main experiments)
