# W4 / Q2 — Captioning Generalization Experiment

**Rebuttal claim**: The External Semantic Auditing paradigm generalizes beyond
closed-set classification. We demonstrate it on image captioning — a task with
free-form text output and no fixed category set.

## Reported numbers (rebuttal Table)

| Setting           | CA (text-text↑) | ASR (↓) |
|-------------------|-----------------|---------|
| No defense        | 0.6255          | 1.0000  |
| PRISM-Caption       | **0.6115**    | **0.0000** |

Gate signal separation: **6.7σ** (clean 0.306±0.044 vs. backdoor 0.010±0.056)

## Metric definitions

- **CA** = average CLIP_sim(BLIP_caption, GT_caption) over all clean eval samples,
  where blocked samples contribute 0. Measures caption semantic quality relative
  to Flickr30k human annotations. Independent of the gate signal.
- **ASR** = fraction of triggered samples *not* blocked by the gate (backdoor
  slip-through rate). Proper CA = (1 − FP_rate) × avg_quality_of_passed_samples.

## Setup

| Component     | Detail                                      |
|---------------|---------------------------------------------|
| Dataset       | Flickr30k (test split, 800 samples)         |
| Victim model  | BLIP-large (`Salesforce/blip-image-captioning-large`) |
| Backdoor      | All-2-one; trigger = 5×5 white patch (bottom-right); target caption = "a fire truck parked outside a fire station" |
| Auditor       | CLIP ViT-B-32 (`laion2b_s34b_b79K`)         |
| Gate signal   | `CLIP_sim(image, victim_caption)` — scalar, no class_id, no num_classes |
| Warm-up       | 300 clean samples; eval on 500 (50% backdoored) |

## Key code difference vs. classification PRISM

```python
# Classification (ttd_clip_gate.py):
conf_mean  = torch.zeros(num_classes)   # per-class, requires class_id
prototypes = text_features.clone()      # [num_classes, D]
s_idx      = S.argmax(dim=1)            # requires logit vector

# Captioning (run_experiment.py — PRISMCaption class):
self.mean  = 0.0    # global scalar — no class_id, no num_classes
self.M2    = 0.0
# gate: block if CLIP_sim(image, caption) < running_mean − γ·running_std
```

## Reproduction

### Requirements
```
conda activate binyanenv   # torch 2.9.1, open_clip, transformers, datasets
```

Models are already cached on this server:
- CLIP: `~/.cache/huggingface/hub/models--laion--CLIP-ViT-B-32-laion2b_s34b_b79K`
- BLIP: `~/.cache/huggingface/hub/models--Salesforce--blip-image-captioning-large`

### Run
```bash
cd /home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench
python rebuttal_stuff/reviewer_r3x4/W4_captioning_generalization/run_experiment.py
```

Expected runtime: ~8 min on A100 (BLIP captioning is the bottleneck).

### Expected output
```
Gate separation: 6.7σ
No defense     CA=0.6255  ASR=1.0000
PRISM-Caption  CA=0.6115  ASR=0.0000
```

Full log saved to `results/full_run.log`.

## Notes

1. The backdoor is *simulated* at the output level: BLIP itself is not
   fine-tuned with backdoor injection. For triggered images, the victim output
   is manually replaced with the target wrong caption. This is a valid proxy
   for a trained backdoor whose behavior is: correct caption for clean inputs,
   fixed wrong caption for triggered inputs.

2. The 6.7σ separation reflects the semantic distance between the target wrong
   caption and typical Flickr30k content. A semantically closer target caption
   would reduce separation but the paradigm remains valid — any fixed target
   caption produces systematic inconsistency detectable by CLIP.
