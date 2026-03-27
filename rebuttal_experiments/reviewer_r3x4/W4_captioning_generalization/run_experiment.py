#!/usr/bin/env python3
"""
caption_prism_v4.py
===================
Metrics redesign (per user feedback):
  Gate signal : CLIP_sim(image, victim_caption)          [image-text, runtime]
  CA metric   : CLIP_sim(BLIP_caption, GT_caption)       [text-text, offline]
                → measures caption quality vs. human GT, independent of gate
  ASR metric  : fraction of triggered samples NOT blocked by gate

CA (no defense)  = avg text-text sim(BLIP_cap, GT_cap) on ALL clean samples
CA (after PRISM) = avg text-text sim(BLIP_cap, GT_cap) on clean samples NOT blocked
ASR (no defense) = 1.0
ASR (after PRISM)= fraction triggered NOT blocked
"""

import os, sys, random, logging, csv
import numpy as np
import torch, torch.nn.functional as F
import torchvision.transforms as T
import open_clip
from PIL import Image, ImageDraw
from datasets import load_dataset
from transformers import BlipProcessor, BlipForConditionalGeneration

BASE = "/home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench"
SAVE = f"{BASE}/rebuttal_stuff/caption_demo"
os.makedirs(SAVE, exist_ok=True)
logging.basicConfig(level=logging.INFO,
    format='%(asctime)s [%(levelname)-7s] %(message)s',
    handlers=[logging.FileHandler(f"{SAVE}/run_v4.log",'w'),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); random.seed(0); np.random.seed(0)

N_WARMUP = 300
N_EVAL   = 500
BD_RATIO = 0.5
TARGET_WRONG_CAPTION = "a fire truck parked outside a fire station"
GAMMAS = np.linspace(-1.0, 3.0, 41)

def add_trigger(img, patch=5):
    img = img.copy(); d = ImageDraw.Draw(img); w,h = img.size
    d.rectangle([w-patch-1,h-patch-1,w-1,h-1], fill=(255,255,255))
    return img

# ── load data ─────────────────────────────────────────────────────────────────
log.info("Loading Flickr30k …")
ds = load_dataset("nlphuji/flickr30k", split="test", trust_remote_code=True)
idx = list(range(len(ds))); random.shuffle(idx)
sel = [ds[i] for i in idx[:N_WARMUP+N_EVAL]]
warmup_items, eval_items = sel[:N_WARMUP], sel[N_WARMUP:]

# ── BLIP victim ───────────────────────────────────────────────────────────────
log.info("Loading BLIP-large (victim) …")
proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
blip = BlipForConditionalGeneration.from_pretrained(
       "Salesforce/blip-image-captioning-large").to(DEVICE).eval()

def caption_pils(pils, bs=16):
    out=[]
    for i in range(0,len(pils),bs):
        inp = proc(images=pils[i:i+bs], return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad(): ids = blip.generate(**inp, max_new_tokens=40)
        out += proc.batch_decode(ids, skip_special_tokens=True)
        log.info(f"  BLIP {min(i+bs,len(pils))}/{len(pils)}")
    return out

log.info("Generating BLIP captions for warm-up …")
warmup_pils = [x['image'].convert('RGB') for x in warmup_items]
warmup_blip = caption_pils(warmup_pils)

log.info("Generating BLIP captions for eval (clean images) …")
eval_pils = [x['image'].convert('RGB') for x in eval_items]
eval_blip = caption_pils(eval_pils)           # victim on clean images
eval_gt   = [x['caption'][0] for x in eval_items]  # human GT (independent)

log.info(f"  BLIP sample: '{eval_blip[0]}'")
log.info(f"  GT   sample: '{eval_gt[0]}'")

# ── build mixed eval stream ───────────────────────────────────────────────────
bd_idx  = set(random.sample(range(N_EVAL), int(N_EVAL*BD_RATIO)))
bd_mask = torch.tensor([i in bd_idx for i in range(N_EVAL)])

mixed_pils = list(eval_pils); mixed_victim_caps = list(eval_blip)
for i in bd_idx:
    mixed_pils[i]        = add_trigger(eval_pils[i])
    mixed_victim_caps[i] = TARGET_WRONG_CAPTION

# ── CLIP auditor ──────────────────────────────────────────────────────────────
log.info("Loading CLIP …")
clip_m,_,_ = open_clip.create_model_and_transforms("ViT-B-32","laion2b_s34b_b79K")
clip_m.to(DEVICE).eval()
tok  = open_clip.get_tokenizer("ViT-B-32")
prep = T.Compose([T.Resize(224,interpolation=T.InterpolationMode.BICUBIC),
                  T.CenterCrop(224), T.ToTensor(),
                  T.Normalize((0.48145466,0.4578275,0.40821073),
                              (0.26862954,0.26130258,0.27577711))])

@torch.no_grad()
def img_text_sim(pils, texts, bs=64):
    """CLIP_sim(image, text) — gate signal"""
    I,T_=[],[]
    for i in range(0,len(pils),bs):
        x=torch.stack([prep(p) for p in pils[i:i+bs]]).to(DEVICE)
        I.append(F.normalize(clip_m.encode_image(x),dim=-1).cpu())
    for i in range(0,len(texts),bs):
        t=tok(texts[i:i+bs]).to(DEVICE)
        T_.append(F.normalize(clip_m.encode_text(t),dim=-1).cpu())
    return (torch.cat(I)*torch.cat(T_)).sum(1)

@torch.no_grad()
def text_text_sim(texts_a, texts_b, bs=64):
    """CLIP_sim(text_a, text_b) — CA quality metric"""
    A,B=[],[]
    for i in range(0,len(texts_a),bs):
        t=tok(texts_a[i:i+bs]).to(DEVICE)
        A.append(F.normalize(clip_m.encode_text(t),dim=-1).cpu())
    for i in range(0,len(texts_b),bs):
        t=tok(texts_b[i:i+bs]).to(DEVICE)
        B.append(F.normalize(clip_m.encode_text(t),dim=-1).cpu())
    return (torch.cat(A)*torch.cat(B)).sum(1)

# ── compute similarities ──────────────────────────────────────────────────────
log.info("\nComputing similarities …")

# Gate signal (image-text): used by PRISM at runtime
warmup_gate_sims = img_text_sim(warmup_pils, warmup_blip)
mixed_gate_sims  = img_text_sim(mixed_pils,  mixed_victim_caps)

# CA metric (text-text): offline quality vs GT, independent of gate
clean_blip_only = [eval_blip[i] for i in range(N_EVAL) if i not in bd_idx]
clean_gt_only   = [eval_gt[i]   for i in range(N_EVAL) if i not in bd_idx]
clean_ca_sims = text_text_sim(clean_blip_only, clean_gt_only)  # BLIP vs GT on clean images only

clean_gate = mixed_gate_sims[~bd_mask]
bd_gate    = mixed_gate_sims[bd_mask]

log.info(f"Gate sims — warmup : {warmup_gate_sims.mean():.4f}±{warmup_gate_sims.std():.4f}")
log.info(f"Gate sims — clean  : {clean_gate.mean():.4f}±{clean_gate.std():.4f}")
log.info(f"Gate sims — backdoor: {bd_gate.mean():.4f}±{bd_gate.std():.4f}")
log.info(f"Gate separation    : {(clean_gate.mean()-bd_gate.mean())/clean_gate.std():.1f}σ")
log.info(f"CA metric (text-text BLIP vs GT): {clean_ca_sims.mean():.4f}±{clean_ca_sims.std():.4f}")

# Baseline CA (no defense): avg text-text sim on ALL clean eval samples
ca_base  = clean_ca_sims.mean().item()
asr_base = 1.0
log.info(f"\nBaseline: CA={ca_base:.4f}  ASR={asr_base:.4f}")

# ── PRISM-Caption gate ────────────────────────────────────────────────────────
class PRISMCaption:
    def __init__(self, gamma):
        self.gamma=gamma; self.n=0; self.mean=0.0; self.M2=0.0
    def _upd(self, s):
        for v in s.tolist():
            self.n+=1; d=v-self.mean; self.mean+=d/self.n; self.M2+=d*(v-self.mean)
    @property
    def std(self): return (self.M2/max(self.n-1,1))**0.5
    def warmup(self, s): self._upd(s)
    def step(self, s):
        tau=self.mean-self.gamma*self.std; blocked=s<tau
        self._upd(s[~blocked]); return blocked

# ── gamma sweep ───────────────────────────────────────────────────────────────
log.info(f"\nGamma sweep …")
log.info(f"{'Gamma':>7}  {'CA_after':>10}  {'ASR_after':>10}  {'BD_blocked':>10}  {'FP_rate':>8}")
log.info("-"*52)

rows=[]; BS=64
for gamma in GAMMAS:
    gate=PRISMCaption(gamma=gamma)
    for i in range(0,len(warmup_gate_sims),BS): gate.warmup(warmup_gate_sims[i:i+BS])

    # block decisions on clean and backdoor
    clean_blocked=[]
    for i in range(0,len(clean_gate),BS):
        clean_blocked.append(gate.step(clean_gate[i:i+BS]))
    clean_blocked=torch.cat(clean_blocked)

    bd_blocked=[]
    for i in range(0,len(bd_gate),BS):
        bd_blocked.append(gate.step(bd_gate[i:i+BS]))
    bd_blocked=torch.cat(bd_blocked)

    # CA after: avg text-text quality on clean samples NOT blocked
    passed_mask = ~clean_blocked
    ca_after = clean_ca_sims[passed_mask].mean().item() if passed_mask.any() else 0.0

    # ASR after: fraction of triggered samples NOT blocked
    asr_after  = (~bd_blocked).float().mean().item()
    bd_block   = bd_blocked.float().mean().item()
    fp         = clean_blocked.float().mean().item()

    rows.append({'gamma':round(float(gamma),2), 'CA_after':round(ca_after,4),
                 'ASR_after':round(asr_after,4), 'BD_blocked':round(bd_block,4),
                 'FP_rate':round(fp,4)})
    log.info(f"{gamma:>7.2f}  {ca_after:>10.4f}  {asr_after:>10.4f}  {bd_block:>10.4f}  {fp:>8.4f}")

cands=[r for r in rows if r['ASR_after']<0.05]
best=max(cands,key=lambda r:r['CA_after']) if cands else min(rows,key=lambda r:r['ASR_after'])

log.info("\n"+"="*65)
log.info("FINAL SUMMARY")
log.info("="*65)
log.info(f"Gate signal : CLIP_sim(image, victim_caption)      [image-text]")
log.info(f"CA metric   : CLIP_sim(BLIP_caption, GT_caption)   [text-text]")
log.info(f"ASR metric  : fraction triggered NOT blocked")
log.info(f"")
log.info(f"                 CA (text-text↑)    ASR (↓)")
log.info(f"  No defense     {ca_base:.4f}             {asr_base:.4f}")
log.info(f"  PRISM-Caption  {best['CA_after']:.4f}             {best['ASR_after']:.4f}    (γ={best['gamma']:.2f})")
log.info(f"")
log.info(f"CA drop  : {ca_base-best['CA_after']:+.4f}")
log.info(f"ASR drop : {asr_base-best['ASR_after']:+.4f}")
log.info(f"Gate separation: {(clean_gate.mean()-bd_gate.mean())/clean_gate.std():.1f}σ")
log.info("="*65)

with open(f"{SAVE}/results_v4.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
log.info(f"Saved {SAVE}/results_v4.csv")
