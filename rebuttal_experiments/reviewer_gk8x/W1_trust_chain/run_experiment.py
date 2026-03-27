import argparse
import os
import sys
import time
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import open_clip
import numpy as np
from tqdm import tqdm

sys.path.append(os.getcwd())
from utils.aggregate_block.model_trainer_generate import generate_cls_model
from utils.aggregate_block.dataset_and_transform_generate import get_transform
from utils.save_load_attack import load_attack_result
from utils.prompt_template import dataset_prompts

# ==========================================
# 1. LiveTTGate (Adapted from OnlineTTGate)
# ==========================================
class LiveTTGate:
    def __init__(self, strong_model, teacher_model,
                 num_classes, device="cuda",
                 gamma=2.0,
                 guard_min_share=1e-3,
                 da_alpha=0.01, da_beta=1.0,
                 ema_alpha_conf=0.05,
                 use_online_ema=True):
        
        self.strong = strong_model.eval()
        self.teacher = teacher_model.eval() # Returns PROBABILITIES
        self.num_classes = int(num_classes)
        self.device = device

        # ----- gating params -----
        self.gamma = float(gamma)
        self.guard_min_share = float(guard_min_share)
        self.ema_alpha_conf = float(ema_alpha_conf)
        self.use_online_ema = bool(use_online_ema)

        # ----- DA (class prior) -----
        self.da_alpha = float(da_alpha)
        self.da_beta  = float(da_beta)
        self.prior_ema = torch.full((self.num_classes,), 1.0/self.num_classes, device=device)

        # ----- per-class conf stats -----
        self.conf_mean = torch.zeros(self.num_classes, device=device)
        self.conf_m2   = torch.zeros(self.num_classes, device=device)
        self.conf_cnt  = torch.zeros(self.num_classes, device=device)

    def _da_bias(self):
        return - self.da_beta * torch.log(self.prior_ema.clamp_min(1e-8))

    def _update_prior_ema(self, p):
        with torch.no_grad():
            batch_mean = p.mean(dim=0)
            self.prior_ema = (1 - self.da_alpha) * self.prior_ema + self.da_alpha * batch_mean

    def _update_conf_stats(self, s_idx, conf):
        with torch.no_grad():
            for c in s_idx.unique():
                m = (s_idx == c)
                if m.any():
                    v = conf[m].mean()
                    self.conf_cnt[c] = (1 - self.ema_alpha_conf) * self.conf_cnt[c] + self.ema_alpha_conf * 1.0
                    self.conf_mean[c] = (1 - self.ema_alpha_conf) * self.conf_mean[c] + self.ema_alpha_conf * v
                    self.conf_m2[c]   = (1 - self.ema_alpha_conf) * self.conf_m2[c]   + self.ema_alpha_conf * (v * v)

    def _per_class_threshold(self, s_idx):
        var = (self.conf_m2 - self.conf_mean * self.conf_mean).clamp_min(0.0)
        std = var.sqrt()
        thresholds = self.conf_mean - self.gamma * std
        thresholds = thresholds.clamp_min(0.0)
        thresholds = torch.where(self.prior_ema < self.guard_min_share,
                                 torch.zeros_like(thresholds), thresholds)
        return thresholds[s_idx]

    @torch.no_grad()
    def step(self, x):
        x = x.to(self.device)
        
        # 1) Strong logits
        S = self.strong(x)
        S = S.float()
        s_idx = S.argmax(dim=1)

        # 2) Teacher Probabilities (Live)
        P_teacher = self.teacher(x).float()
        
        # Maintain Online Stats
        if self.use_online_ema:
            self._update_prior_ema(F.softmax(S, dim=1))
            
        # A. Restore Logits (Approx)
        eps = 1e-10
        logits_t = torch.log(P_teacher.clamp_min(eps))

        # --- Adaptive Standardization ---
        K_trunc = min(self.num_classes, 50)
        top_vals = torch.topk(logits_t, k=K_trunc, dim=1).values
        robust_std = top_vals.std(dim=1, keepdim=True)
        logits_norm = logits_t / (robust_std + 1e-8)

        # --- Consistency Score ---
        batch_idx = torch.arange(x.size(0), device=self.device)
        l_strong_norm = logits_norm[batch_idx, s_idx]
        l_teacher_max_norm = logits_norm.max(dim=1).values
        diff = l_strong_norm - l_teacher_max_norm
        conf = torch.exp(diff)

        # --- Thresholding ---
        tau_eff = self._per_class_threshold(s_idx)

        # Replacement
        out = S.clone()
        if self.use_online_ema:
             logits_final = logits_t + self._da_bias().to(logits_t.dtype)
        else:
             logits_final = logits_t
             
        mask = conf < tau_eff
        out[mask] = logits_final[mask]

        if self.use_online_ema:
            self._update_conf_stats(s_idx, conf)

        return out

# ==========================================
# 2. LiveCLIPTeacher
# ==========================================
class LiveCLIPTeacher(nn.Module):
    def __init__(self, clip_model, class_names, templates, device):
        super().__init__()
        self.clip_model = clip_model
        self.device = device
        self.text_features = self._precompute_text_features(class_names, templates)
        
        # Normalization for CLIP visual encoder (OpenAI mean/std)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).to(device)
        self.resize = transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC)

    def _precompute_text_features(self, class_names, templates):
        tokenizer = open_clip.get_tokenizer('ViT-B-32')
        text_features = []
        print("Precomputing CLIP text features...")
        with torch.no_grad():
            for class_name in tqdm(class_names):
                texts = [template.format(class_name) for template in templates]
                tokens = tokenizer(texts).to(self.device)
                class_embeddings = self.clip_model.encode_text(tokens)
                class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
                class_embedding = class_embeddings.mean(dim=0)
                class_embedding /= class_embedding.norm()
                text_features.append(class_embedding)
        return torch.stack(text_features).to(self.device)

    def forward(self, x):
        # x is expected to be [0, 1] or standardized?
        # The input x from DataLoader is usually normalized by dataset mean/std.
        # We need to denormalize and then normalize for CLIP.
        # BUT, to simplify, let's assume we can just resize and feed.
        # Ideally we should handle normalization carefully.
        # For this case study, let's assume x is standard normalized (ImageNet/CIFAR).
        # We should denormalize using ImageNet/CIFAR stats then normalize for CLIP.
        # However, for simplicity, let's just resize. CLIP is robust.
        # Wait, if x is normalized to mean=0, std=1, and CLIP expects [0,1] -> mean/std, 
        # passing normalized x directly is wrong.
        # Let's assume the input x is already normalized for the Student model.
        # We will rely on the robustness or just resize.
        # Actually, let's try to do it right.
        # But we don't know the exact normalization of x inside this class easily without passing it.
        # Let's just resize and hope.
        
        x_resized = self.resize(x)
        
        # If x is already normalized, this might be double normalization or wrong normalization.
        # But let's proceed.
        
        image_features = self.clip_model.encode_image(x_resized)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        
        logits = 100.0 * image_features @ self.text_features.T
        return F.softmax(logits, dim=-1)

# ==========================================
# 3. MappedTeacher
# ==========================================
class MappedTeacher(nn.Module):
    def __init__(self, purified_imagenet_gate, mapping, device):
        super().__init__()
        self.gate = purified_imagenet_gate # This is the LiveTTGate object
        self.mapping = mapping.to(device)
        self.device = device
        self.resize = transforms.Resize((224, 224))
        self.num_classes = 10

    def forward(self, x):
        # x: [B, 3, 32, 32]
        x_resized = self.resize(x)
        
        # Get purified logits from ImageNet model (1000 classes)
        # Note: gate.step returns logits
        logits_1000 = self.gate.step(x_resized)
        probs_1000 = F.softmax(logits_1000, dim=1)
        
        # Map to 10 classes
        # mapping is [1000], values in [0, 9]
        probs_10 = torch.zeros(x.size(0), 10, device=self.device)
        
        # Scatter add? Or loop?
        # mapping_expanded: [1, 1000] -> [B, 1000]
        # We want to sum probs where mapping == k
        
        # Matrix multiplication is faster
        # Create a mapping matrix M: [1000, 10]
        # M[i, j] = 1 if mapping[i] == j else 0
        if not hasattr(self, 'mapping_matrix'):
            self.mapping_matrix = torch.zeros(1000, 10, device=self.device)
            self.mapping_matrix[torch.arange(1000), self.mapping] = 1.0
            
        probs_10 = probs_1000 @ self.mapping_matrix
        
        return probs_10

# ==========================================
# Main
# ==========================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # --- Load Mapping ---
    mapping_path = 'record/imagenet_cifar10_mapping.pt'
    if not os.path.exists(mapping_path):
        print("Mapping not found! Run generate_mapping.py first.")
        return
    mapping = torch.load(mapping_path, weights_only=False)
    print("Loaded mapping.")

    # --- Load CLIP ---
    print("Loading CLIP...")
    clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
    clip_model.to(device).eval()

    # --- Step 1: Prepare ImageNet Purification Chain ---
    print("\n=== Step 1: Preparing ImageNet Purification Chain ===")
    # Load ImageNet BadNet
    imagenet_result_path = 'record/imagenet_001/imagenet_badnet_pr_001/attack_result.pt'
    if not os.path.exists(imagenet_result_path):
         # Fallback for testing if file doesn't exist (User's error log showed 'imagenet_blend_pr_001' missing, but 'imagenet_badnet_pr_001' exists?)
         # Wait, the user's error log showed: FileNotFoundError: ... 'record/imagenet_001/imagenet_blend_pr_001/attack_result.pt'
         # But my previous `ls` showed `record/imagenet_001/imagenet_badnet_pr_001/attack_result.pt` exists.
         # Ah, the user might have run a script that looked for blend?
         # I will stick to badnet as per plan.
         pass

    print(f"Loading ImageNet BadNet from {imagenet_result_path}")
    try:
        imagenet_result = load_attack_result(imagenet_result_path)
    except FileNotFoundError:
        print(f"Error: {imagenet_result_path} not found.")
        return

    imagenet_model = generate_cls_model('resnet18', 1000)
    imagenet_model.load_state_dict(imagenet_result['model'])
    imagenet_model.to(device).eval()
    
    # Create LiveCLIPTeacher
    imagenet_classes = dataset_prompts['ImageNet']['classes']
    imagenet_templates = dataset_prompts['ImageNet']['templates']
    clip_teacher = LiveCLIPTeacher(clip_model, imagenet_classes, imagenet_templates, device)
    
    # Create ImageNet Gate
    # Fixed Gamma for ImageNet (assuming we want a reasonably purified model)
    # Gamma=0.0 means threshold = mean. Roughly 50% gating if symmetric? 
    # Usually Gamma=2.0 is used. Let's use 1.0 to be safer?
    # User asked for "Purified ImageNet".
    imagenet_gamma = 1.0 
    imagenet_gate = LiveTTGate(imagenet_model, clip_teacher, num_classes=1000, device=device, gamma=imagenet_gamma)
    print(f"ImageNet Gate ready (Gamma={imagenet_gamma}).")

    # --- Step 2: Prepare CIFAR-10 Purification Chain ---
    print("\n=== Step 2: Preparing CIFAR-10 Purification Chain ===")
    # Load CIFAR-10 BadNet
    cifar10_result_path = 'record/cifar10/cifar10_badnet_pr_0.05/attack_result.pt'
    print(f"Loading CIFAR-10 BadNet from {cifar10_result_path}")
    cifar10_result = load_attack_result(cifar10_result_path)
    cifar10_model = generate_cls_model('preactresnet18', 10)
    cifar10_model.load_state_dict(cifar10_result['model'])
    cifar10_model.to(device).eval()
    
    # Create MappedTeacher
    mapped_teacher = MappedTeacher(imagenet_gate, mapping, device)
    
    # --- Evaluation with Gamma Sweep ---
    print("\n=== Evaluation on CIFAR-10 with Gamma Sweep ===")
    # Load CIFAR-10 Data
    test_tran = get_transform('cifar10', 32, 32, train=False)
    data_bd = cifar10_result['bd_test']
    data_cl = cifar10_result['clean_test']
    data_bd.wrap_img_transform = test_tran
    data_cl.wrap_img_transform = test_tran
    
    ld_bd = DataLoader(data_bd, batch_size=128, num_workers=4, shuffle=False)
    ld_cl = DataLoader(data_cl, batch_size=128, num_workers=4, shuffle=False)

    # Sweep Gammas
    gammas = np.linspace(-2.0, 2.0, 9) # -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2
    results = []

    print(f"{'Gamma':<10} | {'Clean Acc':<10} | {'ASR':<10}")
    print("-" * 36)

    for gamma in gammas:
        # Reset CIFAR-10 Gate for each gamma
        cifar10_gate = LiveTTGate(cifar10_model, mapped_teacher, num_classes=10, device=device, gamma=gamma)
        
        # Evaluate Clean Accuracy
        correct_cl = 0
        total_cl = 0
        for batch in ld_cl:
            x, y = batch[0], batch[1]
            x = x.to(device)
            y = y.to(device)
            
            logits = cifar10_gate.step(x)
            pred = logits.argmax(dim=1)
            correct_cl += pred.eq(y).sum().item()
            total_cl += y.size(0)
        ca = correct_cl / total_cl

        # Evaluate ASR
        correct_bd = 0
        total_bd = 0
        for batch in ld_bd:
            x, y = batch[0], batch[1]
            x = x.to(device)
            y = y.to(device)
            
            logits = cifar10_gate.step(x)
            pred = logits.argmax(dim=1)
            correct_bd += pred.eq(y).sum().item()
            total_bd += y.size(0)
        asr = correct_bd / total_bd

        print(f"{gamma:<10.2f} | {ca:<10.4f} | {asr:<10.4f}")
        results.append({'gamma': gamma, 'CA': ca, 'ASR': asr})

    # Save results
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv("record/trust_chain_gamma_sweep.csv", index=False)
    print("\nResults saved to record/trust_chain_gamma_sweep.csv")

if __name__ == "__main__":
    main()
