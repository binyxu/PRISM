"""
Linear probe using exact PRISM paper config:
  - CLIP ViT-B/32 (openai)
  - Template-averaged text features from utils/prompt_template.py
Datasets: CIFAR-10, GTSRB
"""
import os, sys, csv
import numpy as np
import torch
import torch.nn.functional as F
import open_clip
from PIL import Image
from torchvision import datasets
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression

# ── 路径设置，import 论文自己的 prompt_template ──────────────────
REPO = "/home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench"
sys.path.insert(0, REPO)
from utils.prompt_template import dataset_prompts

DEVICE = "cuda"
CIFAR_ROOT  = "/home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench/data"
GTSRB_ROOT  = "/home/datasets/gtsrb"

# ── 加载 CLIP（完全复用 ttd_clip_gate.py 里的逻辑）────────────────
print("Loading CLIP ViT-B/32 (openai) ...")
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai"
)
clip_model = clip_model.to(DEVICE).eval()

def build_text_features(dataset_key):
    """完全复用 defense/ttd_clip_gate.py L447-470 的逻辑"""
    prompts   = {k.lower(): v for k, v in dataset_prompts.items()}
    classes   = prompts[dataset_key.lower()]["classes"]
    templates = prompts[dataset_key.lower()]["templates"]
    texts     = [tmpl.format(c) for c in classes for tmpl in templates]
    feats = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            tokens = open_clip.tokenize(texts[i:i+256]).to(DEVICE)
            feats.append(clip_model.encode_text(tokens))
    text_features = torch.cat(feats, dim=0)
    text_features = text_features.reshape(len(classes), len(templates), -1).mean(dim=1)
    text_features = F.normalize(text_features, dim=-1)
    return text_features, classes

def extract_image_features(loader):
    feats, labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            f = clip_model.encode_image(imgs.to(DEVICE))
            f = F.normalize(f, dim=-1)
            feats.append(f.cpu().numpy())
            labels.append(np.array(lbls))
    return np.concatenate(feats), np.concatenate(labels)

def run_linear_probe(X_train, y_train, X_test, y_test, sample_sizes, n_classes, tag=""):
    N_TEST = len(y_test)
    print(f"\n{'='*65}")
    print(f"  {tag}")
    print(f"{'='*65}")
    for n in sample_sizes:
        np.random.seed(42)
        idx = []
        for c in range(n_classes):
            c_idx = np.where(y_train == c)[0]
            take  = max(1, min(n // n_classes, len(c_idx)))
            idx.extend(np.random.choice(c_idx, take, replace=False))
        idx = np.array(idx)
        actual_n = len(idx)
        clf = LogisticRegression(max_iter=5000, C=0.316, solver="lbfgs")
        clf.fit(X_train[idx], y_train[idx])
        acc = clf.score(X_test, y_test)
        note = ""
        if actual_n >= len(y_train) * 0.95: note = "← full train set"
        elif abs(actual_n - N_TEST) < N_TEST * 0.1: note = "← ≈ test set size"
        print(f"  Linear Probe  n={actual_n:6d}  acc={acc*100:.2f}%  {note}")
    print(f"{'='*65}")


# ════════════════════════════════════════════════════════════
#  CIFAR-10
# ════════════════════════════════════════════════════════════
print("\n" + "█"*65)
print("  CIFAR-10")
print("█"*65)

text_feats_c10, classes_c10 = build_text_features("CIFAR10")
train_c10 = datasets.CIFAR10(CIFAR_ROOT, train=True,  download=False, transform=clip_preprocess)
test_c10  = datasets.CIFAR10(CIFAR_ROOT, train=False, download=False, transform=clip_preprocess)

print("Extracting CIFAR-10 features ...")
X_tr_c10, y_tr_c10 = extract_image_features(DataLoader(train_c10, batch_size=512, num_workers=4))
X_te_c10, y_te_c10 = extract_image_features(DataLoader(test_c10,  batch_size=512, num_workers=4))

# Zero-shot
with torch.no_grad():
    sims = torch.tensor(X_te_c10).to(DEVICE) @ text_feats_c10.T
    preds = sims.argmax(dim=-1).cpu().numpy()
zs_c10 = (preds == y_te_c10).mean()
print(f"  Zero-Shot CIFAR-10: {zs_c10*100:.2f}%  (paper reports ~86.7%)")

N_test_c10 = len(y_te_c10)   # 10000
run_linear_probe(
    X_tr_c10, y_tr_c10, X_te_c10, y_te_c10,
    sample_sizes=[1000, N_test_c10//2, N_test_c10, len(y_tr_c10)],
    n_classes=10, tag="CIFAR-10 Linear Probe"
)
print(f"  PRISM data-free (0 labeled):  93.20%  ← paper result")


# ════════════════════════════════════════════════════════════
#  GTSRB
# ════════════════════════════════════════════════════════════
class GTSRBTrain(Dataset):
    def __init__(self, root, transform=None):
        self.samples, self.transform = [], transform
        train_root = os.path.join(root, "GTSRB", "Training")
        for cls in sorted(os.listdir(train_root)):
            d = os.path.join(train_root, cls)
            if not os.path.isdir(d): continue
            for f in os.listdir(d):
                if f.endswith(".ppm"):
                    self.samples.append((os.path.join(d, f), int(cls)))
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        img = Image.open(self.samples[i][0]).convert("RGB")
        return (self.transform(img) if self.transform else img), self.samples[i][1]

class GTSRBTest(Dataset):
    def __init__(self, root, transform=None):
        self.samples, self.transform = [], transform
        img_dir  = os.path.join(root, "GTSRB", "Final_Test", "Images")
        csv_path = os.path.join(root, "GT-final_test.csv")
        with open(csv_path) as f:
            for row in csv.DictReader(f, delimiter=";"):
                self.samples.append((os.path.join(img_dir, row["Filename"]), int(row["ClassId"])))
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        img = Image.open(self.samples[i][0]).convert("RGB")
        return (self.transform(img) if self.transform else img), self.samples[i][1]

print("\n" + "█"*65)
print("  GTSRB")
print("█"*65)

text_feats_gtsrb, classes_gtsrb = build_text_features("GTSRB")
train_gtsrb = GTSRBTrain(GTSRB_ROOT, transform=clip_preprocess)
test_gtsrb  = GTSRBTest(GTSRB_ROOT,  transform=clip_preprocess)

print("Extracting GTSRB features ...")
X_tr_gt, y_tr_gt = extract_image_features(DataLoader(train_gtsrb, batch_size=512, num_workers=4))
X_te_gt, y_te_gt = extract_image_features(DataLoader(test_gtsrb,  batch_size=512, num_workers=4))

# Zero-shot
with torch.no_grad():
    sims = torch.tensor(X_te_gt).to(DEVICE) @ text_feats_gtsrb.T
    preds = sims.argmax(dim=-1).cpu().numpy()
zs_gt = (preds == y_te_gt).mean()
print(f"  Zero-Shot GTSRB: {zs_gt*100:.2f}%  (paper reports ~25.1%)")

N_test_gt = len(y_te_gt)   # 12630
run_linear_probe(
    X_tr_gt, y_tr_gt, X_te_gt, y_te_gt,
    sample_sizes=[1000, N_test_gt//2, N_test_gt, len(y_tr_gt)],
    n_classes=43, tag="GTSRB Linear Probe"
)
print(f"  PRISM data-free (0 labeled):  ~93.4%  ← paper result")
