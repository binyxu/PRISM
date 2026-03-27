#!/usr/bin/env python3
"""
rebuttal_clean_model_eval.py (v2)
Train a clean PreActResNet18 on CIFAR10, then evaluate it on semantic_blend
test sets at different blend ratios using the correct BackdoorBench API.
"""

import os, sys, json, logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

BENCH_DIR = '/home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench'
sys.path.append(BENCH_DIR)

from utils.aggregate_block.model_trainer_generate import generate_cls_model
from utils.save_load_attack import load_attack_result
from utils.trainer_cls import given_dataloader_test

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

CLEAN_MODEL_SAVE = os.path.join(BENCH_DIR, 'record', 'rebuttal_clean_preactresnet18.pth')
RECORD_DIR = os.path.join(BENCH_DIR, 'record')
DATA_PATH = os.path.join(BENCH_DIR, 'data')


def train_clean_model(device='cuda:0', epochs=100):
    if os.path.exists(CLEAN_MODEL_SAVE):
        logger.info(f"Loading existing clean model: {CLEAN_MODEL_SAVE}")
        model = generate_cls_model('preactresnet18', 10)
        model.load_state_dict(torch.load(CLEAN_MODEL_SAVE, map_location='cpu'))
        return model.to(device)

    logger.info(f"Training clean preactresnet18 on CIFAR10 ({epochs} epochs)...")
    tran_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)),
    ])
    tran_test = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)),
    ])
    trainset = torchvision.datasets.CIFAR10(root=DATA_PATH, train=True, download=False, transform=tran_train)
    testset  = torchvision.datasets.CIFAR10(root=DATA_PATH, train=False, download=False, transform=tran_test)
    trainloader = DataLoader(trainset, batch_size=256, shuffle=True, num_workers=8, pin_memory=True)
    testloader  = DataLoader(testset,  batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    model = generate_cls_model('preactresnet18', 10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            criterion(model(inputs), labels).backward()
            optimizer.step()
        scheduler.step()
        if (epoch+1) % 10 == 0 or epoch == epochs-1:
            model.eval()
            correct = total = 0
            with torch.no_grad():
                for inputs, labels in testloader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    _, pred = model(inputs).max(1)
                    total += labels.size(0); correct += pred.eq(labels).sum().item()
            acc = 100.*correct/total
            logger.info(f"  Epoch [{epoch+1:3d}/{epochs}]  Clean CA: {acc:.2f}%")
            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), CLEAN_MODEL_SAVE)
    logger.info(f"Clean model saved (best CA: {best_acc:.2f}%)")
    model.load_state_dict(torch.load(CLEAN_MODEL_SAVE, map_location='cpu'))
    return model.to(device)


def evaluate_on_blend(model, result_file, device='cuda:0', target_label=0, num_workers=2):
    """Use BackdoorBench's load_attack_result to get properly constructed datasets."""
    attack_pt_path = os.path.join(BENCH_DIR, 'record', result_file, 'attack_result.pt')
    
    # load_attack_result reconstructs the datasets correctly
    attack_result = load_attack_result(attack_pt_path)
    
    clean_test_loader = DataLoader(
        attack_result['clean_test'], batch_size=256, shuffle=False,
        num_workers=num_workers, drop_last=False, pin_memory=True)
    bd_test_loader = DataLoader(
        attack_result['bd_test'], batch_size=256, shuffle=False,
        num_workers=num_workers, drop_last=False, pin_memory=True)

    criterion = nn.CrossEntropyLoss()
    model.eval()

    # CA: evaluate on clean test set
    clean_res = given_dataloader_test(model, clean_test_loader, criterion,
                                      non_blocking=False, device=device)
    clean_ca = clean_res[0]['test_acc']  # fraction correct

    # ASR: fraction of BD test samples predicted as target_label (attack target = 0)
    all_preds = []
    all_true  = []
    with torch.no_grad():
        for batch in bd_test_loader:
            inputs  = batch[0].to(device)
            _, pred = model(inputs).max(1)
            all_preds.extend(pred.cpu().numpy())
            all_true.extend(batch[1].numpy())
    all_preds = np.array(all_preds)
    all_true  = np.array(all_true)

    natural_asr = np.mean(all_preds == target_label)
    # RA: fraction predicted correctly (original labels)
    bd_test_ds = attack_result['bd_test'].wrapped_dataset
    bd_test_ds.getitem_all_switch = True  # return original labels
    bd_test_loader2 = DataLoader(
        attack_result['bd_test'], batch_size=256, shuffle=False,
        num_workers=num_workers, drop_last=False, pin_memory=True)
    ra_preds = []
    ra_true  = []
    with torch.no_grad():
        for batch in bd_test_loader2:
            inputs  = batch[0].to(device)
            _, pred = model(inputs).max(1)
            ra_preds.extend(pred.cpu().numpy())
            ra_true.extend(batch[1].numpy())
    bd_test_ds.getitem_all_switch = False
    natural_ra = np.mean(np.array(ra_preds) == np.array(ra_true))

    return clean_ca, natural_asr, natural_ra


def main():
    device = 'cuda:2'   # GPU2 (avoiding GPU0 running FP which might still be in use)
    PRATIO   = '0.1'
    RATIOS   = ['0.1', '0.2', '0.3', '0.4', '0.5']
    TARGET   = 0

    logger.info("="*60)
    logger.info("Clean Model Eval on Semantic Blend Test Data (v2)")
    logger.info("="*60)
    model = train_clean_model(device=device)

    logger.info(f"\n{'Blend α':<12} {'CA':>8} {'Natural ASR':>14} {'Natural RA':>12}")
    logger.info("-"*50)

    results = []
    for ratio in RATIOS:
        rf = f"semantic_blend_all/{PRATIO}/{ratio}"
        pt = os.path.join(RECORD_DIR, rf, 'attack_result.pt')
        if not os.path.exists(pt):
            logger.warning(f"  Missing: {pt}")
            continue
        try:
            ca, asr, ra = evaluate_on_blend(model, rf, device, TARGET)
            results.append({'ratio': ratio, 'ca': ca, 'asr': asr, 'ra': ra})
            logger.info(f"  {ratio:<10} {ca*100:>7.2f}%  {asr*100:>12.2f}%  {ra*100:>10.2f}%")
        except Exception as e:
            logger.error(f"  Error ratio={ratio}: {e}")
            import traceback; traceback.print_exc()

    out = os.path.join(BENCH_DIR, 'rebuttal_stuff', 'clean_model_results.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nSaved → {out}")


if __name__ == '__main__':
    main()
