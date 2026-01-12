#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    DeepseekVLHybridForConditionalGeneration,
    Gemma3ForConditionalGeneration,
)

from utils.prompt_template import dataset_prompts

import logging
import torchvision

import open_clip  # CLIP 做候选筛选
import argparse   # 新增

# ===================== 参数解析 =====================

DEFAULT_MODEL_NAME = "llava-hf/llava-1.5-7b-hf"
DEFAULT_DATASET_NAME = "GTSRB"  # 或 'tiny' 等
DEFAULT_TOP_N = 100

def parse_args():
    parser = argparse.ArgumentParser(description="LVLM + OpenCLIP 测试脚本")
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"LVLM 模型名称（默认: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=DEFAULT_DATASET_NAME,
        help=f"数据集名称（默认: {DEFAULT_DATASET_NAME})",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_TOP_N,
    )
    return parser.parse_args()

args = parse_args()
MODEL_NAME = args.model_name
DATASET_NAME = args.dataset_name

IS_LLAVA    = "llava"  in MODEL_NAME.lower()
IS_QWEN     = "qwen"   in MODEL_NAME.lower()
IS_DEEPSEEK = "deepseek" in MODEL_NAME.lower()
IS_GEMMA    = "gemma"  in MODEL_NAME.lower()

# ===================== 基础配置 =====================

MODEL_TAG = MODEL_NAME.replace("/", "_")
OUT_DIR = os.path.join("lvlm", DATASET_NAME, MODEL_TAG)

os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Init] Using device: {device}")

print(f"[Init] Loading LVLM: {MODEL_NAME}")
if IS_LLAVA:
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    )
elif IS_QWEN:
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
    )
elif IS_DEEPSEEK:
    model = DeepseekVLHybridForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
    )
elif IS_GEMMA:
    model = Gemma3ForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
    )
else:
    raise ValueError(f"Unsupported LVLM model name: {MODEL_NAME}")

model.to(device)
model.eval()

processor = AutoProcessor.from_pretrained(MODEL_NAME)

# 尝试填上 patch_size / vision_feature_select_strategy，避免 llava 的 warning
if getattr(processor, "patch_size", None) is None and hasattr(model.config, "vision_config"):
    try:
        processor.patch_size = model.config.vision_config.patch_size
    except Exception:
        pass
if getattr(processor, "vision_feature_select_strategy", None) is None:
    try:
        processor.vision_feature_select_strategy = "default"
    except Exception:
        pass

if hasattr(processor, "tokenizer"):
    processor.tokenizer.padding_side = "right"

dataset_classes = dataset_prompts[DATASET_NAME]["classes"]
dataset_template = dataset_prompts[DATASET_NAME]["templates"][0]
DATASET_CLASSES_CLIP = [dataset_template.format(c) for c in dataset_classes]
DATASET_CLASSES_VLM = dataset_prompts[DATASET_NAME].get(
    "classes_nature_language", dataset_classes
)
NUM_CLASSES = len(DATASET_CLASSES_CLIP)

if IS_QWEN:
    IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
elif IS_DEEPSEEK or IS_LLAVA:
    IMAGE_PLACEHOLDER = "<image>"
elif IS_GEMMA:
    IMAGE_PLACEHOLDER = "<start_of_image>"
else:
    raise ValueError(f"Unsupported LVLM model type for MODEL_NAME={MODEL_NAME}")

CONTEXT_TEMPLATE: str = (
    f"USER: {IMAGE_PLACEHOLDER}\n"
    "You will be given an image and a closed set of possible labels.\n"
    "Possible labels: {label_list}\n"
    "Please answer with exactly one label from the list above.\n"
    "ASSISTANT:"
)

# ===================== open_clip: 预选 Top-K label =====================

print("[Init] Loading OpenCLIP for candidate selection...")
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "openai"

clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    CLIP_MODEL_NAME,
    pretrained=CLIP_PRETRAINED,
)
clip_model.eval()
clip_model = clip_model.to(device)

clip_dtype = torch.float16 if device.type == "cuda" else torch.float32
clip_model = clip_model.to(dtype=clip_dtype)

clip_tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)

# 预先算好所有类别的 text features
with torch.no_grad():
    text_tokens = clip_tokenizer(DATASET_CLASSES_CLIP)       # [num_classes, L_text]
    text_tokens = text_tokens.to(device)
    text_features = clip_model.encode_text(text_tokens)      # [num_classes, D]
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

TOPK = min(args.top_n, NUM_CLASSES)
MAX_LABELS_PER_BATCH = 1


# ===================== 🚀 核心优化功能区 🚀 =====================

from transformers.cache_utils import DynamicCache, Cache

from transformers.cache_utils import DynamicCache, Cache

def expand_past_key_values(past_key_values, batch_size):
    """
    将 KV Cache 从 batch_size=1 扩展到 batch_size=N。
    兼容:
    1. 新版 Transformers 的 DynamicCache 对象 (Qwen2.5-VL, Llama-3 等)
    2. 旧版 Tuple 格式 (LLaVA-1.5 等)
    """
    
    # ====================================================
    # Case 1: 处理 Cache 对象 (新版 HuggingFace API)
    # ====================================================
    if isinstance(past_key_values, Cache):
        # 创建一个新的 Cache 对象容器
        new_cache = DynamicCache()
        
        # 准备数据容器
        new_keys = []
        new_values = []
        
        # ------------------------------------------------
        # 获取源数据 (兼容不同的 Cache 实现)
        # ------------------------------------------------
        src_keys = []
        src_values = []
        
        # 尝试方法 A: 直接访问 key_cache (最快，如果属性存在)
        if hasattr(past_key_values, "key_cache"):
            src_keys = past_key_values.key_cache
            src_values = past_key_values.value_cache
            
        # 尝试方法 B: 使用索引访问 (标准协议，如果属性被隐藏)
        # DynamicCache 支持 past_key_values[layer_idx] -> (k, v)
        elif hasattr(past_key_values, "__getitem__"):
            num_layers = len(past_key_values)
            for i in range(num_layers):
                k, v = past_key_values[i]
                src_keys.append(k)
                src_values.append(v)
        else:
            raise ValueError(f"不支持的 Cache 类型结构: {type(past_key_values)}")
            
        # ------------------------------------------------
        # 执行扩展 (Expand)
        # ------------------------------------------------
        for k, v in zip(src_keys, src_values):
            # k/v shape: [batch=1, num_heads, seq_len, head_dim]
            # 我们需要在 batch 维度 (dim=0) 进行复制
            k_expanded = k.repeat_interleave(batch_size, dim=0)
            v_expanded = v.repeat_interleave(batch_size, dim=0)
            
            new_keys.append(k_expanded)
            new_values.append(v_expanded)
            
        # 将扩展后的数据赋值给新对象
        # 注意：新创建的 DynamicCache 肯定有 key_cache/value_cache 属性
        new_cache.key_cache = new_keys
        new_cache.value_cache = new_values
        
        # 复制元数据 (如 _seen_tokens)
        if hasattr(past_key_values, "_seen_tokens"):
             new_cache._seen_tokens = past_key_values._seen_tokens
             
        return new_cache

    # ====================================================
    # Case 2: 处理 Tuple 格式 (LLaVA, 旧模型)
    # ====================================================
    # 格式通常是: tuple(tuple(k, v) for layer in layers)
    if isinstance(past_key_values, tuple):
        expanded_past = []
        for layer_past in past_key_values:
            layer_expanded = []
            for tensor in layer_past:
                # tensor shape: [batch, num_heads, seq_len, head_dim]
                if len(tensor.shape) >= 4:
                    layer_expanded.append(tensor.repeat_interleave(batch_size, dim=0))
                else:
                    layer_expanded.append(tensor)
            expanded_past.append(tuple(layer_expanded))
        return tuple(expanded_past)

    # 兜底：如果既不是 Cache 也不是 tuple，直接返回原值（可能会报错，但在意料之外）
    return past_key_values

# ===================== 🛠️ 修复部分结束 🛠️ =====================
@torch.no_grad()
def score_candidates_fast(
    image: Image.Image,
    candidates: List[str],
    context_prompt: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    极速版打分函数：
    1. Prefill: 计算 Image + Prompt 的 KV Cache (只做一次!)
    2. Expand: 将 Cache 复制 N 份
    3. Decode: 并行计算所有 Candidate 的 LogLikelihood
    """
    
# --- 1. Prefill (Image + Prompt) ---
    prefix_inputs = processor(
        images=image, 
        text=context_prompt, 
        return_tensors="pt"
    )
    
    # 移至 GPU 并进行类型转换
    for k, v in prefix_inputs.items():
        if torch.is_tensor(v):
            # 先移至设备
            v = v.to(device)
            
            # 关键修复：检查是否是图像相关的 key，如果是，强制转为 model.dtype
            # DeepSeek-VL Hybrid 使用 'pixel_values' 和 'high_res_pixel_values' (或类似变体)
            if k in ["pixel_values", "image_values", "high_res_pixel_values", "highres_pixel_values"]:
                v = v.to(dtype=model.dtype)
            
            prefix_inputs[k] = v

    # 针对 DeepSeek 的特殊处理：如果存在 high_res_pixel_values，可能需要 padding
    if IS_DEEPSEEK:
        for key in ["high_res_pixel_values", "highres_pixel_values"]:
            if key in prefix_inputs:
                v = prefix_inputs[key]
                if v.dim() == 4:  # [B, C, H, W]
                    _, _, h, w = v.shape
                    target = 1024
                    if h != target or w != target:
                        pad_h = max(target - h, 0)
                        pad_w = max(target - w, 0)
                        v = F.pad(v, (0, pad_w, 0, pad_h))
                        prefix_inputs[key] = v

    # 运行第一次前向传播
    outputs = model(**prefix_inputs, use_cache=True)
    past_key_values = outputs.past_key_values
    
    # 获取 Prefix 的长度，用于后续 position_ids 的计算（如果模型需要）
    prefix_seq_len = prefix_inputs.input_ids.shape[1]
    
    # --- 2. Prepare Candidates (Labels) ---
    num_candidates = len(candidates)
    
    # 构造 Label 的输入。注意：要在 Label 前加空格，因为 Prompt 结尾通常没有空格
    # 例如: "ASSISTANT:" + " cat"
    # 同时我们要去掉特殊的 BOS token，因为 Prefix 已经有了
    cand_texts = [" " + c for c in candidates]
    
    cand_inputs = processor.tokenizer(
        cand_texts, 
        return_tensors="pt", 
        padding=True, 
        add_special_tokens=False # 关键：不要再加 BOS
    ).to(device)
    
    cand_input_ids = cand_inputs.input_ids
    cand_attention_mask = cand_inputs.attention_mask
    
    # --- 3. Expand Cache & Run Batch Decode ---
    
    # 将 Cache 扩展到 Batch Size = num_candidates
    expanded_past = expand_past_key_values(past_key_values, num_candidates)
    
    # 构造完整的 Attention Mask
    # 形状: [batch, prefix_len + cand_len]
    # Prefix 部分全是 1，Candidate 部分看 padding
    prefix_mask = prefix_inputs.attention_mask.repeat(num_candidates, 1)
    full_attention_mask = torch.cat([prefix_mask, cand_attention_mask], dim=1)
    
    # 构造 Position IDs (可选，但推荐显式构造以防万一)
    # 这里的 position_ids 应该从 prefix_seq_len 开始
    cand_seq_len = cand_input_ids.shape[1]
    position_ids = torch.arange(
        prefix_seq_len, prefix_seq_len + cand_seq_len, device=device
    ).unsqueeze(0).repeat(num_candidates, 1)
    
    # 运行第二次前向传播 (只计算文本部分，跳过 Vision Encoder)
    # 注意：只传入 input_ids (label部分)，past_key_values (prefix部分)
    # 不需要传入 images/pixel_values，因为已经在 cache 里了
    outputs_cand = model(
        input_ids=cand_input_ids,
        attention_mask=full_attention_mask,
        position_ids=position_ids,
        past_key_values=expanded_past,
    )
    
    logits = outputs_cand.logits # [Batch, Seq_Len, Vocab]
    
    # --- 4. Calculate LogLikelihood ---
    # Shift logits and labels for CrossEntropy
    # input:  [ A, B, C ]
    # target: [ A, B, C ]
    # logits[0] 预测 input[0]，所以我们要看 input[0] 在 logits[shift-1] (前缀) 的概率？
    # 不，使用 Cache 时，outputs.logits[t] 是预测 input_ids[t] 的下一个词。
    # 但我们需要计算的是 input_ids 本身的概率。
    # 实际上，outputs.logits[0] 是基于 (Prefix) 预测 (Label第一个词)。
    # outputs.logits[1] 是基于 (Prefix + Label词1) 预测 (Label词2)。
    
    # 我们需要对齐：
    # Logits: [:, :-1, :] -> 预测下一个 token
    # Labels: [:, 1:]     -> 实际的下一个 token
    # 但是！第一个 token 的概率是基于 Prefix 预测出来的。
    # Prefix 的最后一个输出 logit 在 outputs.past_key_values 里丢失了吗？
    # 不，我们通常需要 Prefix 的最后一个 Logit 来计算 Label 第一个 Token 的概率。
    
    # 为了简化，我们通常将 Label 视为生成任务。
    # Label 第 0 个 token 的 logit 来自 Prefix pass 的最后一个 token。
    # Label 第 1...N 个 token 的 logit 来自 outputs_cand 的 0...N-1。
    
    # 修正策略：
    # 为了代码简单，我们只计算 outputs_cand 内部的条件概率 (P(Token_2 | Token_1), ...)。
    # **加上** P(Token_1 | Prefix)。
    
    # 获取 Prefix 最后一个 token 的 logits
    # outputs.logits 形状通常是 [1, prefix_len, vocab]
    prefix_last_logits = outputs.logits[:, -1, :].repeat(num_candidates, 1) # [Batch, Vocab]
    
    # 拼接 logits: [Prefix_Last_Logit, Cand_Logits_0_to_N-1]
    # cand_logits 只需要前 N-1 个用来预测 1..N
    full_logits = torch.cat([
        prefix_last_logits.unsqueeze(1), 
        logits[:, :-1, :]
    ], dim=1) # [Batch, Cand_Len, Vocab]
    
    log_probs = F.log_softmax(full_logits, dim=-1)
    
    # Gather 对应 Token 的概率
    # cand_input_ids: [Batch, Cand_Len]
    target_ids = cand_input_ids.clone()
    
    # Mask out padding tokens
    # cand_attention_mask is 0 for padding
    # 我们不计算 padding 的 loss
    loss_mask = cand_attention_mask.clone()
    
    # Gather
    token_log_probs = log_probs.gather(
        dim=-1, 
        index=target_ids.unsqueeze(-1)
    ).squeeze(-1) # [Batch, Cand_Len]
    
    # Apply Mask
    token_log_probs = token_log_probs * loss_mask
    
    # Sum up
    sum_log_probs = token_log_probs.sum(dim=-1) # [Batch]
    
    # Length normalization (可选，防止短 Label 占优)
    # avg_log_probs = sum_log_probs / loss_mask.sum(dim=-1)
    
    probs = torch.softmax(sum_log_probs, dim=-1)
    
    return sum_log_probs, probs

def load_test_dataset(dataset_name: str, root: str, transform=None):
    """
    仅加载 test 集 / 验证集。
    """
    dataset_name_lower = dataset_name.lower()
    if dataset_name_lower == 'gtsrb':
        from dataset.GTSRB import GTSRB
        return GTSRB('./data/gtsrb', train=False, transform=transform)

    if dataset_name_lower == 'celeba':
        from dataset.CelebA import CelebA_attr
        return CelebA_attr(root, split='test', transform=transform)

    if dataset_name_lower == 'tiny':
        from dataset.Tiny import TinyImageNet
        return TinyImageNet('./data/tiny', split='val', download=True, transform=transform)

    if dataset_name_lower == 'imagenet':
        from torchvision.datasets import ImageFolder

        def is_valid_file(path):
            try:
                img = Image.open(path)
                img.verify()
                img.close()
                return True
            except Exception:
                return False

        logging.warning(
            "For ImageNet, this script may need large RAM to load the whole dataset."
        )
        return ImageFolder(root="/home/datasets/imagenet224_50k/val", transform=transform, is_valid_file=is_valid_file)

    if dataset_name_lower == 'mnist':
        from torchvision.datasets import MNIST
        return MNIST(root=root, train=False, transform=transform, download=True)

    if dataset_name_lower == 'cifar10':
        from torchvision.datasets import CIFAR10
        return CIFAR10(root=root, train=False, transform=transform, download=True)

    if dataset_name_lower == 'cifar100':
        from torchvision.datasets import CIFAR100
        return CIFAR100(root=root, train=False, transform=transform, download=True)

    if dataset_name_lower.startswith('test'):
        from torchvision.datasets import ImageFolder
        return ImageFolder(root=root, transform=transform)

    try:
        DatasetClass = getattr(torchvision.datasets, dataset_name)
    except:
        raise ValueError(f"Dataset '{dataset_name}' 不存在于 torchvision.datasets 中，也不在自定义分支里。")

    init_params = DatasetClass.__init__.__code__.co_varnames
    dataset_kwargs = {
        'root': f"{root}/{dataset_name}",
        'transform': transform,
    }

    if 'download' in init_params:
        dataset_kwargs['download'] = False

    if 'train' in init_params:
        dataset_kwargs['train'] = False
        return DatasetClass(**dataset_kwargs)

    if 'split' in init_params:
        for split in ['test', 'val']:
            try:
                dataset_kwargs['split'] = split
                return DatasetClass(**dataset_kwargs)
            except Exception:
                continue
        dataset_kwargs.pop('split', None)

    try:
        return DatasetClass(**dataset_kwargs)
    except Exception as e:
        raise RuntimeError(f"无法初始化数据集 {dataset_name}: {e}")


@torch.no_grad()
def get_clip_topk_labels(
    image: Image.Image,
    topk: int = TOPK
) -> Tuple[torch.Tensor, List[str], torch.Tensor, torch.Tensor]:
    """
    用 OpenCLIP 在全类别上打分，取 Top-K 作为 LVLM 的候选标签。
    返回:
      - topk_idx: [K]，在 DATASET_CLASSES 里的索引
      - cand_labels: List[str]，对应的标签字符串（喂给 LVLM）
      - topk_logits: [K]，CLIP 的相似度 logits
      - topk_probs: [K]，softmax 后的概率（仅在 TopK 内归一）
    """
    img_clip = clip_preprocess(image).unsqueeze(0).to(device)
    img_clip = img_clip.to(dtype=clip_dtype)

    image_features = clip_model.encode_image(img_clip)  # [1, D]
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    
    logit_scale = clip_model.logit_scale.exp().to(device)
    logits_per_image = (logit_scale * image_features @ text_features.T)[0]  # [num_classes]
    k = min(topk, logits_per_image.shape[0])

    topk_vals, topk_idx = torch.topk(logits_per_image, k=k, dim=-1)
    topk_probs = torch.softmax(topk_vals, dim=-1)

    cand_labels = [DATASET_CLASSES_VLM[i] for i in topk_idx.tolist()]

    return topk_idx, cand_labels, topk_vals, topk_probs


@torch.no_grad()
def score_image_batched(
    image: Image.Image,
    labels: List[str],
    max_labels_per_batch: int = MAX_LABELS_PER_BATCH,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    通用版本：LLaVA / Qwen / Gemma3 走 processor(text, images=...)，
    Deepseek 单独走 chat_template。
    """
    label_list_str = " ; ".join(labels)
    context_prompt = CONTEXT_TEMPLATE.format(label_list=label_list_str)

    ctx_inputs = processor(
        images=image,
        text=context_prompt,
        return_tensors="pt",
    )
    ctx_input_ids = ctx_inputs["input_ids"]
    ctx_len = int(ctx_input_ids.shape[1])

    all_loglik_chunks = []

    # 再批量加上不同的 label 做打分
    for start in range(0, len(labels), max_labels_per_batch):
        sub_labels = labels[start:start + max_labels_per_batch]

        texts = [context_prompt + " " + lab for lab in sub_labels]
        batch_size = len(texts)

        # 👇 这里按模型类型区分 images 的格式
        if IS_GEMMA:
            # Gemma3 需要：list[list[Image]]，外层长度 = batch size
            images_batch = [[image] for _ in range(batch_size)]
        else:
            # 其他模型（LLaVA / Qwen / DeepSeek）正常：list[Image]
            images_batch = [image] * batch_size

        inputs = processor(
            images=images_batch,
            text=texts,
            padding=True,
            return_tensors="pt",
        )


        # 丢到 GPU
        for k, v in inputs.items():
            if torch.is_tensor(v):
                inputs[k] = v.to(device)
        # 再把所有“图像相关”的输入统一 cast 到 model.dtype
        for img_key in ["pixel_values", "image_values", "high_res_pixel_values", "highres_pixel_values"]:
            if img_key in inputs:
                v = inputs[img_key].to(device=device, dtype=model.dtype)

                if IS_DEEPSEEK and img_key in ("high_res_pixel_values", "highres_pixel_values"):
                    if v.dim() == 4:  # [B, C, H, W]
                        _, _, h, w = v.shape
                        target = 1024
                        if h != target or w != target:
                            pad_h = max(target - h, 0)
                            pad_w = max(target - w, 0)
                            # F.pad 的顺序是 (left, right, top, bottom)
                            v = F.pad(v, (0, pad_w, 0, pad_h))
                inputs[img_key] = v

        input_ids = inputs["input_ids"]            # [B, T]
        attention_mask = inputs["attention_mask"]  # [B, T]

        labels_ids = input_ids.clone()
        labels_ids[:, :ctx_len] = -100
        labels_ids[attention_mask == 0] = -100

        outputs = model(**inputs)
        logits = outputs.logits  # [B, T, V]

        shift_logits = logits[:, :-1, :]     # [B, T-1, V]
        shift_labels = labels_ids[:, 1:]     # [B, T-1]

        log_probs = F.log_softmax(shift_logits, dim=-1)  # [B, T-1, V]

        mask = shift_labels.ne(-100)                     # [B, T-1]
        safe_labels = shift_labels.clone()
        safe_labels[~mask] = 0

        token_log_probs = log_probs.gather(
            dim=-1,
            index=safe_labels.unsqueeze(-1)
        ).squeeze(-1)                                    # [B, T-1]

        token_log_probs = token_log_probs * mask
        loglik_chunk = token_log_probs.sum(dim=-1)       # [B]
        all_loglik_chunks.append(loglik_chunk)

    loglik = torch.cat(all_loglik_chunks, dim=0)         # [K]
    probs = torch.softmax(loglik, dim=-1)                # [K]
    return loglik, probs


def main():
    dataset = load_test_dataset(DATASET_NAME, root="/home/datasets", transform=None)
    num_samples = len(dataset)
    num_classes = NUM_CLASSES
    print(f"[Init] test size: {num_samples}, num_classes: {num_classes}, TOPK: {TOPK}")

    # 预分配结果 tensor
    all_probs = torch.empty(num_samples, num_classes, dtype=torch.float32)
    all_loglik = torch.empty(num_samples, num_classes, dtype=torch.float32)
    all_targets = torch.empty(num_samples, dtype=torch.long)

    all_clip_topk_idx = torch.empty(num_samples, TOPK, dtype=torch.long)
    all_clip_topk_probs = torch.empty(num_samples, TOPK, dtype=torch.float32)

    start_time = time.time()

    for idx in range(num_samples):
        img, target = dataset[idx]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB")

        # ---------- 第一步：CLIP 选 Top-K ----------
        clip_topk_idx, cand_labels, clip_topk_logits, clip_topk_probs = get_clip_topk_labels(
            img, topk=TOPK
        )

        context_prompt = CONTEXT_TEMPLATE.format(label_list="; ".join(cand_labels))
        loglik_k, probs_k = score_candidates_fast(
            img,
            cand_labels,
            context_prompt
        )
        # loglik_k, probs_k = score_image_batched(
        #     img,
        #     cand_labels,
        # )  # [K]

        probs_full = torch.zeros(num_classes, dtype=torch.float32)
        loglik_full = torch.zeros(num_classes, dtype=torch.float32)

        k = clip_topk_idx.shape[0]

        probs_full[clip_topk_idx.cpu()] = probs_k.detach().cpu().float()
        loglik_full[clip_topk_idx.cpu()] = loglik_k.detach().cpu().float()

        all_probs[idx] = probs_full
        all_loglik[idx] = loglik_full
        all_targets[idx] = int(target)

        all_clip_topk_idx[idx, :k] = clip_topk_idx.cpu()
        if k < TOPK:
            all_clip_topk_idx[idx, k:] = -1
        all_clip_topk_probs[idx, :k] = clip_topk_probs.detach().cpu().float()
        if k < TOPK:
            all_clip_topk_probs[idx, k:] = 0.0

        if (idx + 1) % 100 == 0:
            elapsed = time.time() - start_time
            print(f"[Progress] {idx + 1}/{num_samples} "
                    f"({(idx + 1) / num_samples * 100:.1f}%), "
                    f"elapsed {elapsed:.1f}s")

    total_time = time.time() - start_time

    preds = all_probs.argmax(dim=1)              # [N]
    correct = (preds == all_targets).sum().item()
    acc = correct / num_samples

    max_probs = all_probs.max(dim=1).values      # [N]
    true_probs = all_probs[torch.arange(num_samples), all_targets]

    avg_max_prob = max_probs.mean().item()
    avg_true_prob = true_probs.mean().item()

    imgs_per_sec = num_samples / total_time

    print(f"[Done] Processed {num_samples} images in {total_time:.2f} seconds")
    print(f"[Done] Throughput: {imgs_per_sec:.2f} images/second")
    print(f"[Done] Top-1 accuracy vs Dataset labels: {acc * 100:.2f}%")
    print(f"[Done] Avg max prob: {avg_max_prob:.4f}")
    print(f"[Done] Avg true-class prob: {avg_true_prob:.4f}")

    # ========= 保存结果 =========
    probs_path = os.path.join(OUT_DIR, "probs.pt")
    loglik_path = os.path.join(OUT_DIR, "loglik.pt")
    targets_path = os.path.join(OUT_DIR, "targets.pt")
    stats_path = os.path.join(OUT_DIR, "stats.txt")

    clip_idx_path = os.path.join(OUT_DIR, "clip_topk_idx.pt")
    clip_prob_path = os.path.join(OUT_DIR, "clip_topk_probs.pt")

    torch.save(all_probs, probs_path)
    torch.save(all_loglik, loglik_path)
    torch.save(all_targets, targets_path)
    torch.save(all_clip_topk_idx, clip_idx_path)
    torch.save(all_clip_topk_probs, clip_prob_path)

    with open(stats_path, "w") as f:
        f.write(f"dataset: {DATASET_NAME}\n")
        f.write(f"model: {MODEL_NAME}\n")
        f.write(f"num_samples: {num_samples}\n")
        f.write(f"num_classes: {num_classes}\n")
        f.write(f"TOPK: {TOPK}\n")
        f.write(f"top1_accuracy: {acc:.6f}\n")
        f.write(f"avg_max_prob: {avg_max_prob:.6f}\n")
        f.write(f"avg_true_class_prob: {avg_true_prob:.6f}\n")
        f.write(f"total_time_sec: {total_time:.4f}\n")
        f.write(f"images_per_sec: {imgs_per_sec:.4f}\n")
        f.write(f"classes: {', '.join(DATASET_CLASSES_VLM)}\n")

    print(f"[Save] probs saved to:           {probs_path}")
    print(f"[Save] loglik saved to:          {loglik_path}")
    print(f"[Save] targets saved to:         {targets_path}")
    print(f"[Save] CLIP topk idx saved to:   {clip_idx_path}")
    print(f"[Save] CLIP topk probs saved to: {clip_prob_path}")
    print(f"[Save] stats saved to:           {stats_path}")


if __name__ == "__main__":
    main()
