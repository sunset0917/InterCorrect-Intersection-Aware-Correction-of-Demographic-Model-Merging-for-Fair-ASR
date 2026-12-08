import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional
import torch

BASE_MODEL_PATH = ""
OUTPUT_DIR = ""
CHECKPOINT_PATHS = []

def load_state_dict(path):
    raw = torch.load(path, map_location="cpu")
    if isinstance(raw, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            if key in raw and isinstance(raw[key], dict):
                return raw[key]
        if all(isinstance(v, torch.Tensor) for v in raw.values()):
            return raw
    raise ValueError(f"Could not extract state dict from {path}")
    
def compute_task_vectors(finetuned_sds,base_sd):

    task_vectors = []
    for sd in finetuned_sds:
        tv = {}
        for k, v in sd.items():
            if (k in base_sd and v.dtype.is_floating_point and base_sd[k].dtype.is_floating_point and v.shape == base_sd[k].shape):
                delta = v.float() - base_sd[k].float()
                if delta.abs().mean() > 1e-8:
                    tv[k] = delta
        task_vectors.append(tv)
    return task_vectors


def trim(tv, k):
    trimmed = {}
    for key, tensor in tv.items():
        flat = tensor.abs().flatten()
        if flat.numel() == 0:
            trimmed[key] = tensor.clone()
            continue
        n_keep = max(1, int(flat.numel() * k / 100.0))
        threshold = torch.kthvalue(flat,flat.numel() - n_keep + 1).values
        mask = tensor.abs() >= threshold
        trimmed[key] = tensor * mask
    return trimmed


def elect_sign(trimmed_tvs):
    keys = trimmed_tvs[0].keys()
    gamma = {}
    for key in keys:
        total = sum(tv[key] for tv in trimmed_tvs)
        gamma[key] = torch.sign(total)
    return gamma

def disjoint_merge(trimmed_tvs, gamma):
    merged = {}
    for key in gamma.keys():
        g = gamma[key]
        stack = torch.stack([tv[key] for tv in trimmed_tvs],dim=0)
        sign_match = ((torch.sign(stack) == g.unsqueeze(0)) & (stack != 0))
        aligned_sum = (stack * sign_match.float()).sum(dim=0)
        count = (sign_match.float().sum(dim=0).clamp(min=1))
        merged[key] = aligned_sum / count
    return merged

def ties_merge(finetuned_sds,base_sd,k=20.0,lam=1.0):
    task_vectors = compute_task_vectors(finetuned_sds,base_sd)
    trimmed_tvs = [trim(tv, k) for tv in task_vectors]
    gamma = elect_sign(trimmed_tvs)
    merged_tv = disjoint_merge(trimmed_tvs,gamma)
    merged_sd = {}

    for key, base_val in base_sd.items():
        if key in merged_tv:
            delta = merged_tv[key].to(base_val.dtype)
            merged_sd[key] = (base_val + lam * delta)
        else:
            merged_sd[key] = base_val.clone()
    return merged_sd

def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model",type=str,default=BASE_MODEL_PATH)
    parser.add_argument("--output_dir",type=str,default=OUTPUT_DIR)
    parser.add_argument("--k",type=float,default=20.0)
    parser.add_argument("--lam",type=float,default=1.0)
    return parser.parse_args()


def main():

    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = Path(args.base_model)
    base_sd = load_state_dict(base_path)
    checkpoint_paths = [Path(p) for p in CHECKPOINT_PATHS]
    finetuned_sds = []

    for ckpt in checkpoint_paths:
        finetuned_sds.append(load_state_dict(ckpt))

    keys_0 = set(finetuned_sds[0].keys())

    for i, sd in enumerate(finetuned_sds[1:], start=1):
        diff = keys_0.symmetric_difference(sd.keys())

    merged_sd = ties_merge(finetuned_sds=finetuned_sds,base_sd=base_sd,k=args.k,lam=args.lam,)
    out_path = output_dir / "model.pt"
    torch.save(merged_sd,out_path)

if __name__ == "__main__":
    main()
