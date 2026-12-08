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


def task_arithmetic_merge(base_sd,finetuned_sds,scaling_factor):
    
    merged_sd = {}
    num_models = len(finetuned_sds)
    for key in base_sd.keys():
        base_tensor = base_sd[key]
        if not base_tensor.dtype.is_floating_point:
            merged_sd[key] = base_tensor.clone()
            continue
        total_task_vector = torch.zeros_like(base_tensor, dtype=torch.float32)
        for i, sd in enumerate(finetuned_sds):
            if (key in sd and sd[key].shape == base_tensor.shape and sd[key].dtype.is_floating_point):
                # τ_t = θ_ft - θ_pre
                task_vector = sd[key].float() - base_tensor.float()
                total_task_vector += task_vector

        # θ_merged = θ_pre + λ * Σ(τ_t)
        merged_tensor = base_tensor.float() + (scaling_factor * total_task_vector)
        merged_sd[key] = merged_tensor.to(base_tensor.dtype)

    return merged_sd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model",type=str,default=BASE_MODEL_PATH)
    parser.add_argument("--output_dir",type=str,default=OUTPUT_DIR)
    parser.add_argument("--scaling_factor",type=float)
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

    merged_sd = task_arithmetic_merge(base_sd=base_sd, finetuned_sds=finetuned_sds, scaling_factor=args.scaling_factor)
    out_path = output_dir / f"model.pt"
    torch.save(merged_sd, out_path)

if __name__ == "__main__":
    main()
