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

def linear_merge(finetuned_sds,weights):

    n = len(finetuned_sds)
    # Uniform weights if none provided
    if weights is None:
        weights = [1.0 / n] * n
    else:
        total = sum(weights)
        weights = [w / total for w in weights]  # normalise to sum to 1
    ref_sd = finetuned_sds[0]
    merged_sd = {}
    for key in ref_sd.keys():
        ref_tensor = ref_sd[key]

        if not ref_tensor.dtype.is_floating_point:
            merged_sd[key] = ref_tensor.clone()
            continue

        compatible = []
        compatible_weights = []
        for sd, w in zip(finetuned_sds, weights):
            if (key in sd and sd[key].shape == ref_tensor.shape and sd[key].dtype.is_floating_point):
                compatible.append(sd[key].float())
                compatible_weights.append(w)

        if len(compatible) < n:
            total = sum(compatible_weights)
            compatible_weights = [w / total for w in compatible_weights]

        stacked = torch.stack(compatible, dim=0)              
        w_tensor = torch.tensor(compatible_weights, dtype=torch.float32).view(-1, *([1] * ref_tensor.dim()))           
        merged_sd[key] = (stacked * w_tensor).sum(dim=0).to(ref_tensor.dtype)
    
    return merged_sd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir",type=str,default=OUTPUT_DIR)
    parser.add_argument("--weights",type=float,nargs="+")
    return parser.parse_args()

def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_paths = [Path(p) for p in CHECKPOINT_PATHS]

    finetuned_sds = []
    for ckpt in checkpoint_paths:
        finetuned_sds.append(load_state_dict(ckpt))

    keys_0 = set(finetuned_sds[0].keys())
    for i, sd in enumerate(finetuned_sds[1:], 1):
        diff = keys_0.symmetric_difference(sd.keys())
    merged_sd = linear_merge(finetuned_sds, weights=args.weights)
    out_path = output_dir / "model.pt"
    torch.save(merged_sd, out_path)


if __name__ == "__main__":
    main()
