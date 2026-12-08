import argparse
import logging
from pathlib import Path
from typing import Dict
import torch

STEP_4_MODEL = "" # FT MODEL ON BOTH DATA ON MERGED MODEL
STEP_3_MODEL = "" # MERGED MODEL
OUTPUT_DIR = ""

def load_state_dict(path):

    raw = torch.load(path, map_location="cpu")
    if isinstance(raw, dict):

        for key in ("model", "model_state_dict", "state_dict"):
            if key in raw and isinstance(raw[key], dict):
                return raw[key]

        if all(isinstance(v, torch.Tensor) for v in raw.values()):
            return raw

    raise ValueError(f"Could not extract state_dict from checkpoint: {path}")


def compute_difference(step4_sd,step3_sd):
    if set(step4_sd.keys()) != set(step3_sd.keys()):
        only_step4 = set(step4_sd.keys()) - set(step3_sd.keys())
        only_step3 = set(step3_sd.keys()) - set(step4_sd.keys())
    difference_sd = {}
    num_subtracted = 0
    num_copied = 0
    
    for key, step4_tensor in step4_sd.items():
        
        step3_tensor = step3_sd[key]
        difference_sd[key] = (step4_tensor.to(torch.float64) - step3_tensor.to(torch.float64))
        num_subtracted += 1

    return difference_sd
    
def compute_statistics(difference_sd):
    total_elements = 0
    total_abs = 0.0
    max_abs = 0.0
    nonzero_elements = 0

    for tensor in difference_sd.values():
        t = tensor.to(torch.float64)
        total_elements += t.numel()
        total_abs += t.abs().sum().item()
        max_abs = max(max_abs, t.abs().max().item())
        nonzero_elements += torch.count_nonzero(t).item()

    if total_elements > 0:
        mean_abs = total_abs / total_elements
        sparsity = 1.0 - ( nonzero_elements / total_elements)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step4",type=str,default=STEP_4_MODEL)
    parser.add_argument("--step3",type=str,default=STEP_3_MODEL)
    parser.add_argument("--output_dir",type=str,OUTPUT_DIR)
    return parser.parse_args()

def main():

    args = parse_args()
    step4_path = Path(args.step4)
    step3_path = Path(args.step3)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True,exist_ok=True,)

    step4_sd = load_state_dict(step4_path)
    step3_sd = load_state_dict(step3_path)
    correction_sd = compute_difference(step4_sd=step4_sd,step3_sd=step3_sd,)
    compute_statistics(correction_sd)
    output_path = output_dir / "model.pt"
    torch.save(correction_sd,output_path,)

if __name__ == "__main__":
    main()
