import argparse
import logging
from pathlib import Path
from typing import Dict, List
import torch
from fractions import Fraction

def parse_coef(value):
    try:
        return float(Fraction(value))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid coefficient: {value}"
        )

def load_state_dict(path):
    logger.info(f"Loading checkpoint: {path}")
    raw = torch.load(path, map_location="cpu")
    if isinstance(raw, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            if key in raw and isinstance(raw[key], dict):
                return raw[key]
        if all(isinstance(v, torch.Tensor) for v in raw.values()):
            return raw
    raise ValueError(f"Could not extract state dict from {path}")
    
def apply_intersection_corrections(initial_sd,correction_sds,corr_coefs):
    corrected_sd = {}

    for key, initial_tensor in initial_sd.items():

        if not initial_tensor.dtype.is_floating_point:
            corrected_sd[key] = initial_tensor.clone()
            continue
        result = initial_tensor.to(torch.float64)
        for i, (correction_sd, coef) in enumerate(zip(correction_sds, corr_coefs), start=1):

            correction_tensor = correction_sd[key]
            correction_float = correction_tensor.to(torch.float64)
            result = result + coef * correction_float
        corrected_sd[key] = result.to(initial_tensor.dtype)
    return corrected_sd

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial_model",type=str,required=True)
    parser.add_argument("--correction_models",type=str,nargs='+',required=True)
    parser.add_argument("--corr_coefs",type=parse_coef,nargs='+',required=True)
    parser.add_argument("--output_dir",type=str,required=True)

    return parser.parse_args()
def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    initial_path = Path(args.initial_model)
    correction_paths = [Path(path) for path in args.correction_models]

    for i, (path, coef) in enumerate(zip(correction_paths, args.corr_coefs),start=1,):
    initial_sd = load_state_dict(initial_path)
    correction_sds = []
    for i, correction_path in enumerate(correction_paths, start=1):
        if not correction_path.exists():
            raise FileNotFoundError(f"Correction {i} not found:\n{correction_path}")
        correction_sd = load_state_dict(correction_path)
        correction_sds.append(correction_sd)

    corrected_sd = apply_intersection_corrections(initial_sd=initial_sd,correction_sds=correction_sds,corr_coefs=args.corr_coefs,)
    output_path = output_dir / "model.pt"
    torch.save(corrected_sd, output_path)

if __name__ == "__main__":
    main()
