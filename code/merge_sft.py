"""Merge an SFT LoRA adapter into the base model (bf16) and save the result.

Used for the SFT-init DPO experiment: training DPO on top of the merged
checkpoint makes the frozen (adapter-disabled) copy act as the reference
policy = the SFT model, which is the standard pipeline (SFT -> DPO, ref=SFT).
"""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if (args.out / "config.json").exists():
        print(f"skip merge, {args.out} exists")
        return

    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="cpu"
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.save_pretrained(args.out)
    print(f"merged {args.adapter} -> {args.out}")


if __name__ == "__main__":
    main()
