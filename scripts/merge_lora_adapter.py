#!/usr/bin/env python
"""Merge a LoRA adapter into the base Qwen3-ASR model for evaluation.

The training script saves a PEFT adapter in output_dir/final. This script merges
it into the base model and saves a standalone HF model directory that can be
used by src/evaluate.py (model.name -> merged_dir).

Usage:
  python scripts/merge_lora_adapter.py \
    --base_model Qwen/Qwen3-ASR-1.7B \
    --adapter_dir results/finetune/qwen3_asr_lora/final \
    --out_dir results/finetune/qwen3_asr_lora/merged
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from qwen_asr import Qwen3ASRModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen3-ASR-1.7B")
    ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="float16")
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    wrapper = Qwen3ASRModel.from_pretrained(args.base_model, dtype=dtype, device_map="cpu")
    model = wrapper.model
    model = PeftModel.from_pretrained(model, args.adapter_dir)
    model = model.merge_and_unload()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    wrapper.processor.save_pretrained(out)
    print(f"Saved merged model to {out}")


if __name__ == "__main__":
    main()
