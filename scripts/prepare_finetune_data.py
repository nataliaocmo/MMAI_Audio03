#!/usr/bin/env python
"""Prepare fine-tuning JSONL (and optional WAVs) from a frozen manifest.

This follows the class Lab 7 flow (data prep -> JSONL manifest) and the
official Qwen3-ASR finetuning format:
  {"audio": "/path.wav", "text": "language English<asr_text>...", "prompt": "..."}

For this project:
- prompt = entity context string (oracle entities from reference) OR "" for no-context
- text   = language-tagged target transcript (raw reference transcript, not normalized)
- audio  = 16 kHz mono WAV written to disk (Qwen finetune script loads by path)

Mixed mode (recommended): for samples that have entities, randomly emit either
context or no-context based on context_prob (seeded/deterministic).

Usage (GPU/course env, from repo root):
  python scripts/prepare_finetune_data.py --config configs/train_lora.yaml --split train
  python scripts/prepare_finetune_data.py --config configs/train_lora.yaml --split dev
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from tqdm.auto import tqdm

# Allow running as python scripts/prepare_finetune_data.py from repo root.
import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import load_samples  # noqa: E402
from src.model import extract_entities, load_spacy_model  # noqa: E402


def load_cfg(path: str) -> dict:
    return yaml.safe_load((REPO_ROOT / path).read_text(encoding="utf-8"))


def manifest_for_split(cfg: dict, split: str) -> Path:
    d = cfg["dataset"]
    key = "train_manifest" if split == "train" else "dev_manifest"
    return REPO_ROOT / d[key]


def out_paths(cfg: dict, split: str) -> tuple[Path, Path]:
    base = REPO_ROOT / "data" / "finetune" / cfg["dataset"]["subset"] / split
    return base, base / f"{split}.jsonl"


def make_target_text(reference: str, language_name: str) -> str:
    # Official Qwen3-ASR finetuning target format.
    return f"language {language_name}<asr_text>{reference.strip()}"


def choose_prompt(entities: str | None, mode: str, context_prob: float, rng: random.Random) -> str:
    if not entities:
        return ""
    if mode == "none":
        return ""
    if mode == "oracle":
        return entities
    if mode == "mixed":
        return entities if rng.random() < context_prob else ""
    raise ValueError(f"Unknown prompt mode: {mode}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_lora.yaml")
    ap.add_argument("--split", choices=["train", "dev"], required=True)
    ap.add_argument("--limit", type=int, default=None, help="Optional cap for smoke tests")
    ap.add_argument("--overwrite-audio", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    split = args.split
    manifest_path = manifest_for_split(cfg, split)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run scripts/prepare_train_manifest.py first."
        )

    # Build a dataset-loading config that points at the selected manifest.
    run_cfg = {
        "dataset": {
            "hf_repo": cfg["dataset"]["hf_repo"],
            "subset": cfg["dataset"]["subset"],
            "split": cfg["dataset"]["train_split"],
            "streaming": cfg["dataset"].get("streaming", True),
            "max_samples": args.limit,
            "seed": cfg["dataset"].get("seed", 42),
            "shuffle_buffer": cfg["dataset"].get("shuffle_buffer", 10000),
            "sample_ids_file": str(manifest_path),
        },
        "filtering": cfg["filtering"],
        "columns": cfg["columns"],
    }

    samples = load_samples(run_cfg)
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        raise ValueError("No samples loaded. Check manifest/filters.")

    nlp = load_spacy_model()
    prompt_cfg = cfg.get("prompt", {})
    mode = prompt_cfg.get("mode", "mixed")
    context_prob = float(prompt_cfg.get("context_prob", 0.5))
    rng = random.Random(cfg["dataset"].get("seed", 42) + (0 if split == "train" else 1))
    language_name = cfg["model"].get("language", "English")

    audio_dir, jsonl_path = out_paths(cfg, split)
    audio_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    n_ctx = n_noctx = 0
    with jsonl_path.open("w", encoding="utf-8") as out:
        for sample in tqdm(samples, desc=f"Preparing {split}", unit="samples"):
            audio_path = audio_dir / f"{sample['id']}.wav"
            if args.overwrite_audio or not audio_path.exists():
                audio = np.asarray(sample["audio"], dtype=np.float32)
                sf.write(audio_path, audio, 16000, subtype="PCM_16")

            entities = extract_entities(sample["reference"], nlp)
            prompt = choose_prompt(entities, mode=mode, context_prob=context_prob, rng=rng)
            if prompt:
                n_ctx += 1
            else:
                n_noctx += 1

            row = {
                "audio": str(audio_path.resolve()),
                "text": make_target_text(sample["reference"], language_name),
                "prompt": prompt,  # system/context message; "" means no entity context
                "id": sample["id"],
                "reference": sample["reference"],
                "entities": entities or "",
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "split": split,
        "manifest": str(manifest_path),
        "num_samples": len(samples),
        "num_with_context": n_ctx,
        "num_without_context": n_noctx,
        "prompt_mode": mode,
        "context_prob": context_prob,
        "jsonl": str(jsonl_path),
        "audio_dir": str(audio_dir),
    }
    meta_path = jsonl_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
