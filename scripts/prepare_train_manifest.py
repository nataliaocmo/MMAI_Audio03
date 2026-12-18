#!/usr/bin/env python
"""Create frozen train/dev manifests from WorldSpeech (no audio download).

Follows the class lab pattern (manifest-first, reproducible IDs) and the
project's existing filter/manifest contract:
- same filters as eval (non-empty transcript, dnsmos_ovr>=3, duration 3-15s)
- excludes ALL IDs used by frozen test manifests (1k and full 2894)
- deterministic selection (seeded shuffle for streaming, then take N)
- writes JSON manifests with the same schema as data/sample_ids.json

Usage (from repo root, in the GPU/course env with deps installed):
  python scripts/prepare_train_manifest.py --config configs/train_lora.yaml

This script scans metadata/rows via streaming and does NOT decode audio.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import yaml
from datasets import Audio, load_dataset
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]


def read_ids(path: Path) -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    ids = data if isinstance(data, list) else data.get("ids", [])
    return {str(x) for x in ids}


def passes_filters(row: dict, c: dict, f: dict) -> tuple[bool, str | None]:
    sid = row.get(c["id"])
    if sid is None or not str(sid).strip():
        return False, None
    sid = str(sid)
    text = (row.get(c["transcript"]) or "").strip()
    if not text:
        return False, sid
    q = row.get(c["quality"])
    min_q = f.get("min_quality")
    if min_q is not None:
        try:
            q = float(q)
        except (TypeError, ValueError):
            return False, sid
        if q != q or q < min_q:  # NaN or below threshold
            return False, sid
    dur = row.get(c["duration"])
    if dur is not None:
        try:
            dur = float(dur)
        except (TypeError, ValueError):
            return False, sid
        if not (f["min_duration_sec"] <= dur <= f["max_duration_sec"]):
            return False, sid
    return True, sid


def collect_ids(cfg: dict, exclude: set[str]) -> tuple[list[str], list[str]]:
    d = cfg["dataset"]
    f = cfg["filtering"]
    c = cfg["columns"]
    max_train = d.get("max_train_samples")
    max_dev = d.get("max_dev_samples")
    need_train = max_train if max_train is not None else 10**12
    need_dev = max_dev if max_dev is not None else 0
    need_total = need_train + need_dev

    ds = load_dataset(d["hf_repo"], d["subset"], split=d["train_split"], streaming=bool(d.get("streaming", True)))
    # Avoid decoding audio; we only need metadata + IDs.
    ds = ds.cast_column(c["audio"], Audio(decode=False))
    if d.get("streaming", True):
        ds = ds.shuffle(seed=d.get("seed", 42), buffer_size=d.get("shuffle_buffer", 10000))
    else:
        ds = ds.shuffle(seed=d.get("seed", 42))

    selected = []
    seen = set()
    counts = {"rows": 0, "excluded_test": 0, "filtered": 0, "duplicate": 0, "selected": 0}
    for row in tqdm(ds, desc="Scanning train split", unit="rows"):
        counts["rows"] += 1
        ok, sid = passes_filters(row, c, f)
        if not ok:
            counts["filtered"] += 1
            continue
        assert sid is not None
        if sid in exclude:
            counts["excluded_test"] += 1
            continue
        if sid in seen:
            counts["duplicate"] += 1
            continue
        seen.add(sid)
        selected.append(sid)
        counts["selected"] += 1
        if len(selected) >= need_total:
            break

    # Deterministic dev split from the selected pool.
    rng = random.Random(d.get("seed", 42))
    pool = list(selected)
    rng.shuffle(pool)
    dev_ids = pool[:need_dev] if need_dev else []
    dev_set = set(dev_ids)
    train_ids = [x for x in pool if x not in dev_set]
    if max_train is not None:
        train_ids = train_ids[:max_train]

    print("Counts:", counts)
    print(f"Selected total={len(selected)} -> train={len(train_ids)} dev={len(dev_ids)}")
    overlap = set(train_ids) & set(dev_ids)
    assert not overlap, f"train/dev overlap: {len(overlap)}"
    assert not (set(train_ids) | set(dev_ids)) & exclude, "leakage into test manifests"
    return train_ids, dev_ids


def write_manifest(path: Path, ids: list[str], cfg: dict, split: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "hf_repo": cfg["dataset"]["hf_repo"],
        "subset": cfg["dataset"]["subset"],
        "split": split,
        "seed": cfg["dataset"].get("seed", 42),
        "filtering": cfg["filtering"],
        "ids": ids,
    }
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(ids)} ids -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_lora.yaml")
    ap.add_argument("--dry-run", action="store_true", help="Scan/count only, do not write manifests")
    args = ap.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    d = cfg["dataset"]
    test_1k = read_ids(REPO_ROOT / d["test_manifest_1k"])
    test_full = read_ids(REPO_ROOT / d["test_manifest_full"])
    exclude = test_1k | test_full
    print(f"Excluded test IDs: {len(exclude)} (1k={len(test_1k)}, full={len(test_full)})")

    train_ids, dev_ids = collect_ids(cfg, exclude)
    if args.dry_run:
        print("Dry run: manifests not written.")
        return

    write_manifest(REPO_ROOT / d["train_manifest"], train_ids, cfg, d["train_split"])
    write_manifest(REPO_ROOT / d["dev_manifest"], dev_ids, cfg, d["train_split"])


if __name__ == "__main__":
    main()
