"""Quantitative error analysis of the paired entity-context ASR evaluation.

Analysis patterns are adapted from the course labs:
- normalization: mmai_06/03_evaluation_granite.ipynb (cell 9)
- entity recognition on labels: mmai_08/01_extract_problem_words.ipynb (cells 6, 8)
- grouped stats / context-effect diagnostics: lab_06/lab06_asr_ner_eval.ipynb (cells 18-20)

Run from the repository root: python3 scripts/analyze_errors.py
Writes results/step2_baseline/error_analysis.json.

Pass --input/--output to analyze a different run, e.g. the full filtered pool:
python3 scripts/analyze_errors.py \
  --input results/step2_baseline/baseline_en_qwen3_asr_full/predictions.csv \
  --output results/step2_baseline/baseline_en_qwen3_asr_full/error_analysis.json
"""

import argparse
import csv
import json
import math
import re
import string
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = "results/step2_baseline/baseline_en_qwen3_asr/predictions.csv"
DEFAULT_OUTPUT = "results/step2_baseline/error_analysis.json"


def _resolve(path: str) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else REPO_ROOT / resolved


def normalize(text):
    """Lab 6 normalization: lowercase, strip punctuation, collapse spaces."""
    text = str(text).translate(str.maketrans("", "", string.punctuation)).lower().strip()
    return re.sub(r" +", " ", text).strip()


def entities_of(row):
    """Entity strings from the CSV; the run stored them comma-delimited."""
    return [normalize(part) for part in row["entities"].split(",") if part.strip()]


def missed_entities(row, prediction_key, known_entities):
    """Lab 8 containment rule: an entity is recognized only if all its words occur."""
    hyp_words = set(normalize(row[prediction_key]).split())
    return [
        entity
        for entity in known_entities
        if not all(word in hyp_words for word in entity.split())
    ]


def stats(rows):
    """Lab 6 stats() with paired WER/CER deltas and improvement counts."""
    n = len(rows)
    if not n:
        return {"n": 0}
    w0 = [float(r["wer_without_context"]) for r in rows]
    w1 = [float(r["wer_with_context"]) for r in rows]
    c0 = [float(r["cer_without_context"]) for r in rows]
    c1 = [float(r["cer_with_context"]) for r in rows]
    delta = [b - a for a, b in zip(w0, w1)]
    mean_delta = sum(delta) / n
    sd = math.sqrt(sum((d - mean_delta) ** 2 for d in delta) / (n - 1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean_wer": [sum(w0) / n, sum(w1) / n],
        "delta_mean_wer": mean_delta,
        "delta_wer_95ci_normal_approx": [
            mean_delta - 1.96 * sd / math.sqrt(n),
            mean_delta + 1.96 * sd / math.sqrt(n),
        ],
        "median_wer": [sorted(w0)[n // 2], sorted(w1)[n // 2]],
        "mean_cer": [sum(c0) / n, sum(c1) / n],
        "delta_mean_cer": sum(c1) / n - sum(c0) / n,
        "perfect_wer_count": [sum(w == 0 for w in w0), sum(w == 0 for w in w1)],
        "improved": sum(d < 0 for d in delta),
        "degraded": sum(d > 0 for d in delta),
        "unchanged": sum(d == 0 for d in delta),
    }


def classify(row, missed_without, missed_with):
    """Heuristic taxonomy for rows whose WER changed; priority order is documented."""
    ref_words = normalize(row["label"]).split()
    hyp_words = normalize(row["pred_with_context"]).split()
    if len(ref_words) <= 5:
        return "short_reference_mismatch"
    if len(hyp_words) > 2 * len(ref_words):
        return "hallucination_or_overgeneration"
    if missed_without or missed_with:
        return "entity_substitution"
    if bool(re.search(r"\d", row["label"])) != bool(re.search(r"\d", row["pred_with_context"])):
        return "number_format"
    return "other"


def main():
    parser = argparse.ArgumentParser(
        description="Quantitative error analysis of a paired entity-context ASR run."
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="predictions.csv to analyze (default: 1,000-sample subset run)",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="path of the error_analysis.json to write",
    )
    args = parser.parse_args()
    input_path = _resolve(args.input)
    output_path = _resolve(args.output)

    with input_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    with_entity = [r for r in rows if r["entities"].strip()]
    without_entity = [r for r in rows if not r["entities"].strip()]

    buckets = {"1": [], "2": [], "3": [], "4+": []}
    counter_without = Counter()
    counter_with = Counter()
    examples = {}
    categories = Counter()
    category_examples = {}
    for row in rows:
        known = entities_of(row)
        missed_without = missed_entities(row, "pred_without_context", known)
        missed_with = missed_entities(row, "pred_with_context", known)
        for entity in missed_without:
            counter_without[entity] += 1
            examples.setdefault(
                entity,
                {
                    "wav_path": row["wav_path"],
                    "label": row["label"],
                    "pred_without_context": row["pred_without_context"],
                    "pred_with_context": row["pred_with_context"],
                },
            )
        for entity in missed_with:
            counter_with[entity] += 1

        delta = float(row["wer_with_context"]) - float(row["wer_without_context"])
        if delta != 0:
            category = classify(row, missed_without, missed_with)
            categories[category] += 1
            category_examples.setdefault(
                category,
                {
                    "wav_path": row["wav_path"],
                    "delta_wer": delta,
                    "label": row["label"],
                    "pred_without_context": row["pred_without_context"],
                    "pred_with_context": row["pred_with_context"],
                },
            )

        if known:
            key = "1" if len(known) == 1 else "2" if len(known) == 2 else "3" if len(known) == 3 else "4+"
            buckets[key].append(delta)

    paired = [
        {
            "wav_path": r["wav_path"],
            "label": r["label"],
            "entities": r["entities"],
            "pred_without_context": r["pred_without_context"],
            "pred_with_context": r["pred_with_context"],
            "wer_without_context": float(r["wer_without_context"]),
            "wer_with_context": float(r["wer_with_context"]),
            "delta_wer": float(r["wer_with_context"]) - float(r["wer_without_context"]),
        }
        for r in rows
    ]

    result = {
        "source": str(input_path.relative_to(REPO_ROOT)),
        "subsets": {
            "all": stats(rows),
            "with_entities": stats(with_entity),
            "without_entities": stats(without_entity),
        },
        "without_entity_identical_predictions": sum(
            r["pred_without_context"] == r["pred_with_context"] for r in without_entity
        ),
        "ner_yield": {
            "items_with_entity": len(with_entity),
            "ratio": len(with_entity) / len(rows),
            "entities_per_item_mean_all": sum(len(entities_of(r)) for r in rows) / len(rows),
            "entities_per_item_mean_with_entity": sum(len(entities_of(r)) for r in with_entity) / len(with_entity),
        },
        "entity_count_buckets": {
            key: {
                "n": len(values),
                "mean_delta_wer": sum(values) / len(values) if values else 0.0,
                "changed": sum(d != 0 for d in values),
            }
            for key, values in buckets.items()
        },
        "error_kinds_changed_rows": {
            "counts": dict(categories),
            "examples": category_examples,
            "note": "Heuristic priority: short reference <=5 words, overgeneration >2x reference length, missed entity, digit mismatch, other.",
        },
        "problem_entities": [
            {
                "entity": entity,
                "errors_without_context": count,
                "errors_with_context": counter_with[entity],
                **examples[entity],
            }
            for entity, count in counter_without.most_common(20)
        ],
        "top_improved": sorted(paired, key=lambda x: x["delta_wer"])[:5],
        "top_degraded": sorted(paired, key=lambda x: x["delta_wer"], reverse=True)[:5],
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    print(json.dumps(result["subsets"], indent=2))
    print("problem entities:", len(result["problem_entities"]))
    print("changed rows by kind:", dict(categories))
    print("saved", output_path)


if __name__ == "__main__":
    main()
