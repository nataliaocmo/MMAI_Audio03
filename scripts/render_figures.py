"""Render comparison figures for the evaluation reports.

Usage (from the repository root):
    .venv/bin/python scripts/render_figures.py

Reads only existing artifacts; performs no model inference.
Outputs (results/figures/):
    dose_response.png        - mean paired delta WER by entity count, both runs
    delta_wer_histogram.png  - paired delta WER distribution, both runs
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results/figures"

RUNS = {
    "Subset (N = 1,000)": {
        "predictions": "results/step2_baseline/baseline_en_qwen3_asr/predictions.csv",
        "error_analysis": "results/step2_baseline/error_analysis.json",
        "color": "#1f77b4",
    },
    "Full pool (N = 2,894)": {
        "predictions": "results/step2_baseline/baseline_en_qwen3_asr_full/predictions.csv",
        "error_analysis": "results/step2_baseline/baseline_en_qwen3_asr_full/error_analysis.json",
        "color": "#d62728",
    },
}


def render_dose_response(ax):
    for label, run in RUNS.items():
        buckets = json.loads((REPO_ROOT / run["error_analysis"]).read_text())[
            "entity_count_buckets"
        ]
        keys = ["1", "2", "3", "4+"]
        x = range(len(keys))
        y = [buckets[k]["mean_delta_wer"] * 100 for k in keys]
        n = [buckets[k]["n"] for k in keys]
        ax.plot(
            x, y, marker="o", color=run["color"], label=label,
        )
        for xi, yi, ni in zip(x, y, n):
            ax.annotate(
                f"n={ni}", (xi, yi), textcoords="offset points",
                xytext=(0, 7), ha="center", fontsize=7, color=run["color"],
            )
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(["1", "2", "3", "4 or more"])
    ax.set_xlabel("Entities in prompt")
    ax.set_ylabel("Mean paired delta WER (pp)")
    ax.set_title("Mean paired delta WER by number of entities in the prompt")
    ax.legend(frameon=False, fontsize=8)


def render_histogram(ax):
    for label, run in RUNS.items():
        rows = list(
            csv.DictReader((REPO_ROOT / run["predictions"]).open(encoding="utf-8"))
        )
        deltas = [
            (float(r["wer_with_context"]) - float(r["wer_without_context"])) * 100
            for r in rows
        ]
        ax.hist(
            deltas,
            bins=41,
            range=(-20, 21),
            alpha=0.55,
            color=run["color"],
            label=f"{label}, unchanged {sum(d == 0 for d in deltas)}",
        )
    ax.axvline(0, color="#888888", linewidth=0.8)
    ax.set_xlabel("Paired delta WER (pp, context - no context)")
    ax.set_ylabel("Samples")
    ax.set_title("Distribution of paired delta WER")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    render_dose_response(ax)
    fig.tight_layout()
    dose_path = OUT_DIR / "dose_response.png"
    fig.savefig(dose_path)

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    render_histogram(ax)
    fig.tight_layout()
    hist_path = OUT_DIR / "delta_wer_histogram.png"
    fig.savefig(hist_path)

    print(f"saved {dose_path.relative_to(REPO_ROOT)} ({dose_path.stat().st_size} bytes)")
    print(f"saved {hist_path.relative_to(REPO_ROOT)} ({hist_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
