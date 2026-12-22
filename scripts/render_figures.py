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


def render_ci_forest(ax):
    groups = ["All items", "Entity-bearing items"]
    keys = ["all", "with_entities"]
    y_positions = []
    y = 0
    yticks = []
    ylabels = []
    for label, run in RUNS.items():
        data = json.loads((REPO_ROOT / run["error_analysis"]).read_text())["subsets"]
        for group, key in zip(groups, keys):
            s = data[key]
            mean = s["delta_mean_wer"] * 100
            lo, hi = [v * 100 for v in s["delta_wer_95ci_normal_approx"]]
            ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="o",
                        color=run["color"], capsize=3, markersize=5)
            yticks.append(y)
            ylabels.append(f"{label}\n{group} (n={s['n']})")
            y += 1
        y += 0.6
    ax.axvline(0, color="#888888", linewidth=0.8)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Mean paired delta WER (pp, context - no context)")
    ax.set_title("Paired delta WER with 95% normal-approximation CI")


def render_outcome_breakdown(ax):
    labels = []
    improved = []
    degraded = []
    unchanged = []
    for label, run in RUNS.items():
        s = json.loads((REPO_ROOT / run["error_analysis"]).read_text())["subsets"]["all"]
        n = s["n"]
        labels.append(label)
        improved.append(s["improved"] / n * 100)
        degraded.append(s["degraded"] / n * 100)
        unchanged.append(s["unchanged"] / n * 100)
    x = range(len(labels))
    width = 0.55
    ax.bar(x, unchanged, width, label="Unchanged", color="#bbbbbb")
    ax.bar(x, improved, width, bottom=unchanged, label="Improved (delta WER < 0)", color="#2ca02c")
    bottom = [u + i for u, i in zip(unchanged, improved)]
    ax.bar(x, degraded, width, bottom=bottom, label="Degraded (delta WER > 0)", color="#d62728")
    for xi, u, i, d, label in zip(x, unchanged, improved, degraded, labels):
        ax.text(xi, u/2, f"{u:.1f}%\nunchanged", ha="center", va="center", fontsize=7)
        ax.text(xi, u + i/2, f"{i:.1f}%\nimproved", ha="center", va="center", fontsize=7, color="white")
        ax.annotate(
            f"{d:.1f}% degraded",
            xy=(xi, u + i + d / 2),
            xytext=(xi + 0.42, 97),
            ha="left", va="center", fontsize=7, color="#d62728",
            arrowprops=dict(arrowstyle="-", color="#d62728", lw=0.7),
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Share of samples (%)")
    ax.set_title("Per-sample outcome of entity context")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7, loc="lower right")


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

    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=150)
    render_ci_forest(ax)
    fig.tight_layout()
    ci_path = OUT_DIR / "delta_wer_ci.png"
    fig.savefig(ci_path)

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=150)
    render_outcome_breakdown(ax)
    fig.tight_layout()
    out_path = OUT_DIR / "outcome_breakdown.png"
    fig.savefig(out_path)

    for path in [dose_path, hist_path, ci_path, out_path]:
        print(f"saved {path.relative_to(REPO_ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
