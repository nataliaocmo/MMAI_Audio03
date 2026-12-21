"""Render the evidence appendices for an evaluation submission.

Usage (from the repository root):
    .venv/bin/python scripts/render_appendices.py [--run full]

Reads only existing artifacts; performs no model inference.
Outputs (results/submission/ by default, or --output-dir):
    appendix_a_changed_samples.pdf
    appendix_b_error_diagnostics.pdf
"""

import argparse
import csv
import html
import json
from pathlib import Path

from xhtml2pdf import pisa

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "subset": {
        "predictions": "results/step2_baseline/baseline_en_qwen3_asr/predictions.csv",
        "error_analysis": "results/step2_baseline/error_analysis.json",
        "output_dir": "results/submission",
        "label": "1,000-sample",
    },
    "full": {
        "predictions": "results/step2_baseline/baseline_en_qwen3_asr_full/predictions.csv",
        "error_analysis": "results/step2_baseline/baseline_en_qwen3_asr_full/error_analysis.json",
        "output_dir": "results/submission_full",
        "label": "full filtered pool (N = 2,894)",
    },
}

BASE_CSS = """
body { font-family: Helvetica, Arial, sans-serif; font-size: 8.5pt; line-height: 1.35; }
h1 { font-size: 15pt; margin-bottom: 6pt; }
h2 { font-size: 11pt; margin-top: 12pt; margin-bottom: 4pt; page-break-after: avoid; }
p, ul { margin-top: 3pt; margin-bottom: 5pt; }
table { width: 100%; border-collapse: collapse; font-size: 7pt; margin: 5pt 0 9pt 0; }
th, td { border: 0.5pt solid #888888; padding: 2pt 3pt; vertical-align: top; }
th { background-color: #eeeeee; text-align: left; }
tr { page-break-inside: avoid; }
pre { font-family: Courier, monospace; font-size: 6.5pt; line-height: 1.25; }
.small { font-size: 7pt; color: #444444; }
"""


def render(out_dir, name, title, body, landscape=False, font_size=None):
    size = "A4 landscape" if landscape else "A4"
    extra = f"@page {{ size: {size}; margin: 10mm; }}" if landscape else "@page { size: A4; margin: 15mm; }"
    css = BASE_CSS + extra
    if font_size:
        css += f" body {{ font-size: {font_size}pt; }}"
    doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<style>{css}</style></head><body>{body}</body></html>"
    )
    path = out_dir / name
    with path.open("wb") as file:
        result = pisa.CreatePDF(doc, dest=file, encoding="utf-8")
    if result.err:
        raise RuntimeError(f"{name}: {result.err} rendering errors")
    print(f"saved {path.relative_to(REPO_ROOT)} ({path.stat().st_size} bytes)")


def esc(value):
    return html.escape(str(value))


def appendix_a(run, out_dir):
    rows = list(csv.DictReader((REPO_ROOT / run["predictions"]).open()))
    changed = [
        row
        for row in rows
        if float(row["wer_with_context"]) != float(row["wer_without_context"])
    ]
    changed.sort(key=lambda r: float(r["wer_with_context"]) - float(r["wer_without_context"]))

    head = (
        "<tr><th>#</th><th>ID</th><th>delta WER</th><th>WER no -&gt; with</th>"
        "<th>Entities</th><th>Reference (normalized)</th>"
        "<th>Prediction without context</th><th>Prediction with context</th></tr>"
    )
    body_rows = []
    for index, row in enumerate(changed, 1):
        w0 = float(row["wer_without_context"])
        w1 = float(row["wer_with_context"])
        body_rows.append(
            "<tr>"
            f"<td>{index}</td>"
            f"<td>{esc(row['wav_path'])}</td>"
            f"<td>{w1 - w0:+.4f}</td>"
            f"<td>{w0:.4f} -&gt; {w1:.4f}</td>"
            f"<td>{esc(row['entities'])}</td>"
            f"<td>{esc(row['label'])}</td>"
            f"<td>{esc(row['pred_without_context'])}</td>"
            f"<td>{esc(row['pred_with_context'])}</td>"
            "</tr>"
        )

    body = (
        "<h1>Appendix A - Changed samples</h1>"
        f"<p>All {len(changed)} items from the {esc(run['label'])} evaluation whose WER changed when "
        "named-entity context was added. Sorted by delta WER (improvements first). "
        "Predictions and references are the normalized scoring texts.</p>"
        f"<table>{head}{''.join(body_rows)}</table>"
    )
    render(out_dir, "appendix_a_changed_samples.pdf", "Appendix A", body, landscape=True, font_size=6.5)
    return len(changed)


def appendix_b(run, out_dir):
    data = json.loads((REPO_ROOT / run["error_analysis"]).read_text(encoding="utf-8"))
    total = data["subsets"]["all"]["n"]

    def stats_table(label):
        s = data["subsets"][label]
        if not s.get("n"):
            return ""
        return (
            "<tr>"
            f"<td>{esc(label)}</td><td>{s['n']}</td>"
            f"<td>{s['mean_wer'][0]:.4f} -&gt; {s['mean_wer'][1]:.4f}</td>"
            f"<td>{s['delta_mean_wer']:+.4f}</td>"
            f"<td>{s['mean_cer'][0]:.4f} -&gt; {s['mean_cer'][1]:.4f}</td>"
            f"<td>{s['perfect_wer_count'][0]} -&gt; {s['perfect_wer_count'][1]}</td>"
            f"<td>{s['improved']} / {s['degraded']} / {s['unchanged']}</td>"
            "</tr>"
        )

    subsets = (
        "<table><tr><th>Group</th><th>n</th><th>Mean WER no -&gt; with</th>"
        "<th>delta WER</th><th>Mean CER no -&gt; with</th><th>Perfect</th>"
        "<th>Improved / degraded / unchanged</th></tr>"
        + stats_table("all")
        + stats_table("with_entities")
        + stats_table("without_entities")
        + "</table>"
    )

    buckets = "".join(
        f"<tr><td>{esc(key)}</td><td>{value['n']}</td>"
        f"<td>{value['mean_delta_wer']:+.4f}</td><td>{value['changed']}</td></tr>"
        for key, value in data["entity_count_buckets"].items()
    )
    bucket_table = (
        "<table><tr><th>Entities in prompt</th><th>n</th><th>Mean delta WER</th>"
        f"<th>Changed items</th></tr>{buckets}</table>"
    )

    counts = data["error_kinds_changed_rows"]["counts"]
    kind_table = "".join(
        f"<tr><td>{esc(kind)}</td><td>{count}</td></tr>" for kind, count in counts.items()
    )
    kind_table = (
        "<table><tr><th>Error kind (heuristic)</th><th>Rows</th></tr>"
        f"{kind_table}</table>"
    )

    entities = "".join(
        f"<tr><td>{esc(item['entity'])}</td><td>{item['errors_without_context']}</td>"
        f"<td>{item['errors_with_context']}</td><td>{esc(item['wav_path'])}</td></tr>"
        for item in data["problem_entities"]
    )
    entity_table = (
        "<table><tr><th>Entity</th><th>Missed without context</th>"
        f"<th>Missed with context</th><th>Example ID</th></tr>{entities}</table>"
    )

    yield_info = data["ner_yield"]
    body = (
        "<h1>Appendix B - Error and NER diagnostics</h1>"
        "<h2>Subgroup statistics</h2>"
        f"{subsets}"
        "<h2>NER yield</h2>"
        f"<p>{yield_info['items_with_entity']} of {total:,} items "
        f"({yield_info['ratio']:.1%}) contain at least one entity; "
        f"{yield_info['entities_per_item_mean_all']:.2f} entities per item overall and "
        f"{yield_info['entities_per_item_mean_with_entity']:.2f} on entity-bearing items.</p>"
        "<h2>Entity-count buckets</h2>"
        f"{bucket_table}"
        "<h2>Error kinds among changed rows</h2>"
        f"{kind_table}"
        f"<p class='small'>{esc(data['error_kinds_changed_rows']['note'])}</p>"
        "<h2>Most frequently missed entities</h2>"
        f"{entity_table}"
    )
    render(out_dir, "appendix_b_error_diagnostics.pdf", "Appendix B", body)


def main():
    parser = argparse.ArgumentParser(
        description="Render appendix PDFs for an evaluation run."
    )
    parser.add_argument(
        "--run",
        choices=sorted(RUNS),
        default="subset",
        help="which run's artifacts to render (default: subset)",
    )
    args = parser.parse_args()
    run = RUNS[args.run]
    out_dir = REPO_ROOT / run["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    changed = appendix_a(run, out_dir)
    appendix_b(run, out_dir)
    print(f"appendix A rows: {changed}")


if __name__ == "__main__":
    main()
