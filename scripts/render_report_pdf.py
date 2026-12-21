"""Render the final evaluation report to the submission PDF.

Usage (from the repository root):
    python3 -m venv .venv
    .venv/bin/pip install markdown xhtml2pdf
    .venv/bin/python scripts/render_report_pdf.py [--report docs/....md]

Output: results/submission/evaluation_results.pdf (or --output)
"""

import argparse
import re
from pathlib import Path

import markdown
from xhtml2pdf import pisa

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = "docs/evaluation_reports.md"
DEFAULT_OUTPUT = "results/submission/evaluation_results.pdf"

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 9.5pt; line-height: 1.35; }
h1 { font-size: 18pt; margin-bottom: 8pt; }
h2 { font-size: 13pt; margin-top: 14pt; margin-bottom: 6pt; page-break-after: avoid; }
h3 { font-size: 11pt; margin-top: 10pt; page-break-after: avoid; }
p, ul, ol { margin-top: 4pt; margin-bottom: 6pt; }
li { margin-bottom: 3pt; }
table { width: 100%; border-collapse: collapse; margin: 6pt 0 10pt 0; font-size: 8.5pt; }
th, td { border: 0.5pt solid #888888; padding: 3pt 4pt; vertical-align: top; }
th { background-color: #eeeeee; text-align: left; }
tr { page-break-inside: avoid; }
code { font-family: Courier, monospace; font-size: 9pt; }
table.hashes td code { font-size: 7.5pt; }
table.hashes th:last-child, table.hashes td:last-child { width: 62%; }
pre { background-color: #f5f5f5; padding: 5pt; page-break-inside: avoid; }
"""


# Helvetica (the built-in PDF font) lacks these glyphs; keep the Markdown
# readable but emit ASCII equivalents in the PDF.
ASCII_FALLBACKS = {
    "→": "->",
    "−": "-",
    "Δ": "delta",
    "≥": ">=",
    "≤": "<=",
    "±": "+/-",
    "×": "x",
}


def mark_hash_table(body):
    """Add a class only to the SHA-256 table, so global table styles stay intact."""

    def replace(match):
        table = match.group(0)
        if "SHA-256" in table:
            return table.replace("<table>", '<table class="hashes">', 1)
        return table

    return re.sub(r"<table>.*?</table>", replace, body, flags=re.DOTALL)


def main():
    parser = argparse.ArgumentParser(
        description="Render an evaluation report markdown file to the submission PDF."
    )
    parser.add_argument(
        "--report",
        default=DEFAULT_REPORT,
        help="report markdown to render (default: subset report)",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="output PDF path",
    )
    args = parser.parse_args()
    report_path = Path(args.report)
    report_path = report_path if report_path.is_absolute() else REPO_ROOT / report_path
    output_path = Path(args.output)
    output_path = output_path if output_path.is_absolute() else REPO_ROOT / output_path

    body = markdown.markdown(
        report_path.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code"],
    )
    for symbol, replacement in ASCII_FALLBACKS.items():
        body = body.replace(symbol, replacement)
    body = mark_hash_table(body)
    # Resolve relative image paths against the report file's directory so
    # xhtml2pdf embeds the images regardless of the working directory.
    def absolutize(match):
        src = match.group(1)
        if re.match(r"^(https?:|file:|data:)", src):
            return match.group(0)
        resolved = (report_path.parent / src).resolve()
        return f'src="{resolved.as_uri()}"'

    body = re.sub(r'src="([^"]+)"', absolutize, body)
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as file:
        result = pisa.CreatePDF(html, dest=file, encoding="utf-8")
    if result.err:
        raise RuntimeError(f"PDF rendering failed with {result.err} errors")
    print(f"saved {output_path} ({output_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
