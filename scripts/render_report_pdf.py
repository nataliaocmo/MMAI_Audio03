"""Render the final evaluation report to the submission PDF.

Usage (from the repository root):
    python3 -m venv .venv
    .venv/bin/pip install markdown xhtml2pdf
    .venv/bin/python scripts/render_report_pdf.py

Output: results/submission/evaluation_results.pdf
"""

import re
from pathlib import Path

import markdown
from xhtml2pdf import pisa

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT = REPO_ROOT / "docs" / "evaluation_reports.md"
OUTPUT = REPO_ROOT / "results" / "submission" / "evaluation_results.pdf"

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
    body = markdown.markdown(
        REPORT.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code"],
    )
    for symbol, replacement in ASCII_FALLBACKS.items():
        body = body.replace(symbol, replacement)
    body = mark_hash_table(body)
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("wb") as file:
        result = pisa.CreatePDF(html, dest=file, encoding="utf-8")
    if result.err:
        raise RuntimeError(f"PDF rendering failed with {result.err} errors")
    print(f"saved {OUTPUT.relative_to(REPO_ROOT)} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
