#!/usr/bin/env python3
"""Render FcRn_Antagonist_Translational_Atlas_Preprint.md to PDF via headless
Chrome and export every page to .cache/pdf_pages/page_*.png at 150 DPI.

Includes academic typography CSS with lining numerals (font-variant-numeric:
lining-nums), hyphens: none on code elements, keep-together protection on
Data & Code Availability, figure scale >=72% print width, balanced final-page
fill, and white-space: nowrap protection around confidence intervals, scientific
notation exponents, p-values, PMIDs, DOIs, ISO dates, and Angstrom measurements.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
from pathlib import Path

import markdown
import pymupdf

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "FcRn_Antagonist_Translational_Atlas_Preprint.md"
HTML_PATH = ROOT / ".cache" / "preprint_render.html"
PDF_PATH = ROOT / "FcRn_Antagonist_Translational_Atlas_Preprint.pdf"
PAGES_DIR = ROOT / ".cache" / "pdf_pages"

ACADEMIC_CSS = """
@page {
  size: letter;
  margin: 0.54in 0.55in 0.55in 0.55in;
  @top-left {
    content: "FcRn Antagonists vs. C5 Inhibitors in Myasthenia Gravis";
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.2pt;
    color: #64748b;
  }
  @top-right {
    content: "Bailey (2026) | Preprint";
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.2pt;
    color: #64748b;
  }
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.2pt;
    color: #555;
  }
}
@page :first { @top-left { content: none; } @top-right { content: none; } }
body {
  font-family: "Times New Roman", Times, Georgia, serif;
  font-variant-numeric: lining-nums;
  font-feature-settings: "lnum" 1;
  font-size: 9.4pt;
  line-height: 1.335;
  color: #1a1a1a;
  margin: 0;
}
h1, h2, h3, h4 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  color: #111827;
  page-break-after: avoid;
  font-variant-numeric: lining-nums;
}
h1 { font-size: 13.0pt; line-height: 1.22; margin: 0 0 5px 0; border-bottom: 1.5px solid #1e3a5f; padding-bottom: 4px; }
h2 { font-size: 10.6pt; color: #1e3a5f; margin: 9.5px 0 3.5px 0; border-bottom: 0.6px solid #cbd5e1; }
h3 { font-size: 9.4pt; margin: 7px 0 2px 0; }
p { margin: 0 0 5px 0; orphans: 3; widows: 3; }
ul, ol { margin: 2px 0 5px 0; padding-left: 18px; }
li { margin-bottom: 1.5px; }
blockquote { margin: 6px 0 8px 0; padding: 6px 10px; background: #f8fafc; border-left: 3px solid #1e3a5f; font-size: 8.7pt; }
code, pre, a { hyphens: none; -webkit-hyphens: none; }
code { font-family: "SFMono-Regular", Menlo, Consolas, monospace; font-size: 7.7pt; background: #f3f4f6; padding: 0 2px; font-variant-numeric: lining-nums; }
a { color: #1d4ed8; text-decoration: none; overflow-wrap: anywhere; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 7.3pt;
  line-height: 1.20;
  margin: 4px 0 7.5px 0;
  page-break-inside: avoid;
  font-variant-numeric: lining-nums;
  font-feature-settings: "lnum" 1;
}
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #cbd5e1; padding: 2.0px 3.0px; vertical-align: top; text-align: left; }
th { background: #eff4f9; font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; font-weight: 600; }
table code { font-size: 6.4pt; white-space: nowrap; }
.nowrap { white-space: nowrap; }
.table-caption { page-break-after: avoid; margin: 7.5px 0 2px 0; font-size: 8.2pt; }
.fig-block { page-break-inside: avoid; margin: 5.5px 0 7.5px 0; text-align: center; }
img { max-width: 100%; max-height: 5.65in; width: auto; height: auto; display: block; margin: 2px auto; }
.fig-caption { font-size: 8.0pt; line-height: 1.30; color: #334155; text-align: left; margin: 3px 0 7px 0; }
.keep-section { page-break-inside: avoid; }
ol.references {
  font-size: 7.15pt;
  line-height: 1.15;
  padding-left: 20px;
  font-variant-numeric: lining-nums;
  font-feature-settings: "lnum" 1;
}
ol.references li { page-break-inside: avoid; margin-bottom: 0.9px; }
"""


def find_chrome() -> str:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return cand
    raise RuntimeError("Chrome or Chromium was not found.")


def embed_local_images(html: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        src = match.group(1)
        if src.startswith(("http://", "https://", "data:")):
            return match.group(0)
        img = (ROOT / src).resolve()
        if not img.exists():
            raise FileNotFoundError(f"Missing figure {src}")
        b64 = base64.b64encode(img.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{b64}"'

    return re.sub(r'src="([^"]+\.png)"', _repl, html)


def _wrap_text_nodes(html: str, pattern: str) -> str:
    parts = re.split(r"(<[^>]+>)", html)
    depth = 0
    rx = re.compile(pattern)
    for i, seg in enumerate(parts):
        if seg.startswith("<"):
            low = seg.lower()
            if low.startswith("<a ") or low.startswith("<a>") or low.startswith("<code"):
                depth += 1
            elif low in {"</a>", "</code>"} and depth:
                depth -= 1
            continue
        if depth == 0 and seg:
            parts[i] = rx.sub(r'<span class="nowrap">\g<0></span>', seg)
    return "".join(parts)


def postprocess_html(html: str) -> str:
    # Keep Data and Code Availability heading paired with its intro & bullet list (no split across pages!)
    html = re.sub(
        r"(<h2[^>]*>Data and Code Availability</h2>\s*<p>.*?</p>\s*<ul>.*?</ul>)",
        r'<div class="keep-section">\1</div>',
        html,
        flags=re.S,
    )
    ref = re.search(r"(<h2[^>]*>.*?References.*?</h2>\s*)<ol>", html, flags=re.I | re.S)
    if ref:
        html = html[: ref.start()] + ref.group(1) + '<ol class="references">' + html[ref.end() :]
    html = re.sub(
        r"<p>(<img[^>]+>)</p>\s*<p>(<strong>Figure \d+[\.:].*?)</p>",
        r'<div class="fig-block">\1<p class="fig-caption">\2</p></div>',
        html,
        flags=re.S,
    )
    html = re.sub(r"<p>(<strong>Table \d+[\.:].*?)</p>(\s*<table>)", r'<p class="table-caption">\1</p>\2', html, flags=re.S)
    html = re.sub(r"(?:\d+(?:\.\d+)?\s*×\s*|[<>≤≥]\s*)?10<sup>[^<]+</sup>", r'<span class="nowrap">\g<0></span>', html)
    html = re.sub(r"<em>[pq]</em>\s*[=<>≤≥]\s*(?:<span class=\"nowrap\">[^<]+(?:<sup>[^<]+</sup>)?</span>|[^\s<),;]+)", r'<span class="nowrap">\g<0></span>', html)
    html = _wrap_text_nodes(html, r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
    html = _wrap_text_nodes(html, r"PMID:\s?\d+")
    html = _wrap_text_nodes(html, r"\b\d{4}-\d{2}-\d{2}\b")
    html = _wrap_text_nodes(html, r"\([^()\n]{0,42}\d+(?:\.\d+)?\s*[–−-]\s*(?:\d+(?:\.\d+)?|∞)[^()\n]{0,12}\)")
    html = _wrap_text_nodes(html, r"\[[^\[\]\n]{0,36}\d+(?:\.\d+)?\s*,\s*(?:\d+(?:\.\d+)?|∞)[^\[\]\n]{0,8}\]")
    html = _wrap_text_nodes(html, r"(?:[<>≤≥±+−-]\s*)?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[–−-]\s*\d+(?:,\d{3})*(?:\.\d+)?)?\s*Å²?")
    return html


def build_pdf() -> int:
    body = markdown.markdown(
        MD_PATH.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html5",
    )
    body = postprocess_html(embed_local_images(body))
    html = (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{MD_PATH.stem}</title><style>{ACADEMIC_CSS}</style></head><body>{body}</body></html>"
    )
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(html, encoding="utf-8")
    chrome = find_chrome()
    res = subprocess.run(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            HTML_PATH.as_uri(),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not PDF_PATH.exists():
        raise RuntimeError(res.stderr[-500:])
    if PAGES_DIR.exists():
        for old in PAGES_DIR.glob("page_*.png"):
            old.unlink()
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(PDF_PATH)
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=150, alpha=False)
        pix.save(PAGES_DIR / f"page_{i:02d}.png")
    n = doc.page_count
    doc.close()
    print(f"Built {PDF_PATH.name}: {n} pages, {PDF_PATH.stat().st_size} bytes")
    return n


if __name__ == "__main__":
    build_pdf()
