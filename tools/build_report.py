"""Render REPORT.md to report.html and report.pdf (A4) with headless Microsoft Edge.

Usage: python tools/build_report.py
"""
import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: A4; margin: 13mm 13mm 12mm 13mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 9.1pt; line-height: 1.33; color: #1a1a1a; }
h1 { font-size: 15pt; margin: 0 0 2px 0; }
h2 { font-size: 11pt; margin: 9px 0 3px 0; border-bottom: 1.5px solid #1f77b4; padding-bottom: 1px; color: #0b3d66; }
h3 { font-size: 9.6pt; margin: 6px 0 2px 0; color: #0b3d66; }
p { margin: 3px 0; }
ul, ol { margin: 2px 0 3px 0; padding-left: 17px; }
li { margin: 1px 0; }
table { border-collapse: collapse; margin: 4px 0; font-size: 8.2pt; width: 100%; }
th, td { border: 1px solid #c8c8c8; padding: 1.5px 5px; text-align: left; }
th { background: #eef3f8; }
img { display: block; margin: 4px auto; max-width: 100%; }
img.half { display: inline-block; width: 49.3%; margin: 2px 0; }
.sub { color: #555; font-size: 8.6pt; margin-bottom: 5px; }
.cap { color: #555; font-size: 8pt; text-align: center; margin: 0 0 5px 0; }
.pb { page-break-before: always; }
code { font-size: 8.2pt; background: #f3f3f3; padding: 0 2px; }
"""


def main() -> None:
    md = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    # Python-Markdown needs a blank line before a list that directly follows a paragraph line.
    md = re.sub(r"(?m)^(?!\s*$)(?!\s*(?:[-*]|\d+\.)\s)(.+)\n(?=(?:[-*]|\d+\.)\s)", r"\1\n\n", md)
    body = markdown.markdown(md, extensions=["tables", "md_in_html"])
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Predictive Maintenance Report</title>" \
           f"<style>{CSS}</style></head><body>{body}</body></html>"
    out_html = ROOT / "report.html"
    out_html.write_text(html, encoding="utf-8")
    out_pdf = ROOT / "report.pdf"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", out_html.as_uri()], check=True, timeout=120)
    print(f"wrote {out_pdf}")


if __name__ == "__main__":
    main()
