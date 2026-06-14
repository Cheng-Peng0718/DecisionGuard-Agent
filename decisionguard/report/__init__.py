"""
Report composition layer (presentation only).

This package turns an already-VERIFIED narrative draft + claims ledger into a
professional BI report (self-contained HTML, optional PDF). It is pure
presentation: it introduces no new numbers and makes no LLM calls. Every figure
is substituted from a verified claim, exactly as in the markdown renderer, so the
report cannot say anything the gates did not already clear.
"""

from .html_report import render_report_html, to_pdf

__all__ = ["render_report_html", "to_pdf"]
