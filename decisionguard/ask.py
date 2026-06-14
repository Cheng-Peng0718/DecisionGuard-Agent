"""
Single-question CLI -- the "actually use it" entry point.

Ask DecisionGuard a question about YOUR data and get a verified report
(professional HTML, optional PDF, optional markdown). This is what you run to
drive the product by hand; the carpet only exercises fixed built-in cases.

    # live (uses your OpenAI key from the environment, same as the carpet):
    python -m decisionguard.ask --data sales.csv "Which channel has more returns, and why?"
    python -m decisionguard.ask --data clinic.csv "How do clinics differ on readmissions?" \\
        --out report.html --markdown report.md

    # offline plumbing check (no LLM, deterministic stand-in):
    python -m decisionguard.ask --data sales.csv "..." --mock

Supports .csv / .tsv / .parquet / .xlsx data files. Open the resulting .html in
any browser -- that is your viewer; no separate frontend is needed.
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from .investigate import investigate
from .report import render_report_html, to_pdf


def _read_data(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def _collaborators(mock: bool):
    if mock:
        # Offline stand-ins live in the carpet (dev-only dependency).
        from carpet.run import mock_collaborators
        return mock_collaborators()
    from decisionguard.backend.statguard_adapter import run_statguard
    from decisionguard.expansion.openai_backend import make_openai_expand_fn
    from decisionguard.narrative.openai_backend import make_openai_generate_fn
    return make_openai_expand_fn(), make_openai_generate_fn(), run_statguard


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="decisionguard.ask",
                                 description="Ask a question about your data; get a verified report.")
    ap.add_argument("question", help="the business question, in plain language")
    ap.add_argument("--data", required=True, help="path to your data (.csv/.tsv/.parquet/.xlsx)")
    ap.add_argument("--out", default="report.html", help="HTML report output path (default report.html)")
    ap.add_argument("--markdown", default="", help="also write the plain markdown report to this path")
    ap.add_argument("--no-pdf", action="store_true", help="do not attempt a PDF alongside the HTML")
    ap.add_argument("--mock", action="store_true", help="offline plumbing check (no LLM)")
    args = ap.parse_args(argv)

    if not os.path.exists(args.data):
        print(f"error: data file not found: {args.data}", file=sys.stderr)
        return 2

    df = _read_data(args.data)
    print(f"Loaded {len(df):,} rows x {len(df.columns)} cols from {args.data}", flush=True)

    expand_fn, generate_fn, run_fn = _collaborators(args.mock)
    print("Investigating" + (" (mock)" if args.mock else " (live -- this calls the LLMs)") + " ...",
          flush=True)
    inv = investigate(args.question, df, expand_fn=expand_fn,
                      generate_fn=generate_fn, run_fn=run_fn)

    # Professional HTML report (the primary artifact).
    scope = os.path.basename(args.data)
    html = render_report_html(args.question, inv.draft, inv.ledger,
                              {"dataset": scope, "rows": len(df)})
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"\nHTML report  -> {args.out}", flush=True)

    if not args.no_pdf:
        pdf_path = os.path.splitext(args.out)[0] + ".pdf"
        try:
            to_pdf(html, pdf_path)
            print(f"PDF report   -> {pdf_path}", flush=True)
        except Exception as e:
            print(f"PDF skipped  ({e})", flush=True)

    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as fh:
            fh.write(inv.markdown)
        print(f"Markdown     -> {args.markdown}", flush=True)

    n_facts = sum(1 for s in (inv.draft.segments if inv.draft else []) if s.type == "fact")
    print(f"\n{inv.n_claims} verified claims | {n_facts} findings"
          + (f" | {len(inv.dropped_segments)} segment(s) dropped by gates"
             if inv.dropped_segments else " | nothing dropped"))
    print("Open the .html in your browser to view the report.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
