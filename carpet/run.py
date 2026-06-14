"""DecisionGuard Layer-2 carpet runner.

Runs the end-to-end investigate() pipeline over the case matrix, SILENCING
StatGuard's verbose node prints (the reason PowerShell overflows), runs the
automated quality checks, and writes a single markdown report for review. Only a
short progress line and a final summary go to the console.

Usage (local, real LLMs -- needs OPENAI_API_KEY):
    python -m carpet.run --out carpet_report.md

Offline harness check (no API; mock expander + template narrator + canned runs):
    python -m carpet.run --out carpet_report.md --mock

    python -m carpet.run --out r.md --only multi   # run a subset by id prefix
"""

from __future__ import annotations

import argparse
import io
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

from decisionguard.investigate import Investigation, investigate

from . import datasets
from .cases import CASES, Case
from .checks import Signal, run_checks, worst_severity


# --------------------------------------------------------------------------
# Collaborators
# --------------------------------------------------------------------------
def live_collaborators():
    from decisionguard.backend.statguard_adapter import run_statguard
    from decisionguard.expansion.openai_backend import make_openai_expand_fn
    from decisionguard.narrative.openai_backend import make_openai_generate_fn
    return make_openai_expand_fn(), make_openai_generate_fn(), run_statguard


def _mock_run_fn(question: str, df: pd.DataFrame):
    """Offline stand-in for StatGuard: a real two-group comparison computed from
    the df (no LLM, no SG graph) so the harness mechanics can be validated."""
    cats = [c for c in df.columns if (df[c].dtype == object or df[c].nunique() <= 6)
            and df[c].nunique() >= 2]
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 6]
    if not cats or not nums:
        return {"analysis_runs": []}
    group, target = cats[0], nums[0]
    means = df.groupby(group)[target].mean().sort_values(ascending=False)
    top, low = str(means.index[0]), str(means.index[-1])
    diff = float(means.iloc[0] - means.iloc[-1])
    run = {
        "run_id": f"mock_{abs(hash(question)) % 100000}",
        "tool_name": "statistical_group_comparison",
        "status": "ok", "success": True,
        "evidence_categories": ["group_comparison"],
        "arguments": {"target_col": target, "group_col": group},
        "metrics": {
            "method": "Welch independent two-sample t-test",
            "top_group": top, "lowest_group": low,
            "top_minus_lowest_mean_difference": round(diff, 4),
            "effect_size": -0.6, "effect_size_name": "Hedges g",
            "effect_size_ci_low": -0.8, "effect_size_ci_high": -0.4,
            "effect_size_magnitude": "medium",
            "p_value": 0.001, "significant_at_alpha": True, "nobs": int(len(df)),
        },
        "tables": {}, "metadata": {},
    }
    return {"analysis_runs": [run]}


def mock_collaborators():
    from decisionguard.expansion.plan import mock_clinic_expander
    from decisionguard.narrative.template_narrator import template_narrator
    return mock_clinic_expander, template_narrator, _mock_run_fn


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
@dataclass
class Result:
    case: Case
    inv: Optional[Investigation]
    signals: List[Signal]
    error: Optional[str]


def run_one(case: Case, expand_fn, generate_fn, run_fn) -> Result:
    df = datasets.build(case.dataset)
    sink = io.StringIO()
    try:
        # Silence StatGuard's node prints so the console stays readable.
        with redirect_stdout(sink), redirect_stderr(sink):
            inv = investigate(case.question, df, expand_fn=expand_fn,
                              generate_fn=generate_fn, run_fn=run_fn)
        return Result(case, inv, run_checks(inv), None)
    except Exception:
        return Result(case, None, [("FAIL", "exception during investigate")],
                      traceback.format_exc())


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def write_markdown(results: List[Result], path: str, mode: str) -> None:
    lines: List[str] = []
    lines.append("# DecisionGuard end-to-end carpet")
    lines.append("")
    lines.append(f"Mode: **{mode}** | cases: **{len(results)}**")
    lines.append("")

    # Summary table.
    lines.append("## Summary")
    lines.append("")
    lines.append("| id | dataset | status | runs | claims | dropped | flags |")
    lines.append("|----|---------|--------|------|--------|---------|-------|")
    for r in results:
        sev = "ERROR" if r.error else worst_severity(r.signals)
        runs = r.inv.n_runs if r.inv else "-"
        claims = r.inv.n_claims if r.inv else "-"
        dropped = len(r.inv.dropped_segments) if r.inv else "-"
        flags = sum(1 for s, _ in r.signals if s in ("FAIL", "WARN"))
        lines.append(f"| {r.case.id} | {r.case.dataset} | {sev} | {runs} | "
                     f"{claims} | {dropped} | {flags} |")
    lines.append("")

    # Per-case detail.
    lines.append("## Cases")
    lines.append("")
    for r in results:
        sev = "ERROR" if r.error else worst_severity(r.signals)
        lines.append(f"### {r.case.id} — {sev}")
        lines.append("")
        lines.append(f"*Dataset:* `{r.case.dataset}` | *Probe:* {r.case.note}")
        lines.append("")
        lines.append(f"**Question:** {r.case.question}")
        lines.append("")
        if r.error:
            lines.append("```")
            lines.append(r.error.strip())
            lines.append("```")
            lines.append("")
            continue
        if r.signals:
            lines.append("**Signals:**")
            lines.append("")
            for s, msg in r.signals:
                lines.append(f"- `{s}` {msg}")
            lines.append("")
        if r.inv.drop_detail:
            lines.append("**Dropped segments (what was lost & why):**")
            lines.append("")
            for idx, text, reasons in r.inv.drop_detail:
                lines.append(f"- segment [{idx}]: \"{text.strip()}\"")
                for reason in reasons:
                    lines.append(f"    - reason: {reason}")
            lines.append("")
        lines.append("**Expanded questions:**")
        lines.append("")
        for fq in r.inv.plan:
            lines.append(f"- {fq.question}")
        lines.append("")
        lines.append("**Report:**")
        lines.append("")
        lines.append(r.inv.markdown.strip())
        lines.append("")
        lines.append("---")
        lines.append("")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def _fmt_claim_row(c: dict) -> str:
    def g(k):
        v = c.get(k)
        return "" if v is None else v
    return (f"| `{g('id')}` | {g('kind')} | {g('value')} | {g('unit')} | "
            f"{g('magnitude')} | {g('significant')} | {g('p_value')} | `{g('source_plugin')}` |")


def write_debug_markdown(results: List[Result], path: str, mode: str) -> None:
    """Exhaustive per-case dump: raw draft, every finding, full ledger, run table,
    vocabulary, dropped detail -- everything needed to fix without guessing."""
    L: List[str] = [f"# DecisionGuard carpet — DEBUG dump", "",
                    f"Mode: **{mode}** | cases: **{len(results)}**", ""]
    for r in results:
        sev = "ERROR" if r.error else worst_severity(r.signals)
        L += [f"## {r.case.id} — {sev}", "",
              f"*Dataset:* `{r.case.dataset}` | *Probe:* {r.case.note}", "",
              f"**Question:** {r.case.question}", ""]
        if r.error:
            L += ["```", r.error.strip(), "```", ""]
            continue
        inv = r.inv

        if r.signals:
            L += ["**Signals:**", ""] + [f"- `{s}` {m}" for s, m in r.signals] + [""]

        L += ["**Expanded questions:**", ""] + [f"- {fq.question}" for fq in inv.plan] + [""]

        L += ["**Analysis runs (tool -> claims):**", "",
              "| tool | status | blocked/failed | claims | evidence |",
              "|------|--------|----------------|--------|----------|"]
        for rd in inv.runs_dump:
            ev = ", ".join(rd.get("evidence_categories") or [])
            L.append(f"| `{rd['tool_name']}` | {rd['status']} | {rd['blocked_or_failed']} | "
                     f"{rd['n_claims']} | {ev} |")
        L.append("")

        L += ["**Claims ledger:**", "",
              "| id | kind | value | unit | magnitude | significant | p | source |",
              "|----|------|-------|------|-----------|-------------|---|--------|"]
        L += [_fmt_claim_row(c) for c in inv.claims_dump]
        L.append("")

        L += ["**Digit-label vocabulary (gate allow-list):** "
              + (", ".join(f"`{v}`" for v in inv.vocabulary) or "(empty)"), ""]

        L += ["**RAW narrator draft (pre-gate, all segments):**", ""]
        for i, typ, grounds, text in inv.draft_segments:
            L.append(f"- `[{i}]` *{typ}* grounds={grounds}")
            L.append(f"    > {text}")
        L.append("")

        if inv.all_findings:
            L += ["**All gate findings (first pass):**", ""]
            for seg_i, gate, sev2, msg in inv.all_findings:
                L.append(f"- seg `[{seg_i}]` `{sev2}` **{gate}**: {msg}")
            L.append("")

        if inv.drop_detail:
            L += ["**DROPPED segments (what was lost & why):**", ""]
            for idx, text, reasons in inv.drop_detail:
                L.append(f"- `[{idx}]` \"{text.strip()}\"")
                for reason in reasons:
                    L.append(f"    - reason: {reason}")
            L.append("")

        L += ["**Final rendered report:**", "", inv.markdown.strip(), "", "---", ""]

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DecisionGuard end-to-end carpet")
    ap.add_argument("--out", default="carpet_report.md", help="markdown output path")
    ap.add_argument("--mock", action="store_true", help="offline: mock expander/narrator/runs")
    ap.add_argument("--only", default="", help="run only cases whose id starts with this")
    ap.add_argument("--debug", action="store_true", help="exhaustive per-case dump for diagnosis")
    ap.add_argument("--report-dir", default="", help="also write a professional HTML (+PDF) report per case to this dir")
    args = ap.parse_args(argv)

    cases = ([c for c in CASES if any(c.id.startswith(p) for p in args.only.split(","))]
             if args.only else CASES)
    expand_fn, generate_fn, run_fn = mock_collaborators() if args.mock else live_collaborators()
    mode = "mock (offline)" if args.mock else "live (GPT-5.5 + StatGuard)"

    results: List[Result] = []
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case.id} ({case.dataset}) ...", flush=True)
        results.append(run_one(case, expand_fn, generate_fn, run_fn))

    if args.report_dir:
        import os
        from decisionguard.report import render_report_html, to_pdf
        os.makedirs(args.report_dir, exist_ok=True)
        made = 0
        for r in results:
            if r.error or r.inv is None or r.inv.draft is None:
                continue
            html = render_report_html(r.inv.question, r.inv.draft, r.inv.ledger,
                                      {"dataset": r.case.dataset})
            hp = os.path.join(args.report_dir, f"{r.case.id}.html")
            with open(hp, "w", encoding="utf-8") as fh:
                fh.write(html)
            made += 1
            try:
                to_pdf(html, os.path.join(args.report_dir, f"{r.case.id}.pdf"))
            except Exception as e:
                print(f"    (PDF skipped for {r.case.id}: {e})", flush=True)
        print(f"wrote {made} HTML report(s) to {args.report_dir}/", flush=True)

    if args.debug:
        write_debug_markdown(results, args.out, mode)
    else:
        write_markdown(results, args.out, mode)

    # Console summary only.
    counts = {"OK": 0, "INFO": 0, "WARN": 0, "FAIL": 0, "ERROR": 0}
    for r in results:
        counts[("ERROR" if r.error else worst_severity(r.signals))] += 1
    print("\n=== summary ===")
    for sev in ("FAIL", "ERROR", "WARN", "INFO", "OK"):
        if counts[sev]:
            print(f"  {sev}: {counts[sev]}")
    print(f"\nwrote {args.out}")
    return 1 if (counts["FAIL"] or counts["ERROR"]) else 0


if __name__ == "__main__":
    sys.exit(main())
