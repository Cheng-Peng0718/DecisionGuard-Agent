"""
HTML (and optional PDF) report renderer.

Design identity: the subject is *auditable* statistics, so the signature of the
report is the visible honesty boundary -- VERIFIED findings (cool, solid) sit
apart from AI INTERPRETATION (warm, dashed), and every figure traces to a claim
in a monospace audit trail. Layout is deliberately wkhtmltopdf-safe (block/table
flow, CSS bars -- no flexbox/grid/SVG) so the same HTML prints to a clean PDF.
"""

from __future__ import annotations

import html
import shutil
import subprocess
import tempfile
from datetime import date
from typing import Any, Dict, List, Optional

from ..claims.ledger import ClaimsLedger
from ..claims.schema import _fmt_number
from .styles import REPORT_CSS
from ..narrative.gates import PLACEHOLDER_RE, substitute
from ..narrative.llm import NarrativeDraft


def _cited_ids(draft: NarrativeDraft, ledger: ClaimsLedger) -> List[str]:
    seen: List[str] = []
    for seg in draft.segments:
        for cid, _ in PLACEHOLDER_RE.findall(seg.text):
            if cid not in seen and ledger.get(cid) is not None:
                seen.append(cid)
        for cid in seg.grounds:
            if cid not in seen and ledger.get(cid) is not None:
                seen.append(cid)
    return seen


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _group_rows(ledger: ClaimsLedger):
    """Per-group claims (groupby_summary) -> table+bar rows, if any.

    Deduped by (segment, displayed value): when the question expansion happens to
    run the same groupby twice, the ledger holds duplicate group_summary claims;
    the table should still list each segment once.
    """
    rows = []
    seen = set()
    for c in ledger:
        if c.kind == "group_summary":
            seg = str((c.entity or {}).get("segment", "")).replace("_", " ")
            key = (seg, c.display("value"))
            if key in seen:
                continue
            seen.add(key)
            rows.append((seg, c.value, c.display("value"), c.unit))
    return rows


def _bar_table(ledger: ClaimsLedger) -> str:
    rows = _group_rows(ledger)
    if not rows:
        return ""
    vmax = max((abs(v) for _, v, _, _ in rows), default=0) or 1.0
    # Title from the metric being summarised (first row's column, humanised).
    body = []
    for label, value, disp, _unit in rows:
        pct = max(2.0, min(100.0, abs(value) / vmax * 100.0))
        body.append(
            f'<tr><td class="g-label">{_esc(label)}</td>'
            f'<td class="g-barcell"><span class="g-bar" style="width:{pct:.1f}%"></span></td>'
            f'<td class="g-val">{_esc(disp)}</td></tr>'
        )
    return (
        '<table class="grouptable">'
        '<thead><tr><th>Segment</th><th>Relative</th><th>Value</th></tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table>'
    )


def render_report_html(
    question: str,
    draft: NarrativeDraft,
    ledger: ClaimsLedger,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    meta = meta or {}
    generated = meta.get("generated") or date.today().isoformat()
    scope = meta.get("dataset") or "—"
    rows_n = meta.get("rows")

    cited = _cited_ids(draft, ledger)
    number = {cid: i + 1 for i, cid in enumerate(cited)}

    facts: List[str] = []
    interps: List[str] = []
    for seg in draft.segments:
        rendered = _esc(substitute(seg.text, ledger))
        if seg.type == "fact":
            marks = sorted({number[cid] for cid in seg.grounds if cid in number})
            cite = f'<sup class="cite">[{", ".join(map(str, marks))}]</sup>' if marks else ""
            facts.append(f"{rendered}{cite}")
        else:
            interps.append(rendered)

    n_findings = len(facts)
    n_claims = sum(1 for _ in ledger)

    # --- assemble ---------------------------------------------------------
    P: List[str] = []
    P.append("<header class='report-head'>")
    P.append("<div class='eyebrow'>DecisionGuard &middot; Verified Analysis</div>")
    P.append(f"<h1 class='report-title'>{_esc(question)}</h1>")
    scope_bits = [f"Generated {_esc(generated)}", f"Data: {_esc(scope)}"]
    if rows_n:
        scope_bits.append(f"{int(rows_n):,} rows")
    scope_bits += [f"{n_findings} verified findings", f"{n_claims} claims"]
    P.append("<div class='meta'>" + " &nbsp;&middot;&nbsp; ".join(scope_bits) + "</div>")
    P.append("</header>")

    # Executive summary = the lead verified finding (the narrator's bottom line).
    if facts:
        P.append("<section class='exec'>")
        P.append("<div class='section-label'>Executive summary</div>")
        P.append(f"<p class='lead'>{facts[0]}</p>")
        P.append("</section>")

    P.append("<section class='findings'>")
    P.append("<div class='section-label'>Key findings"
             "<span class='badge ok'>verified</span></div>")
    P.append("<ol class='findings-list'>")
    for f in facts:
        P.append(f"<li>{f}</li>")
    P.append("</ol>")
    table = _bar_table(ledger)
    if table:
        P.append("<div class='table-cap'>By segment</div>")
        P.append(table)
    P.append("</section>")

    if interps:
        P.append("<section class='interpretation'>")
        P.append("<div class='section-label warn'>Interpretation &amp; recommended actions"
                 "<span class='badge ai'>AI-generated &middot; not verified</span></div>")
        P.append("<ul class='interp-list'>")
        for it in interps:
            P.append(f"<li>{it}</li>")
        P.append("</ul>")
        P.append("</section>")

    # Methodology + numbered audit trail.
    P.append("<section class='methodology'>")
    P.append("<div class='section-label'>Methodology &amp; references</div>")
    P.append("<p class='method-note'>Every figure above is computed by a deterministic "
             "statistical engine and traced below. The narrative is generated only from "
             "these verified results; statements that could not be grounded were dropped, "
             "not guessed.</p>")
    P.append("<ol class='refs'>")
    for cid in cited:
        c = ledger.get(cid)
        P.append(
            f"<li><span class='ref-text'>{_esc(c.display('subject'))} = "
            f"<b>{_esc(c.display('value'))}</b></span>"
            f"<span class='ref-prov'>{_esc(cid)} &middot; {_esc(c.source_plugin)} &middot; "
            f"{_esc(c.source_query)}</span></li>"
        )
    P.append("</ol>")
    P.append("</section>")

    body = "\n".join(P)
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{_esc(question)}</title><style>{REPORT_CSS}</style></head>"
        f"<body><main class='report'>{body}</main></body></html>"
    )


def to_pdf(html_str: str, out_path: str) -> str:
    """Render the HTML report to PDF via wkhtmltopdf if available.

    Returns the output path on success. Raises RuntimeError with a clear message
    if no converter is installed (the HTML is always the primary artifact and can
    be printed to PDF from any browser).
    """
    exe = shutil.which("wkhtmltopdf")
    if not exe:
        raise RuntimeError(
            "wkhtmltopdf not found. The HTML report is self-contained -- open it in a "
            "browser and use Print -> Save as PDF, or install wkhtmltopdf for automatic export."
        )
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as fh:
        fh.write(html_str)
        src = fh.name
    subprocess.run(
        [exe, "--quiet", "--enable-local-file-access",
         "--page-size", "Letter", "--margin-top", "16mm", "--margin-bottom", "16mm",
         "--margin-left", "16mm", "--margin-right", "16mm", src, out_path],
        check=True,
    )
    return out_path
