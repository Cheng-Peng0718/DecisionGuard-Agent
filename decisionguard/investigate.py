"""
Investigation orchestrator -- the full DecisionGuard loop.

    user question + df
      -> profile(df) -> data dictionary
      -> expand_fn  : GPT-5.5 -> N focused questions          [business planning]
      -> for each   : run_fn -> StatGuard -> analysis_runs     [validated stats]
      -> aggregate  : claims_from_runs (blocked runs filtered)
      -> generate_fn: GPT-5.5 narrative + gates                [verified report]

Every collaborator is injected, so the whole pipeline is unit-testable offline
with a mock expander, a fake StatGuard runner, and the deterministic narrator. In
production the defaults are the GPT-5.5 expander, the real StatGuard adapter, and
the GPT-5.5 narrator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .backend.statguard_adapter import claims_from_runs, run_statguard
from .claims.ledger import ClaimsLedger
from .data.connection import DataConfig, get_engine
from .data.profile import load_csv, profile_table
from .expansion.plan import AnalysisPlan, ExpandFn
from .narrative.gates import Finding
from .narrative.llm import GenerateFn
from .narrative.pipeline import answer_ad_hoc_question
from .narrative.template_narrator import template_narrator

# (question, df) -> StatGuard result dict with an "analysis_runs" key.
RunFn = Callable[[str, Any], Dict[str, Any]]


@dataclass
class Investigation:
    question: str
    plan: AnalysisPlan
    markdown: str
    findings: List[Finding] = field(default_factory=list)
    n_runs: int = 0
    n_claims: int = 0
    dropped_segments: List[int] = field(default_factory=list)
    drop_detail: List = field(default_factory=list)
    # --- deep debug capture ----------------------------------------------
    claims_dump: List[Dict[str, Any]] = field(default_factory=list)
    runs_dump: List[Dict[str, Any]] = field(default_factory=list)
    draft_segments: List = field(default_factory=list)
    all_findings: List = field(default_factory=list)
    vocabulary: List = field(default_factory=list)
    # live objects for the report layer (presentation renders over these)
    draft: Any = None
    ledger: Any = None
    # forced data-quality diagnosis (deterministic, once per dataset)
    diagnosis: Dict[str, Any] = field(default_factory=dict)


def profile_dataframe(df) -> str:
    """Build the data-dictionary text the expander reads (DuckDB profile)."""
    engine = get_engine(DataConfig(backend="duckdb", path=":memory:"))
    df.to_sql("data", engine, index=False, if_exists="replace")
    return profile_table(engine, "data").dictionary_text()


def investigate(
    question: str,
    df,
    *,
    expand_fn: ExpandFn,
    generate_fn: GenerateFn = template_narrator,
    run_fn: RunFn = run_statguard,
    on_human_review: str = "approve",
    on_trace=None,
    on_review=None,
) -> Investigation:
    """Run the full expand -> analyze -> aggregate -> narrate loop.

    on_trace (optional): called with small dicts describing each stage, so a UI
    can show the reasoning as it happens. Events:
      {"stage":"expand","questions":[...]}            -- the focused plan
      {"stage":"analyze","question": q}               -- starting one analysis
      {"stage":"sg","question": q, "type":"tool"/"final", "tool":..., "reasoning":...}
                                                       -- StatGuard's own steps
      {"stage":"ran","question": q, "tools":[...]}    -- tools StatGuard used
      {"stage":"aggregate","n_claims":N,"dropped":[...]}
    """
    def _emit(ev):
        if on_trace is not None:
            try:
                on_trace(ev)
            except Exception:
                pass

    data_dictionary = profile_dataframe(df)

    # FORCED data-quality diagnosis: deterministic, once per dataset, before any
    # analysis. Informs (surfaced in trace + report), never blocks. Degrades
    # gracefully if the installed StatGuard predates core.data_prep.
    diagnosis: Dict[str, Any] = {}
    try:
        from core.data_prep import diagnose_dataframe
        diagnosis = diagnose_dataframe(df) or {}
        _emit({"stage": "diagnose",
               "n_issues": diagnosis.get("n_issues", 0),
               "severity": diagnosis.get("severity_counts", {}),
               "issues": diagnosis.get("issues", [])})
    except Exception:
        diagnosis = {}

    plan = expand_fn(question, data_dictionary)
    _emit({"stage": "expand", "questions": [fq.question for fq in plan]})

    all_runs: List[Dict[str, Any]] = []

    # Mode B human-in-the-loop: wrap on_review so the thinking trace also logs
    # that a confirmation was requested.
    review_cb = None
    if on_review is not None:
        def review_cb(prompt, review):
            _emit({"stage": "review", "prompt": prompt, "review": review})
            return on_review(prompt, review)

    for fq in plan:
        _emit({"stage": "analyze", "question": fq.question})
        kwargs = {}
        if on_trace is not None:
            kwargs["on_event"] = (
                lambda ev, _q=fq.question: _emit({"stage": "sg", "question": _q, **ev}))
        if review_cb is not None:
            kwargs["on_review"] = review_cb
        if kwargs:
            try:
                result = run_fn(fq.question, df, **kwargs)
            except TypeError:        # mock run_fn doesn't accept these kwargs
                result = run_fn(fq.question, df)
        else:
            result = run_fn(fq.question, df)
        runs = result.get("analysis_runs", []) or []
        all_runs.extend(runs)
        tools = list(dict.fromkeys(r.get("tool_name") for r in runs if r.get("tool_name")))
        _emit({"stage": "ran", "question": fq.question, "tools": tools})

    claims = claims_from_runs(all_runs)
    ledger = ClaimsLedger(claims)

    # Narrate the ORIGINAL question, grounded in all verified claims.
    report = answer_ad_hoc_question(question, ledger, generate_fn)
    _emit({"stage": "aggregate", "n_claims": len(claims),
           "dropped": report.dropped_segments})

    # --- debug dumps ------------------------------------------------------
    claims_dump = [{
        "id": c.claim_id, "kind": c.kind, "value": c.value, "unit": c.unit,
        "magnitude": c.magnitude, "significant": c.significant, "p_value": c.p_value,
        "ci": c.ci, "entity": c.entity, "subject": c.subject,
        "source_plugin": c.source_plugin,
    } for c in claims]
    runs_dump = []
    for r in all_runs:
        md = r.get("metadata") or {}
        runs_dump.append({
            "tool_name": r.get("tool_name"), "run_id": r.get("run_id"),
            "status": r.get("status"),
            "blocked_or_failed": bool(md.get("blocked_or_failed", False)),
            "evidence_categories": r.get("evidence_categories"),
            "n_claims": len(claims_from_runs([r])),
        })

    return Investigation(
        question=question,
        plan=plan,
        markdown=report.markdown,
        findings=report.findings,
        n_runs=len(all_runs),
        n_claims=len(claims),
        dropped_segments=report.dropped_segments,
        drop_detail=report.drop_detail or [],
        claims_dump=claims_dump,
        runs_dump=runs_dump,
        draft_segments=report.draft_segments or [],
        all_findings=report.all_findings or [],
        vocabulary=report.vocabulary or [],
        draft=report.final_draft,
        ledger=ledger,
        diagnosis=diagnosis,
    )
