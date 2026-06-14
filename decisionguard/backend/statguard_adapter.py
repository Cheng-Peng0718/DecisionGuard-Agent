"""
StatGuard adapter -- the bridge between the two systems.

This replaces the stand-in engine. DecisionGuard hands StatGuard a natural-language
question + a DataFrame; StatGuard's own supervisor (cheap model) routes to its
validated plugins and returns verified `analysis_runs`. This module then maps
those runs into DecisionGuard `Claim` objects that the narrative + gates consume.

Two halves, deliberately separated:
  * run_statguard(...)      -- the live call into StatGuard (needs StatGuard
                               installed + OPENAI_API_KEY). Lazy import.
  * claims_from_runs(runs)  -- PURE mapping, no StatGuard import, fully unit-testable
                               against a fixture of real run dicts.

Mapping contract (what DG reads from a StatGuard run dict):
  run["status"]            ok | warning | blocked | failed   -> filter
  run["metadata"]["blocked_or_failed"]                       -> filter
  run["tool_name"]                                           -> which mapper
  run["arguments"]         {"target_col", "group_col", ...}
  run["metrics"]           the verified statistics (NOT run["details"])

Causal stance: every claim from observational analysis is supports_causal=False.
"""

from __future__ import annotations

import re

from typing import Any, Callable, Dict, List, Optional

from ..claims.ledger import ClaimsLedger
from ..claims.schema import Claim


# --------------------------------------------------------------------------
# Live call into StatGuard (lazy; needs StatGuard installed + a key)
# --------------------------------------------------------------------------

_HEADLESS_ON_EVENT = None   # cached: does the installed run_headless accept on_event?


_CLEAN_VERBS = {
    "drop": "drop rows with missing values",
    "impute": "fill in missing values",
    "cast": "change the type of",
    "dedup": "remove duplicate rows",
    "standardize": "standardize the category labels in",
    "clip": "clip outliers in",
}


def translate_review(review: Dict[str, Any]) -> str:
    """Turn StatGuard's technical pending-review into a business-readable prompt.

    `review` is StatGuard's pending dict: {tool_name, arguments, reason, status}.
    The `reason` already carries a business-level explanation (the plugin's
    confirmation policy writes it), so we lead with a plain-language action line
    and append the reason.
    """
    review = review or {}
    tool = review.get("tool_name")
    args = review.get("arguments", {}) or {}
    reason = (review.get("reason") or "").strip()

    if tool == "clean_data":
        action_type = str(args.get("action_type", "")).lower().strip()
        cols = args.get("columns")
        verb = _CLEAN_VERBS.get(action_type, f"apply '{action_type}' to")
        where = ""
        if cols:
            names = cols if isinstance(cols, list) else [cols]
            where = " " + ", ".join(f"`{c}`" for c in names)
        head = f"StatGuard wants to {verb}{where}."
        tail = reason or "This permanently changes the working dataset."
        return f"{head} {tail}"

    head = f"StatGuard wants to run `{tool}`." if tool else "StatGuard needs confirmation."
    return f"{head} {reason}".strip()


def run_statguard(question: str, df, *, workspace_dir=None, max_steps: int = 20,
                  on_human_review: str = "approve", on_event=None,
                  on_review=None) -> Dict[str, Any]:
    """Drive the full StatGuard graph headless and return its raw result dict
    (status, analysis_runs, final_answer, ...). Import is lazy so the mapper
    below stays testable without StatGuard present.

    on_event (optional): relayed to StatGuard so callers can observe the agent's
    tool selection / reasoning -- but only if the installed StatGuard supports
    it. Against an older StatGuard the argument is simply not forwarded, so
    DecisionGuard keeps working (without the StatGuard-internal trace).

    on_review (optional): enables Mode B human-in-the-loop. When provided, any
    StatGuard action that needs confirmation (e.g. a destructive clean step)
    PAUSES; we translate it to a business prompt and call on_review(prompt,
    review) -> bool. True runs the action, False skips it. Without on_review the
    run is fully automated (on_human_review, default 'approve'). Degrades to
    automated mode against a StatGuard too old to support resume."""
    global _HEADLESS_ON_EVENT
    from core.headless import run_headless   # provided by the StatGuard package
    if _HEADLESS_ON_EVENT is None:
        import inspect
        try:
            _HEADLESS_ON_EVENT = "on_event" in inspect.signature(run_headless).parameters
        except (ValueError, TypeError):
            _HEADLESS_ON_EVENT = False
    kwargs = dict(workspace_dir=workspace_dir, max_steps=max_steps)
    if _HEADLESS_ON_EVENT:
        kwargs["on_event"] = on_event

    # Mode A: fully automated (no human callback).
    if on_review is None:
        kwargs["on_human_review"] = on_human_review
        return run_headless(question, df, **kwargs)

    # Mode B: escalate + resume loop, asking the human via on_review.
    try:
        from core.headless import resume_headless
    except Exception:
        # StatGuard too old to pause/resume -> fall back to automated mode.
        kwargs["on_human_review"] = on_human_review
        return run_headless(question, df, **kwargs)

    import uuid as _uuid
    thread_id = f"dg_{_uuid.uuid4().hex[:8]}"
    kwargs["on_human_review"] = "escalate"
    kwargs["thread_id"] = thread_id
    result = run_headless(question, df, **kwargs)

    guard = 0
    while result.get("status") == "needs_review" and guard < max_steps:
        guard += 1
        review = result.get("review", {}) or {}
        prompt = translate_review(review)
        try:
            approved = bool(on_review(prompt, review))
        except Exception:
            approved = False   # fail safe: never run an unconfirmed destructive op
        result = resume_headless(
            result.get("thread_id", thread_id),
            approved,
            result.get("workspace_dir", workspace_dir),
            on_human_review="escalate",
        )
    return result


# --------------------------------------------------------------------------
# Pure mapping: StatGuard analysis_runs -> DecisionGuard Claims
# --------------------------------------------------------------------------

def _is_substantive(run: Dict[str, Any]) -> bool:
    """Keep only runs that actually computed something. A blocked/failed run
    (e.g. the supervisor's first attempt with a wrong column name) carries
    metrics={status,success} only and must be dropped."""
    if run.get("status") not in ("ok", "warning"):
        return False
    if (run.get("metadata") or {}).get("blocked_or_failed"):
        return False
    return run.get("success", False) is not False


def _metric_label(col: str | None) -> str:
    return (col or "the outcome").replace("_", " ")


_MONEY_HINTS = ("usd", "dollar", "revenue", "price", "cost", "sales",
                "spend", "amount", "gmv", "profit", "margin", "arpu", "mrr", "arr")


def _is_money(col: Any) -> bool:
    """Heuristic: does this column hold money? Display-only (chooses the $ unit)."""
    c = str(col or "").lower()
    return any(h in c for h in _MONEY_HINTS)


def _human(value: Any) -> str:
    """Display form of a raw data value or label: snake_case -> spaced words.

    Presentation only -- the raw value is kept in entity/claim_id for grounding
    and vocabulary, so this never affects what the gates check. It just stops the
    narrator echoing schema tokens like 'in_store' / 'wait_minutes' into prose.
    """
    return str(value).replace("_", " ").strip()


def _sig(p: Any, alpha: float = 0.05) -> Optional[bool]:
    """Structured significance flag carried into the claim (None when no p-value)."""
    try:
        return None if p is None else (float(p) <= alpha)
    except (TypeError, ValueError):
        return None


def _map_group_comparison(run: Dict[str, Any]) -> List[Claim]:
    """statistical_group_comparison / independent_t_test -> up to 2 DG claims:
    a magnitude (mean-difference) claim and a standardized effect-size claim.

    Note: StatGuard's extract() reports the gap via top_minus_lowest_mean_difference
    (always >= 0, with top_group the higher one) and drops the signed mean-diff CI
    from metrics -- only the effect-size CI survives. So the magnitude claim has no
    CI; the effect-size claim does.
    """
    m = run.get("metrics", {}) or {}
    args = run.get("arguments", {}) or {}
    rid = run.get("run_id", "run")
    target = args.get("target_col") or m.get("target_col")
    group = args.get("group_col") or m.get("group_col")
    top, low = m.get("top_group"), m.get("lowest_group")
    metric_label = _metric_label(target)
    method = m.get("method", "group comparison")
    query = f"{method}: {target} by {group}"
    claims: List[Claim] = []

    diff = m.get("top_minus_lowest_mean_difference")
    is_mean_diff = diff is not None
    if diff is None:
        # nonparametric_group_comparison (Kruskal-Wallis / Mann-Whitney) reports a
        # median gap instead of a mean gap. Same shape, different central tendency.
        diff = m.get("top_minus_lowest_median_difference")
    if diff is not None and top is not None and low is not None:
        # Unit choice (display only): a difference of two PROPORTIONS is in
        # percentage points (detected when both group means sit in [0,1], and only
        # for a mean-difference -- a median diff on a 0/1 column is meaningless).
        # A money target shows dollars. Otherwise a bare ratio.
        tm, lm = m.get("top_group_mean"), m.get("lowest_group_mean")
        is_prop = (is_mean_diff and tm is not None and lm is not None
                   and 0.0 <= float(tm) <= 1.0 and 0.0 <= float(lm) <= 1.0)
        cmp_unit = "points" if is_prop else ("usd" if _is_money(target) else "ratio")
        claims.append(Claim(
            claim_id=f"{rid}_cmp",
            kind="comparison",
            value=float(diff),
            unit=cmp_unit,
            entity={"segment": str(top), "vs_segment": str(low), "metric": str(target)},
            subject=f"the {metric_label} gap between {_human(top)} and {_human(low)}",
            direction="increase",                 # top exceeds lowest by construction
            ci=None,                               # SG drops mean-diff CI from metrics
            p_value=m.get("p_value"),
            n=m.get("nobs"),
            significant=(m.get("significant_at_alpha")
                         if m.get("significant_at_alpha") is not None
                         else _sig(m.get("p_value"))),
            supports_causal=False,
            source_plugin=run.get("tool_name", ""),
            source_query=query,
        ))

    es = m.get("effect_size")
    if es is not None:
        ci = None
        lo, hi = m.get("effect_size_ci_low"), m.get("effect_size_ci_high")
        if lo is not None and hi is not None:
            ci = (float(lo), float(hi))
        ename = m.get("effect_size_name", "effect size")
        claims.append(Claim(
            claim_id=f"{rid}_es",
            kind="effect_size",
            value=float(es),
            unit="ratio",
            entity={"segment": str(top), "vs_segment": str(low), "metric": str(target)},
            subject=(f"the {ename} effect size for {metric_label} "
                     f"between {_human(top)} and {_human(low)}"),
            ci=ci,
            p_value=m.get("p_value"),
            n=m.get("nobs"),
            magnitude=m.get("effect_size_magnitude"),
            significant=(m.get("significant_at_alpha")
                         if m.get("significant_at_alpha") is not None
                         else _sig(m.get("p_value"))),
            supports_causal=False,
            source_plugin=run.get("tool_name", ""),
            source_query=query,
        ))

    return claims


def _map_groupby(run: Dict[str, Any]) -> List[Claim]:
    """groupby_summary -> one claim per group for the PRIMARY aggregate.

    This is the core BI "rate/level per segment" answer (e.g. return rate per
    channel, average readmission per clinic). StatGuard puts the grouped rows in
    run['tables']['payload'] (metrics is empty for this descriptive plugin), as a
    list of dicts with the group key(s) plus '{func}_{value_col}' columns.

    Descriptive, so no p-value / magnitude / significance -- these are levels, not
    tests. One claim per group keeps the ledger tight and lets the narrator rank
    or compare them.
    """
    payload = ((run.get("tables") or {}).get("payload")) or {}
    rows = payload.get("rows") or []
    group_cols = payload.get("group_cols") or []
    value_col = payload.get("value_col")
    agg_funcs = payload.get("agg_funcs") or []
    if not rows or not group_cols or not value_col:
        return []

    # Pick a single primary aggregate to narrate (a rate beats a raw sum/count).
    order = ["mean", "median", "sum", "min", "max", "count"]
    present = [f for f in order if f"{f}_{value_col}" in (payload.get("columns") or [])]
    if not present:
        present = [f for f in agg_funcs if f"{f}_{value_col}" in (rows[0] if rows else {})]
    if not present:
        return []
    func = present[0]
    col = f"{func}_{value_col}"
    metric_label = _metric_label(value_col)
    phrase = {"mean": "the average", "median": "the median", "sum": "the total",
              "min": "the minimum", "max": "the maximum",
              "count": "the number of records for"}.get(func, f"the {func} of")
    unit = "count" if func == "count" else "ratio"
    # A mean of a 0/1 column is a rate -> show as a percentage (0.19 -> 19%).
    if func == "mean":
        vals = [r[col] for r in rows if isinstance(r.get(col), (int, float))]
        if vals and all(0.0 <= float(v) <= 1.0 for v in vals):
            unit = "proportion"
    rid = run.get("run_id", "run")
    method = run.get("title") or "group summary"

    claims: List[Claim] = []
    for row in rows[:25]:                      # cap: avoid flooding the ledger
        if col not in row or row[col] is None:
            continue
        label = " / ".join(str(row.get(gc, "")) for gc in group_cols).strip()
        if not label:
            continue
        label_h = _human(label)               # display form; raw label keeps id/entity stable
        subject = (f"{phrase} {label_h}" if func == "count"
                   else f"{phrase} {metric_label} for {label_h}")
        claims.append(Claim(
            claim_id=f"{rid}_grp_{_safe_id(label)}",
            kind="group_summary",
            value=float(row[col]),
            unit=unit,
            entity={"segment": label, "metric": str(value_col), "agg": func},
            subject=subject,
            direction=None,
            ci=None,
            p_value=None,
            n=int(row[f"count_{value_col}"]) if f"count_{value_col}" in row else None,
            magnitude=None,
            significant=None,                  # descriptive, not a test
            supports_causal=False,
            source_plugin=run.get("tool_name", ""),
            source_query=f"{method}: {func} of {value_col} by {', '.join(group_cols)}",
        ))
    return claims


def _dir_from_sign(x: float, tol: float = 1e-12) -> str:
    return "increase" if x > tol else "decrease" if x < -tol else "no_change"


def _safe_id(s: str) -> str:
    """Claim ids must match [A-Za-z0-9_]+ (the placeholder grammar). Categorical
    levels like 'clinic_Clinic 7' contain spaces, which would silently break
    substitution and drop the claim -- so collapse anything else to underscore."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(s)).strip("_")


def _map_correlation(run: Dict[str, Any]) -> List[Claim]:
    """run_correlation_test -> one correlation claim (metrics has all we need)."""
    m = run.get("metrics", {}) or {}
    args = run.get("arguments", {}) or {}
    rid = run.get("run_id", "run")
    r = m.get("correlation")
    if r is None:
        return []
    x, y = args.get("x_col"), args.get("y_col")
    lo, hi = m.get("ci_lower"), m.get("ci_upper")
    ci = (float(lo), float(hi)) if lo is not None and hi is not None else None
    return [Claim(
        claim_id=f"{rid}_corr",
        kind="correlation",
        value=float(r),
        unit="ratio",
        entity={"metric": str(x)},
        subject=f"the correlation between {_metric_label(x)} and {_metric_label(y)}",
        direction=_dir_from_sign(float(r)),
        ci=ci,
        p_value=m.get("p_value"),
        n=m.get("nobs"),
        magnitude=m.get("correlation_magnitude"),
        significant=_sig(m.get("p_value")),
        supports_causal=False,
        source_plugin=run.get("tool_name", ""),
        source_query=m.get("method_label", "correlation"),
    )]


def _map_regression(run: Dict[str, Any]) -> List[Claim]:
    """run_multiple_regression -> one claim per predictor coefficient (from
    tables['coef_table']), plus a model-fit claim (from metrics). The intercept
    (term 'const') is skipped."""
    m = run.get("metrics", {}) or {}
    tables = run.get("tables", {}) or {}
    args = run.get("arguments", {}) or {}
    rid = run.get("run_id", "run")
    target = args.get("target_col")
    n = m.get("nobs")
    claims: List[Claim] = []

    for row in tables.get("coef_table", []) or []:
        term = row.get("term")
        if not term or term == "const":
            continue
        coef = row.get("coef")
        if coef is None:
            continue
        lo, hi = row.get("ci_lower"), row.get("ci_upper")
        ci = (float(lo), float(hi)) if lo is not None and hi is not None else None
        # A coefficient predicting a money target is in dollars (per unit / vs base).
        coef_unit = "usd" if _is_money(target) else "ratio"
        claims.append(Claim(
            claim_id=f"{rid}_coef_{_safe_id(term)}",
            kind="regression_coefficient",
            value=float(coef),
            unit=coef_unit,
            entity={"metric": str(target), "predictor": str(term)},
            subject=(f"the adjusted association between {_metric_label(term)} "
                     f"and {_metric_label(target)} (regression coefficient)"),
            direction=_dir_from_sign(float(coef)),
            ci=ci,
            p_value=row.get("p_value"),
            significant=_sig(row.get("p_value")),
            n=n,
            supports_causal=False,
            source_plugin=run.get("tool_name", ""),
            source_query=f"OLS of {target} on {args.get('feature_cols')}",
        ))

    r2 = m.get("r_squared")
    if r2 is not None:
        claims.append(Claim(
            claim_id=f"{rid}_fit",
            kind="model_fit",
            value=float(r2),
            unit="proportion",   # R^2 is share of variance explained -> show as %
            entity={"metric": str(target)},
            subject=f"the variance in {_metric_label(target)} explained by the model (R^2)",
            p_value=m.get("f_p_value"),
            significant=_sig(m.get("f_p_value")),
            n=n,
            supports_causal=False,
            source_plugin=run.get("tool_name", ""),
            source_query=f"OLS of {target} on {args.get('feature_cols')}",
        ))
    return claims


def _map_logistic(run: Dict[str, Any]) -> List[Claim]:
    """run_logistic_regression -> one odds-ratio claim per predictor (from
    tables['coefficients']), plus a model-fit claim. Intercept skipped."""
    m = run.get("metrics", {}) or {}
    tables = run.get("tables", {}) or {}
    args = run.get("arguments", {}) or {}
    rid = run.get("run_id", "run")
    target = args.get("target_col")
    n = m.get("n_obs")
    claims: List[Claim] = []

    for row in tables.get("coefficients", []) or []:
        term = row.get("term")
        if not term or term == "const":
            continue
        odds = row.get("odds_ratio")
        if odds is None:
            continue
        lo, hi = row.get("or_ci_low"), row.get("or_ci_high")
        ci = (float(lo), float(hi)) if lo is not None and hi is not None else None
        # Odds ratio > 1 raises odds, < 1 lowers them, = 1 is no effect.
        direction = _dir_from_sign(float(odds) - 1.0)
        claims.append(Claim(
            claim_id=f"{rid}_or_{_safe_id(term)}",
            kind="odds_ratio",
            value=float(odds),
            unit="ratio",
            entity={"metric": str(target), "predictor": str(term)},
            subject=(f"the odds ratio for {_metric_label(term)} on "
                     f"{_metric_label(target)}"),
            direction=direction,
            ci=ci,
            p_value=row.get("p_value"),
            significant=_sig(row.get("p_value")),
            n=n,
            supports_causal=False,
            source_plugin=run.get("tool_name", ""),
            source_query=f"logistic regression of {target} on {args.get('feature_cols')}",
        ))

    pr2 = m.get("pseudo_r2_mcfadden")
    if pr2 is not None:
        claims.append(Claim(
            claim_id=f"{rid}_fit",
            kind="model_fit",
            value=float(pr2),
            unit="ratio",
            entity={"metric": str(target)},
            subject=f"the McFadden pseudo-R^2 of the {_metric_label(target)} model",
            p_value=m.get("lr_test_p_value"),
            significant=_sig(m.get("lr_test_p_value")),
            n=n,
            supports_causal=False,
            source_plugin=run.get("tool_name", ""),
            source_query=f"logistic regression of {target} on {args.get('feature_cols')}",
        ))
    return claims


# Per-tool dispatch (mirrors StatGuard's own claims_builders dispatch table).
# Extend as DecisionGuard starts requesting more StatGuard tools.
_MAPPERS: Dict[str, Callable[[Dict[str, Any]], List[Claim]]] = {
    "statistical_group_comparison": _map_group_comparison,
    "run_independent_t_test": _map_group_comparison,
    "independent_t_test": _map_group_comparison,
    # Multi-group omnibus (one-way ANOVA): same extract shape as the >2-group path
    # of statistical_group_comparison (top_minus_lowest_mean_difference + eta-sq).
    "run_anova": _map_group_comparison,
    # Standalone nonparametric (Kruskal-Wallis / Mann-Whitney): median-difference
    # keys, now handled by the generalized comparison mapper.
    "nonparametric_group_comparison": _map_group_comparison,
    # Descriptive rate/level per segment -- the core BI "per group" answer.
    "groupby_summary": _map_groupby,
    "run_correlation_test": _map_correlation,
    "run_multiple_regression": _map_regression,
    "run_logistic_regression": _map_logistic,
}


def claims_from_runs(analysis_runs: List[Dict[str, Any]]) -> List[Claim]:
    """Map substantive StatGuard runs to DecisionGuard claims. Pure; no I/O."""
    out: List[Claim] = []
    for run in analysis_runs or []:
        if not _is_substantive(run):
            continue
        mapper = _MAPPERS.get(run.get("tool_name", ""))
        if mapper is None:
            continue          # tool not yet mapped -> skip (no fabrication)
        out.extend(mapper(run))
    return out


def ledger_from_statguard(question: str, df, **kwargs) -> ClaimsLedger:
    """Convenience: live StatGuard run -> ClaimsLedger ready for the narrator."""
    result = run_statguard(question, df, **kwargs)
    return ClaimsLedger(claims_from_runs(result.get("analysis_runs", [])))
