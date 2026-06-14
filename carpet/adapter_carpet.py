"""Layer 1 -- DecisionGuard adapter carpet (deterministic, no LLM, ~$0).

For every SG plugin DecisionGuard maps, this runs the REAL plugin headless (no
gpt-4o supervisor), assembles the real analysis_run via StatGuard's own builder,
pushes it through the DG mapper -> claims -> gates, and reports:

  * did the plugin run, and was it mapped to claims?
  * which interpretive fields landed (magnitude / significant / ci / p_value)?
  * do the resulting claims narrate gate-clean (no fabrication, no dropped segments)?

It also enumerates the FULL plugin registry and marks every plugin mapped vs
unmapped, so the coverage gaps (e.g. groupby_summary, run_anova) are explicit.

Faithful to runtime because it uses StatGuard's _normalize_plugin_payload +
build_analysis_run_from_observation -- the same code the graph's execute path
uses -- so a shape mismatch between an assumed fixture and the real plugin output
would show up here.

Run (needs StatGuard importable in the same env):
    python -m carpet.adapter_carpet --out adapter_carpet.md
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from decisionguard.backend.statguard_adapter import _MAPPERS, claims_from_runs
from decisionguard.claims.ledger import ClaimsLedger
from decisionguard.narrative.pipeline import answer_ad_hoc_question
from decisionguard.narrative.template_narrator import template_narrator


def _require_statguard():
    try:
        from core.analysis_runs import build_analysis_run_from_observation
        from core.analysis_tool_plugins.execution import _normalize_plugin_payload
        from core.analysis_tool_plugins.registry import get_plugin, list_plugins
        return build_analysis_run_from_observation, _normalize_plugin_payload, get_plugin, list_plugins
    except Exception as exc:  # pragma: no cover
        sys.stderr.write(
            "ERROR: StatGuard (`core`) is not importable. Run this in the venv where "
            "StatGuard is installed (pip install -e on the StatGuard repo).\n"
            f"  ({exc})\n"
        )
        raise SystemExit(2)


# --------------------------------------------------------------------------
# Fixtures + headless plugin execution
# --------------------------------------------------------------------------
def _fixture(groups: int = 2, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 600
    names = (["Clinic 7", "Clinic 3"] if groups == 2
             else ["Clinic 2", "Clinic 4", "Clinic 5", "Clinic 9"][:groups])
    clinic = rng.choice(names, size=n)
    wait = np.clip(rng.normal(np.where(clinic == names[0], 42, 33), 9), 3, None).round(1)
    satisfaction = np.clip(rng.normal(4.3, 0.5, n), 1, 5).round(2)
    readmit = (rng.random(n) < np.where(clinic == names[0], 0.16, 0.10)).astype(int)
    return pd.DataFrame({"clinic": clinic, "wait_minutes": wait,
                         "satisfaction": satisfaction, "readmit_30d": readmit})


class _Ctx:
    """Minimal plugin context (load_df / get_arg / arguments).

    Also materializes the df to a parquet and registers it as the active data
    version, so plugins that read the version file directly (groupby_summary)
    work headless too.
    """
    def __init__(self, df: pd.DataFrame, arguments: Dict[str, Any]):
        self._df = df
        self.arguments = arguments
        self.active_data_version_id = "raw_v1"
        import tempfile, os
        path = os.path.join(tempfile.mkdtemp(), "raw_v1.parquet")
        df.to_parquet(path)
        self.data_versions = [{"version_id": "raw_v1", "path": path}]

    def load_df(self):
        return self._df

    def get_arg(self, name, default=None):
        return self.arguments.get(name, default)


def _real_run(tool_name: str, df: pd.DataFrame, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Run the plugin headless and assemble the REAL analysis_run dict."""
    build_run, normalize, get_plugin, _ = _require_statguard()
    plugin = get_plugin(tool_name)
    if plugin is None:
        raise KeyError(f"plugin {tool_name!r} not in registry")
    raw = plugin.run(_Ctx(df, arguments))
    norm = normalize(raw)
    return build_run(
        tool_name=tool_name, action_id="a1", arguments=arguments,
        data_version_id="raw_v1", status=norm.get("status"),
        success=norm.get("success"), message=norm.get("message"),
        payload=norm.get("payload", {}), artifacts=norm.get("artifacts", []),
        observation_id="o1",
    )


# Probes: (label, tool_name, builds-df, arguments)
PROBES = [
    ("group comparison (2 groups)", "statistical_group_comparison", _fixture(2),
     {"target_col": "wait_minutes", "group_col": "clinic"}),
    ("group comparison (4 groups / ANOVA)", "statistical_group_comparison", _fixture(4),
     {"target_col": "wait_minutes", "group_col": "clinic"}),
    ("correlation", "run_correlation_test", _fixture(2),
     {"x_col": "satisfaction", "y_col": "wait_minutes"}),
    ("multiple regression", "run_multiple_regression", _fixture(2),
     {"target_col": "readmit_30d", "feature_cols": ["wait_minutes", "satisfaction", "clinic"]}),
    ("logistic regression", "run_logistic_regression", _fixture(2),
     {"target_col": "readmit_30d", "feature_cols": ["wait_minutes", "satisfaction"]}),
    # multi-group omnibus + nonparametric (now mapped):
    ("one-way ANOVA (4 groups)", "run_anova", _fixture(4),
     {"target_col": "wait_minutes", "group_col": "clinic"}),
    ("nonparametric (Kruskal-Wallis, 4 groups)", "nonparametric_group_comparison", _fixture(4),
     {"target_col": "wait_minutes", "group_col": "clinic"}),
    # proportion / level per group (now mapped):
    ("groupby summary (proportion)", "groupby_summary", _fixture(2),
     {"group_cols": ["clinic"], "value_col": "readmit_30d", "agg_funcs": ["mean", "count"]}),
]


# --------------------------------------------------------------------------
# Per-probe evaluation
# --------------------------------------------------------------------------
@dataclass
class ProbeResult:
    label: str
    tool: str
    mapped: bool
    status: str
    n_claims: int
    fields: Dict[str, int] = field(default_factory=dict)
    gate_clean: Optional[bool] = None
    dropped: int = 0
    notes: List[str] = field(default_factory=list)


def _evaluate(label: str, tool: str, df: pd.DataFrame, args: Dict[str, Any]) -> ProbeResult:
    mapped = tool in _MAPPERS
    try:
        run = _real_run(tool, df, args)
    except Exception as exc:
        return ProbeResult(label, tool, mapped, "RUN_ERROR", 0, notes=[str(exc)])

    status = run.get("status", "?")
    claims = claims_from_runs([run])
    fields = {k: 0 for k in ("value", "ci", "p_value", "magnitude", "significant")}
    for c in claims:
        if c.value is not None:
            fields["value"] += 1
        if c.ci is not None:
            fields["ci"] += 1
        if c.p_value is not None:
            fields["p_value"] += 1
        if c.magnitude:
            fields["magnitude"] += 1
        if c.significant is not None:
            fields["significant"] += 1

    gate_clean: Optional[bool] = None
    dropped = 0
    notes: List[str] = []
    if claims:
        res = answer_ad_hoc_question("probe", ClaimsLedger(claims), template_narrator)
        rejects = [f for f in res.findings if getattr(f, "severity", "") == "reject"]
        dropped = len(res.dropped_segments)
        gate_clean = not rejects and not dropped
    elif mapped:
        notes.append("MAPPED but produced 0 claims -- mapper/shape mismatch?")
    else:
        notes.append("unmapped: DG filters this plugin (no claims by design)")

    return ProbeResult(label, tool, mapped, status, len(claims), fields, gate_clean, dropped, notes)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def write_markdown(probes: List[ProbeResult], coverage: Dict[str, List[str]], path: str) -> None:
    L: List[str] = ["# DecisionGuard adapter carpet (Layer 1)", ""]
    L.append(f"Deterministic, no LLM. Mapped plugins: **{len(coverage['mapped'])}** | "
             f"unmapped: **{len(coverage['unmapped'])}** of {len(coverage['mapped']) + len(coverage['unmapped'])}.")
    L.append("")
    L.append("## Probe results (real plugin output -> DG mapper -> gates)")
    L.append("")
    L.append("| probe | tool | mapped | status | claims | magnitude | significant | ci | gate-clean | dropped |")
    L.append("|-------|------|--------|--------|--------|-----------|-------------|----|-----------|---------|")
    for p in probes:
        f = p.fields
        gc = "-" if p.gate_clean is None else ("yes" if p.gate_clean else "**NO**")
        L.append(f"| {p.label} | `{p.tool}` | {'yes' if p.mapped else 'no'} | {p.status} | "
                 f"{p.n_claims} | {f.get('magnitude',0)} | {f.get('significant',0)} | "
                 f"{f.get('ci',0)} | {gc} | {p.dropped} |")
    L.append("")
    for p in probes:
        if p.notes:
            for n in p.notes:
                L.append(f"- `{p.tool}`: {n}")
    L.append("")
    L.append("## Full registry coverage")
    L.append("")
    L.append(f"**Mapped ({len(coverage['mapped'])}):** " + ", ".join(f"`{t}`" for t in coverage["mapped"]))
    L.append("")
    L.append(f"**Unmapped ({len(coverage['unmapped'])}):** " + ", ".join(f"`{t}`" for t in coverage["unmapped"]))
    L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DecisionGuard adapter carpet (Layer 1)")
    ap.add_argument("--out", default="adapter_carpet.md")
    args = ap.parse_args(argv)

    _, _, _, list_plugins = _require_statguard()
    all_tools = sorted(list_plugins().keys())
    coverage = {
        "mapped": [t for t in all_tools if t in _MAPPERS],
        "unmapped": [t for t in all_tools if t not in _MAPPERS],
    }

    probes = [_evaluate(label, tool, df, a) for (label, tool, df, a) in PROBES]
    write_markdown(probes, coverage, args.out)

    fails = [p for p in probes if p.gate_clean is False
             or (p.mapped and p.n_claims == 0) or p.status == "RUN_ERROR"]
    print(f"probes: {len(probes)} | mapped tools: {len(coverage['mapped'])} | "
          f"unmapped: {len(coverage['unmapped'])} | problems: {len(fails)}")
    for p in fails:
        print(f"  PROBLEM: {p.label} ({p.tool}) status={p.status} claims={p.n_claims} "
              f"gate_clean={p.gate_clean}")
    print(f"wrote {args.out}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
