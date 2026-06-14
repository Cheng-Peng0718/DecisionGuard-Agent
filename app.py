"""
DecisionGuard web UI (Streamlit) -- conversational.

Left sidebar: data source (upload or the bundled demo DuckDB) + dataset overview.
Centre: a chat. Each question streams a typewriter "thinking" trace -- the focused
plan, then StatGuard's own tool selections and reasoning relayed live through the
on_event hook -- followed by the verified bottom line.
Right panel: the latest report preview + downloads.

Mode A: DecisionGuard drives StatGuard autonomously; the UI only talks to
DecisionGuard, which relays StatGuard's trace. Same pipeline as the CLI/carpet.

    streamlit run app.py
"""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from decisionguard.ask import _collaborators
from decisionguard.backend.review_bridge import ReviewBridge, start_investigation
from decisionguard.investigate import investigate
from decisionguard.report import render_report_html
from decisionguard.report.app_styles import (
    APP_CSS, HERO, BRAND, HOW_IT_WORKS)

st.set_page_config(page_title="DecisionGuard", page_icon="\U0001F4CA", layout="wide")
st.markdown(APP_CSS, unsafe_allow_html=True)

_TOOL_NAMES = {
    "groupby_summary": "group summary",
    "statistical_group_comparison": "group comparison",
    "nonparametric_group_comparison": "non-parametric comparison",
    "run_anova": "ANOVA",
    "run_correlation_analysis": "correlation",
    "run_multiple_regression": "regression",
    "run_logistic_regression": "logistic regression",
    "kpi_summary": "KPI summary",
    "inspect_sql_schema": "schema inspection",
    "run_sql_query": "SQL query",
    "materialize_sql_query_result": "materialise SQL result",
}


def _read_upload(uploaded) -> pd.DataFrame:
    name = uploaded.name.lower()
    if name.endswith((".parquet", ".pq")):
        return pd.read_parquet(uploaded)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded)
    if name.endswith(".tsv"):
        return pd.read_csv(uploaded, sep="\t")
    return pd.read_csv(uploaded)


def _column_roles(df: pd.DataFrame):
    n = len(df)
    roles = {"numeric": [], "categorical": [], "datetime": [], "id_like": []}
    high_missing = []
    for c in df.columns:
        s = df[c]
        miss = float(s.isna().mean()) if n else 0.0
        if miss >= 0.2:
            high_missing.append((c, miss))
        nun = int(s.nunique(dropna=True))
        if pd.api.types.is_datetime64_any_dtype(s):
            roles["datetime"].append(c)
        elif "id" == str(c).lower() or str(c).lower().endswith("_id") or (n and nun == n):
            roles["id_like"].append(c)
        elif pd.api.types.is_numeric_dtype(s):
            roles["numeric"].append(c)
        elif nun <= max(20, int(n * 0.5)):
            roles["categorical"].append(c)
        else:
            roles["id_like"].append(c)
    return n, roles, high_missing


def _humanize_event(ev: dict) -> str:
    """Trace event -> one markdown block for the thinking panel."""
    stage = ev.get("stage")
    if stage == "diagnose":
        n = ev.get("n_issues", 0)
        sev = ev.get("severity", {}) or {}
        if not n:
            return "**Data quality check** \u2014 no issues found; proceeding on clean data."
        issues = ev.get("issues", []) or []
        head = (f"**Data quality check** \u2014 {n} issue{'s' if n != 1 else ''} "
                f"({sev.get('high', 0)} high, {sev.get('medium', 0)} medium, "
                f"{sev.get('low', 0)} low):")
        shown = issues[:4]
        bullets = "\n".join(
            f"- `{i.get('column')}`: {str(i.get('issue','')).replace('_', ' ')}"
            for i in shown)
        if n > len(shown):
            bullets += f"\n- \u2026and {n - len(shown)} more"
        return head + "\n\n" + bullets
    if stage == "expand":
        qs = ev.get("questions", [])
        head = (f"**Understanding the question** \u2014 broke it into {len(qs)} focused "
                f"{'analysis' if len(qs) == 1 else 'analyses'}:")
        bullets = "\n".join(f"- {q}" for q in qs)
        return head + "\n\n" + bullets
    if stage == "analyze":
        return f"**Analyzing:** _{ev.get('question','')}_"
    if stage == "sg":
        if ev.get("type") == "tool":
            tool = _TOOL_NAMES.get(ev.get("tool"), ev.get("tool", "a tool"))
            why = ev.get("reasoning")
            line = f"\u21b3 StatGuard selected **{tool}**"
            return line + (f" \u2014 {why}" if why else "")
        if ev.get("type") == "final":
            return "\u21b3 StatGuard composing its answer\u2026"
    if stage == "ran":
        tools = [_TOOL_NAMES.get(t, t) for t in ev.get("tools", [])]
        tools_str = ", ".join(tools) if tools else "\u2014"
        return f"\u2713 ran: {tools_str}"
    if stage == "aggregate":
        n = ev.get("n_claims", 0)
        dropped = ev.get("dropped") or []
        tail = "" if not dropped else f"; {len(dropped)} unverifiable segment(s) dropped"
        return f"**Verified {n} claim{'s' if n != 1 else ''}** and composing the report{tail}."
    return ""


def _typewriter(text: str, chunk: int = 4, delay: float = 0.01):
    for i in range(0, len(text), chunk):
        yield text[i:i + chunk]
        time.sleep(delay)


def _bottom_line(inv) -> str:
    """First verified fact = the bottom line, for the chat reply."""
    for seg in (inv.draft.segments if inv.draft else []):
        if seg.type == "fact":
            return seg.text
    return "No verified findings were produced for this question."


def _store_report(prompt, inv):
    cur_df = st.session_state.get("_df")
    html = render_report_html(
        prompt, inv.draft, inv.ledger,
        {"dataset": st.session_state.get("_source_name"),
         "rows": len(cur_df) if cur_df is not None else 0})
    st.session_state.setdefault("reports", []).append({
        "html": html, "md": inv.markdown,
        "n_claims": inv.n_claims, "question": prompt})


def _begin_mode_b(prompt, cur_df, demo):
    """Spawn the investigation in a background thread so the run can PAUSE for
    approval (StatGuard's blocking on_review can't run in the Streamlit script)."""
    expand_fn, generate_fn, run_fn = _collaborators(demo)
    bridge = ReviewBridge()

    def target():
        return investigate(
            prompt, cur_df, expand_fn=expand_fn, generate_fn=generate_fn,
            run_fn=run_fn,
            on_review=bridge.request_review,
            on_trace=lambda ev: bridge.add_trace(_humanize_event(ev)))

    start_investigation(bridge, target)
    st.session_state["mb_bridge"] = bridge
    st.session_state["mb_prompt"] = prompt
    st.rerun()


def _render_mode_b_inflight(bridge):
    """Render the in-flight Mode B investigation: poll the background thread,
    show an Approve/Reject card when it pauses, finalize when it finishes."""
    prompt = st.session_state.get("mb_prompt", "")
    with st.chat_message("assistant"):
        with st.spinner("Working through it\u2026"):
            while not bridge.done and bridge.pending is None:
                time.sleep(0.05)

        trace = bridge.snapshot_trace()
        if trace:
            with st.expander("Thinking", expanded=True):
                st.markdown("\n\n".join(trace))

        pending = bridge.pending
        if pending is not None:
            st.warning(pending["prompt"])
            c1, c2 = st.columns(2)
            if c1.button("Approve", key="mb_approve", use_container_width=True):
                bridge.resolve(True)
                st.rerun()
            if c2.button("Reject", key="mb_reject", use_container_width=True):
                bridge.resolve(False)
                st.rerun()
            st.stop()   # wait for the click

        # finished
        if bridge.error is not None:
            answer = f"Something went wrong: {bridge.error}"
            st.error(answer)
        else:
            inv = bridge.result
            answer = _bottom_line(inv)
            st.markdown(answer)
            _store_report(prompt, inv)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "thinking": trace})

    del st.session_state["mb_bridge"]
    st.session_state.pop("mb_prompt", None)
    st.rerun()


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(BRAND, unsafe_allow_html=True)
    st.divider()

    st.header("Data import")
    source = st.radio("Data source", ["Upload file", "Demo DuckDB"],
                      horizontal=True, label_visibility="collapsed")
    df = None
    source_name = None
    if source == "Upload file":
        uploaded = st.file_uploader("Upload data",
                                    type=["csv", "tsv", "parquet", "xlsx", "xls"])
        if uploaded is not None:
            try:
                df = _read_upload(uploaded)
                source_name = uploaded.name
                st.success(f"\u2705 {uploaded.name} \u2014 {len(df):,} rows")
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not read that file: {e}")
    else:
        try:
            from decisionguard.data.duckdb_source import DEMO_DB, list_tables, load_table
            tables = list_tables(DEMO_DB)
            default = tables.index("customer_360") if "customer_360" in tables else 0
            table = st.selectbox("Table", tables, index=default,
                                 help="Read-only SELECT from the bundled e-commerce DuckDB.")
            df = load_table(DEMO_DB, table)
            source_name = f"ecommerce_demo.duckdb \u00b7 {table}"
            st.success(f"\u2705 {table} \u2014 {len(df):,} rows (read-only from DuckDB)")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the demo DuckDB: {e}")

    if df is not None:
        n, roles, high_missing = _column_roles(df)
        st.divider()
        st.subheader("Dataset overview")
        c1, c2 = st.columns(2)
        c1.metric("Rows", f"{n:,}")
        c2.metric("Columns", len(df.columns))
        c3, c4 = st.columns(2)
        c3.metric("Numeric", len(roles["numeric"]))
        c4.metric("Categorical", len(roles["categorical"]))
        if high_missing:
            st.warning("High-missing: " + ", ".join(
                f"{name} ({rate:.0%})" for name, rate in high_missing[:6]))
        with st.expander("Column roles inferred from the data"):
            for label, key in [("Numeric", "numeric"), ("Categorical", "categorical"),
                               ("Datetime", "datetime"), ("ID-like", "id_like")]:
                st.markdown(f"**{label}**")
                st.write(roles[key] or "None detected")

    st.divider()
    demo = st.checkbox("Demo mode (offline, no LLM)", value=False,
                       help="Run with a deterministic stand-in instead of the models.")
    review_mode = st.toggle(
        "Pause for approval on risky cleaning", value=False,
        help="When StatGuard proposes a destructive data-cleaning step (e.g. "
             "dropping many rows), pause and ask you to approve before it runs.")
    with st.expander("How it works", expanded=False):
        st.markdown(HOW_IT_WORKS, unsafe_allow_html=True)

# stash df for the chat handler
st.session_state["_df"] = df
st.session_state["_source_name"] = source_name

# ----------------------------------------------------------------------------
# Header + two-column body (chat | report)
# ----------------------------------------------------------------------------
st.markdown(HERO, unsafe_allow_html=True)
if "messages" not in st.session_state:
    st.session_state.messages = []

chat_col, report_col = st.columns([1.15, 1], gap="large")

with chat_col:
    # history
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            if m["role"] == "assistant" and m.get("thinking"):
                with st.expander("Thinking", expanded=False):
                    st.markdown("\n\n".join(m["thinking"]))
            st.markdown(m["content"])

    mb_bridge = st.session_state.get("mb_bridge")
    if mb_bridge is not None:
        # an approval-gated (Mode B) investigation is running across reruns
        _render_mode_b_inflight(mb_bridge)

    elif (prompt := st.chat_input("Ask a question about your data\u2026")):
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        cur_df = st.session_state.get("_df")
        if cur_df is None:
            with st.chat_message("assistant"):
                msg = "Add a dataset in the sidebar first \u2014 upload a file or pick the demo DuckDB."
                st.markdown(msg)
            st.session_state.messages.append({"role": "assistant", "content": msg, "thinking": []})
        elif review_mode:
            # Mode B: run in a background thread so it can pause for approval.
            _begin_mode_b(prompt, cur_df, demo)
        else:
            expand_fn, generate_fn, run_fn = _collaborators(demo)
            trace_lines: list[str] = []

            def _collect(ev):
                line = _humanize_event(ev)
                if line:
                    trace_lines.append(line)

            with st.chat_message("assistant"):
                think_box = st.expander("Thinking", expanded=True)
                with st.spinner("Working through it\u2026"):
                    try:
                        inv = investigate(prompt, cur_df, expand_fn=expand_fn,
                                          generate_fn=generate_fn, run_fn=run_fn,
                                          on_trace=_collect)
                        err = None
                    except Exception as e:  # noqa: BLE001
                        err = str(e)

                if err:
                    st.error(f"Something went wrong: {err}")
                    st.session_state.messages.append(
                        {"role": "assistant", "content": f"Something went wrong: {err}",
                         "thinking": trace_lines})
                else:
                    with think_box:
                        st.write_stream(_typewriter("\n\n".join(trace_lines)))
                    answer = _bottom_line(inv)
                    st.write_stream(_typewriter(answer, chunk=3, delay=0.012))

                    html = render_report_html(
                        prompt, inv.draft, inv.ledger,
                        {"dataset": st.session_state.get("_source_name"), "rows": len(cur_df)})
                    st.session_state.setdefault("reports", []).append({
                        "html": html, "md": inv.markdown,
                        "n_claims": inv.n_claims, "question": prompt})
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "thinking": trace_lines})

with report_col:
    st.markdown('<div class="dg-panel-label">Reports</div>', unsafe_allow_html=True)
    reports = st.session_state.get("reports", [])
    if not reports:
        st.markdown(
            "<div class='dg-empty'>Ask a question and your verified report "
            "will appear here \u2014 every figure traced to its statistical source.</div>",
            unsafe_allow_html=True)
    else:
        # newest first; only the newest is expanded so the page stays short
        for i, rep in enumerate(reversed(reports)):
            idx = len(reports) - i                      # 1-based, stable per report
            q = rep["question"]
            label = f"#{idx} \u00b7 " + (q if len(q) <= 70 else q[:69] + "\u2026")
            with st.expander(label, expanded=(i == 0)):
                st.caption(f"**{rep['n_claims']}** verified claims")
                components.html(rep["html"], height=620, scrolling=True)
                d1, d2 = st.columns(2)
                d1.download_button("Download HTML", rep["html"],
                                   file_name=f"report_{idx}.html", mime="text/html",
                                   use_container_width=True, key=f"dl_html_{idx}")
                d2.download_button("Download markdown", rep["md"],
                                   file_name=f"report_{idx}.md", mime="text/markdown",
                                   use_container_width=True, key=f"dl_md_{idx}")
