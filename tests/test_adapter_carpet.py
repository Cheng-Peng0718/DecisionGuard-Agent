"""Layer-1 adapter carpet, as a guarded unit test.

Skips automatically if StatGuard (`core`) is not importable, so the rest of the
suite still runs in a DG-only environment. When StatGuard IS present, it asserts
that every mapped probe yields gate-clean, non-empty claims on REAL plugin output.
"""

import pytest

pytest.importorskip("core", reason="StatGuard not importable in this env")

from carpet.adapter_carpet import PROBES, _evaluate  # noqa: E402


def test_mapped_probes_are_gate_clean_and_nonempty():
    for label, tool, df, args in PROBES:
        res = _evaluate(label, tool, df, args)
        if not res.mapped:
            continue
        assert res.status in ("ok", "warning"), f"{label}: status={res.status}"
        assert res.n_claims > 0, f"{label}: produced 0 claims"
        assert res.gate_clean is True, f"{label}: not gate-clean / dropped={res.dropped}"


def test_group_comparison_carries_magnitude_on_real_output():
    label, tool, df, args = PROBES[0]  # 2-group comparison
    res = _evaluate(label, tool, df, args)
    assert res.fields["magnitude"] >= 1   # effect-size claim carries the word
    assert res.fields["significant"] >= 1
