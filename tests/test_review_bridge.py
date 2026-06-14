"""Concurrency tests for the Mode B review bridge (real threads, no Streamlit)."""
import time

from decisionguard.backend.review_bridge import ReviewBridge, start_investigation


def _wait(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_blocks_until_resolve_and_returns_decision():
    bridge = ReviewBridge()
    got = []

    def investigation():
        got.append(bridge.request_review("p1", {"tool_name": "clean_data"}))
        got.append(bridge.request_review("p2", {}))
        return "DONE"

    start_investigation(bridge, investigation)

    assert _wait(lambda: bridge.pending is not None)
    assert bridge.pending["prompt"] == "p1"
    bridge.resolve(True)

    assert _wait(lambda: (bridge.pending or {}).get("prompt") == "p2")
    bridge.resolve(False)

    assert _wait(lambda: bridge.done)
    assert bridge.result == "DONE"
    assert got == [True, False]


def test_pending_cleared_immediately_on_resolve():
    bridge = ReviewBridge()

    def investigation():
        bridge.request_review("only", {})
        # park so the test can observe state between resolve and completion
        time.sleep(0.2)
        return "ok"

    start_investigation(bridge, investigation)
    assert _wait(lambda: bridge.pending is not None)
    bridge.resolve(True)
    # resolve clears pending right away -> UI won't re-render the same card
    assert bridge.pending is None


def test_error_is_captured():
    bridge = ReviewBridge()
    start_investigation(bridge, lambda: (_ for _ in ()).throw(RuntimeError("x")))
    assert _wait(lambda: bridge.done)
    assert isinstance(bridge.error, RuntimeError)
    assert bridge.result is None


def test_trace_accumulates_threadsafe():
    bridge = ReviewBridge()

    def investigation():
        for c in "abc":
            bridge.add_trace(c)
        return 1

    start_investigation(bridge, investigation)
    assert _wait(lambda: bridge.done)
    assert bridge.snapshot_trace() == ["a", "b", "c"]


def test_no_review_runs_straight_through():
    bridge = ReviewBridge()
    start_investigation(bridge, lambda: "ok")
    assert _wait(lambda: bridge.done)
    assert bridge.pending is None
    assert bridge.result == "ok"
