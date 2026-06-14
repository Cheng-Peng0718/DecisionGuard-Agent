"""Thread bridge for Mode B human-in-the-loop in Streamlit.

A Streamlit script runs top-to-bottom and cannot block mid-script waiting for a
button click -- but StatGuard's review callback IS a blocking call. We bridge
the two: the investigation runs in a background thread whose on_review blocks on
this object until the Streamlit main thread (on a button click) calls resolve().

The bridge touches no Streamlit APIs, so it is fully unit-testable with real
threads and carries no `st` dependency.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional


class ReviewBridge:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._pending: Optional[Dict[str, Any]] = None
        self._decision: Optional[bool] = None
        self.trace: List[str] = []
        self.result: Any = None
        self.error: Optional[BaseException] = None
        self.done: bool = False

    # ---- worker-thread side -------------------------------------------------
    def request_review(self, prompt: str, review: Dict[str, Any]) -> bool:
        """Publish a pending review and block until the UI resolves it.

        Called from the investigation thread (StatGuard's on_review). The human
        takes seconds to click, so by the time resolve() fires this thread is
        long past .clear() and parked in .wait().
        """
        with self._lock:
            self._pending = {"prompt": prompt, "review": review}
        self._event.clear()
        self._event.wait()
        with self._lock:
            decision = self._decision
            self._decision = None
        return bool(decision)

    def add_trace(self, line: str) -> None:
        if not line:
            return
        with self._lock:
            self.trace.append(line)

    def run(self, target: Callable[[], Any]) -> None:
        """Run the investigation, capturing result/error and marking done."""
        try:
            self.result = target()
        except BaseException as e:   # noqa: BLE001 - surface any failure to the UI
            self.error = e
        finally:
            self.done = True

    # ---- main-thread (UI) side ---------------------------------------------
    @property
    def pending(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._pending

    def snapshot_trace(self) -> List[str]:
        with self._lock:
            return list(self.trace)

    def resolve(self, approved: bool) -> None:
        """Called from the Streamlit main thread on an Approve/Reject click."""
        with self._lock:
            self._decision = bool(approved)
            self._pending = None    # clear now so the UI won't re-render this one
        self._event.set()


def start_investigation(bridge: ReviewBridge, target: Callable[[], Any]) -> threading.Thread:
    """Spawn `target` (a zero-arg callable, typically a lambda wrapping
    investigate(...)) in a daemon thread bound to `bridge`."""
    t = threading.Thread(target=bridge.run, args=(target,), daemon=True)
    t.start()
    return t
