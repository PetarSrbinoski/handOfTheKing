"""Spread a camera-sized pixel delta over a few display-sized updates."""

from __future__ import annotations

import time
from collections.abc import Callable
from threading import Event, Lock, Thread


class CursorMotion:
    _INTERVAL = 0.008
    _SLICES = 4

    def __init__(self, send: Callable[[int, int], None]) -> None:
        self._send = send
        self._lock = Lock()
        self._wake = Event()
        self._thread: Thread | None = None
        self._error: Exception | None = None
        self._closed = False
        self._pending = (0, 0)
        self._remaining = 0
        self._due = 0.0

    def move(self, dx: int, dy: int) -> bool:
        with self._lock:
            if self._closed or self._error is not None:
                return False
            x, y = self._pending[0] + dx, self._pending[1] + dy
            self._pending = (x, y)
            # Small movements already fit in a tiny update; don't delay a pixel.
            self._remaining = min(self._SLICES, max(abs(x), abs(y)))
            if not self._remaining:
                return False
            now = self._due = time.monotonic()
            try:
                self._send_due(now)
            except Exception:
                self._pending = (0, 0)
                self._remaining = 0
                raise
            if self._remaining:
                if self._thread is None:
                    self._thread = Thread(target=self._run, name="gesture-cursor", daemon=True)
                    self._thread.start()
                self._wake.set()
            return True

    def _send_due(self, now: float) -> None:
        # Coalesce missed slices after a stall rather than replaying a backlog.
        slices = min(self._remaining, 1 + int((now - self._due) / self._INTERVAL))
        x, y = self._pending
        dx, dy = (round(x * slices / self._remaining), round(y * slices / self._remaining))
        self._send(dx, dy)
        self._pending = (x - dx, y - dy)
        self._remaining -= slices
        self._due += slices * self._INTERVAL

    def cancel(self) -> None:
        with self._lock:
            self._pending = (0, 0)
            self._remaining = 0

    def check(self) -> None:
        with self._lock:
            error, self._error = self._error, None
        if error is not None:
            raise RuntimeError("cursor update failed") from error

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._wake.set()
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        while True:
            self._wake.wait()
            with self._lock:
                if self._closed:
                    return
                if not self._remaining:
                    self._wake.clear()
                    continue
                now = time.monotonic()
                wait = self._due - now
                if wait <= 0:
                    try:
                        self._send_due(now)
                    except Exception as exc:
                        self._pending = (0, 0)
                        self._remaining = 0
                        self._error = exc
                    continue
            time.sleep(wait)  # Windows Python uses a high-resolution waitable timer.
