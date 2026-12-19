"""Lightweight, dependency-free terminal and log progress bars (stderr only)."""

from __future__ import annotations

import os
import sys
import time
from typing import TextIO


def _format_eta(seconds: float) -> str:
    if seconds < 0 or seconds > 86400 * 7:
        return "--"
    secs = int(round(seconds))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m{rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h{mins:02d}m"


class ProgressBar:
    """Throttled progress indicator writing exclusively to stderr.

    In interactive TTYs it updates a single line in place; in non-TTY streams
    (pipes/log files) it emits throttled newline summaries so logs stay readable.
    """

    def __init__(
        self,
        label: str,
        *,
        total: int | None = None,
        unit: str = "rec",
        enabled: bool | None = None,
        stream: TextIO | None = None,
        bar_width: int = 20,
    ) -> None:
        self.label = label
        self.total = total if (total is not None and total > 0) else None
        self.unit = unit
        self.stream = stream if stream is not None else sys.stderr
        self.bar_width = bar_width
        if enabled is None:
            self.enabled = os.environ.get("DATAUTIL_NO_PROGRESS", "") not in {"1", "true", "yes"}
        else:
            self.enabled = enabled
        self._is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._min_interval = 0.2 if self._is_tty else 2.5
        self._start = time.perf_counter()
        self._last_draw = 0.0
        self.count = 0
        self._closed = False

    def update(self, n: int = 1, *, note: str = "") -> None:
        if not self.enabled or self._closed:
            self.count += n
            return
        self.count += n
        now = time.perf_counter()
        if (now - self._last_draw) >= self._min_interval or (
            self.total is not None and self.count >= self.total
        ):
            self._draw(now, note=note, final=False)

    def _draw(self, now: float, *, note: str = "", final: bool = False) -> None:
        elapsed = max(1e-6, now - self._start)
        rate = self.count / elapsed
        suffix = f" | {note}" if note else ""
        if self.total is not None:
            frac = min(1.0, self.count / self.total)
            filled = int(frac * self.bar_width + 0.5)
            bar = "#" * filled + "." * (self.bar_width - filled)
            eta = _format_eta((self.total - self.count) / max(rate, 1e-6))
            line = (
                f"[{self.label}] [{bar}] {frac:5.1%} "
                f"({self.count:,}/{self.total:,}) | {rate:,.0f} {self.unit}/s | ETA {eta}{suffix}"
            )
        else:
            line = (
                f"[{self.label}] {self.count:,} {self.unit} | "
                f"{rate:,.0f} {self.unit}/s | {elapsed:.1f}s{suffix}"
            )
        if self._is_tty:
            end = "\n" if final else "\r"
            self.stream.write(f"\r{line:<96}{end}")
        else:
            self.stream.write(line + "\n")
        self.stream.flush()
        self._last_draw = now

    def close(self, *, note: str = "") -> None:
        if self._closed:
            return
        self._closed = True
        if not self.enabled:
            return
        self._draw(time.perf_counter(), note=note, final=True)

    def __enter__(self) -> "ProgressBar":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
