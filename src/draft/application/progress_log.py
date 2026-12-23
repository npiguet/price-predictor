"""The timestamped lines the draft commands print, and how a duration reads in one."""

from __future__ import annotations

from datetime import datetime

__all__ = ["format_duration", "log"]


def log(message: str) -> None:
    """Print ``[YYYY-MM-DD HH:MM:SS] message``, flushed, so a redirected run can be followed."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def format_duration(seconds: float) -> str:
    """``42s``, ``4m12s`` or ``1h03m``."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"
