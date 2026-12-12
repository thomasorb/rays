"""
Minimal debug logging hook.

Tracing code calls :func:`log`. Nothing is printed unless debugging is
enabled with :func:`set_debug`. A front end can redirect messages with
:func:`set_logger` (the editor sends them to its console).

Disabled logging costs a single boolean test, which matters because
:func:`log` is called inside the tracing loop.
"""

from __future__ import annotations

import sys

_callback = None
_debug = False


def set_logger(callback):
    """Send log messages to ``callback(message: str)`` instead of stdout."""
    global _callback
    _callback = callback


def set_debug(enabled: bool = True):
    """Enable or disable debug messages."""
    global _debug
    _debug = bool(enabled)


def is_debug() -> bool:
    return _debug


def log(*args):
    """Log a message made of ``args`` joined by spaces, prefixed by the caller's module."""
    if not _debug:
        return
    caller = sys._getframe(1).f_globals.get("__name__", "unknown")
    message = f"[{caller}] " + " ".join(str(arg) for arg in args)
    if _callback is None:
        print(message)
        return
    try:
        _callback(message)
    except Exception:
        print(message)
