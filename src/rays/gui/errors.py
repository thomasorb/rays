"""
Error reporting of the editor: nothing is swallowed.

* :func:`install` enables :mod:`faulthandler` (a segfault prints the Python
  stack of every thread on stderr) and replaces :data:`sys.excepthook`, so
  that an exception escaping a Qt slot prints its traceback on the terminal
  (stderr) and in the editor's console instead of aborting the program
  (PyQt6 calls ``qFatal()`` on unhandled exceptions with the default hook).
* :func:`report` does the same for an exception the editor catches itself
  (invalid parameters...), before it shows its error dialog.
"""

from __future__ import annotations

import faulthandler
import sys
import traceback

#: ``callback(text)`` writing to the editor's console, or None.
_console = None


def set_console(callback):
    """Also send tracebacks to ``callback(text)`` (None: terminal only)."""
    global _console
    _console = callback


def _terminal():
    # sys.__stderr__: the real terminal, even inside redirect_stderr().
    return sys.__stderr__ if sys.__stderr__ is not None else sys.stderr


def _emit(text: str):
    stream = _terminal()
    if stream is not None:
        stream.write(text if text.endswith("\n") else text + "\n")
        stream.flush()
    if _console is not None:
        try:
            _console(text)
        except Exception:  # the console itself is gone: terminal only
            pass


def format_exception(exc: BaseException) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def report(exc: BaseException, context: str | None = None):
    """Print the traceback of ``exc`` on the terminal and in the console."""
    header = f"ERROR ({context})\n" if context else "ERROR\n"
    _emit(header + format_exception(exc))


def _excepthook(exc_type, exc, tb):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    _emit("Unhandled exception\n" + "".join(traceback.format_exception(exc_type, exc, tb)))


def install():
    """Enable faulthandler and the traceback-printing exception hook."""
    stream = _terminal()
    if stream is not None and not faulthandler.is_enabled():
        try:
            faulthandler.enable(file=stream, all_threads=True)
        except (ValueError, OSError):  # stderr without a file descriptor
            pass
    sys.excepthook = _excepthook


class Tee:
    """File-like object writing to several streams (terminal and a buffer)."""

    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()
