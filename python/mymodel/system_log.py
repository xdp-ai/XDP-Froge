"""Central console logging for XDP-Forge."""

import builtins
import logging
import os
import sys
import traceback
import warnings
from pathlib import Path

_original_print = builtins.print
_PREFIX = "[XDP-SYSTEM] - "
_installed = False


def system_log(message, level="INFO"):
    label = level.upper()
    prefix = _PREFIX
    if label in ("WARNING", "WARN"):
        prefix += "WARNING: "
    elif label in ("ERROR", "CRITICAL"):
        prefix += "ERROR: "
    text = str(message)
    lines = text.splitlines()
    if not lines:
        lines = [""]
    for line in lines:
        _original_print(prefix + line, flush=True)


def _prefixed_print(*values, sep=" ", end="\n", file=None, flush=False):
    target = sys.stdout if file is None else file
    if target not in (sys.stdout, sys.stderr):
        return _original_print(*values, sep=sep, end=end, file=file, flush=flush)
    text = sep.join(str(value) for value in values) + end
    lines = text.splitlines(keepends=True)
    if not lines:
        lines = [""]
    for line in lines:
        _original_print(_PREFIX + line, end="", file=target, flush=flush)


def install():
    global _installed
    if _installed:
        return
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    log_path = Path(__file__).resolve().parents[2] / "build.log"
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for handler in list(root_logger.handlers):
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.FileHandler
        ):
            root_logger.removeHandler(handler)
    if not any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename) == log_path
        for handler in root_logger.handlers
    ):
        root_logger.addHandler(
            logging.FileHandler(log_path, mode="a", encoding="utf-8")
        )

    def log_uncaught_exception(exc_type, exc_value, exc_traceback):
        for line in traceback.format_exception(exc_type, exc_value, exc_traceback):
            for detail in line.rstrip().splitlines():
                system_log(detail, "ERROR")

    def log_warning(message, category, filename, lineno, file=None, line=None):
        logging.getLogger("py.warnings").warning(
            "%s:%s: %s: %s", filename, lineno, category.__name__, message
        )

    sys.excepthook = log_uncaught_exception
    warnings.showwarning = log_warning
    builtins.print = _prefixed_print
    _installed = True
