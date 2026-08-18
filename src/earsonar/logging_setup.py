"""Logging.

Two sinks with different jobs: a rotating human-readable log, and decisions.jsonl,
a structured record of every state transition and switch attempt. The latter is the
threshold-tuning dataset and the source of regression fixtures, so it is written
even when the text log is quiet.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from typing import Any

from . import paths

_FORMAT = "%(asctime)s %(levelname)-7s %(name)-28s %(message)s"


def setup(level: str = "INFO", *, console: bool = True) -> None:
    paths.ensure_dirs()
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    file_handler = RotatingFileHandler(
        paths.log_file(), maxBytes=2 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(file_handler)

    if console:
        stream = logging.StreamHandler(sys.stderr)
        stream.setLevel(getattr(logging, level.upper(), logging.INFO))
        stream.setFormatter(logging.Formatter("%(levelname)-7s %(message)s"))
        root.addHandler(stream)

    # mediapipe/absl are chatty at import and during inference.
    for noisy in ("absl", "mediapipe", "httpx", "httpcore", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def record_decision(event: str, **fields: Any) -> None:
    """Append one structured event to decisions.jsonl. Never raises."""
    row = {"t": time.time(), "iso": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **fields}
    try:
        paths.logs_dir().mkdir(parents=True, exist_ok=True)
        with paths.decisions_file().open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
    except OSError:
        logging.getLogger(__name__).debug("could not append to decisions.jsonl", exc_info=True)
