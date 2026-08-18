"""Filesystem layout.

User data lives outside the repo so it survives `git clean` and keeps .gitignore trivial.
Everything is routed through EARSONAR_HOME, which lets tests isolate with
`monkeypatch.setenv("EARSONAR_HOME", tmp_path)`.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_HOME = "EARSONAR_HOME"


def home() -> Path:
    """Root of user data. %LOCALAPPDATA%\\earsonar unless overridden."""
    override = os.environ.get(ENV_HOME)
    if override:
        return Path(override)
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return Path(local) / "earsonar"
    return Path.home() / ".earsonar"


def config_file() -> Path:
    return home() / "config.toml"


def models_dir() -> Path:
    return home() / "models"


def model_file() -> Path:
    return models_dir() / "ear_clf.joblib"


def data_dir() -> Path:
    return home() / "data"


def sessions_dir() -> Path:
    return data_dir() / "sessions"


def logs_dir() -> Path:
    return home() / "logs"


def log_file() -> Path:
    return logs_dir() / "earsonar.log"


def decisions_file() -> Path:
    """Structured JSONL of every state transition and switch attempt.

    Doubles as the threshold-tuning dataset and a source of regression fixtures.
    """
    return logs_dir() / "decisions.jsonl"


def assets_dir() -> Path:
    """Repo-bundled assets (face landmarker model, tray icons)."""
    return Path(__file__).resolve().parent.parent.parent / "assets"


def face_landmarker_asset() -> Path:
    return assets_dir() / "face_landmarker.task"


def ensure_dirs() -> None:
    for d in (home(), models_dir(), data_dir(), sessions_dir(), logs_dir()):
        d.mkdir(parents=True, exist_ok=True)
