"""Sonar constants.

Split out from client.py so config.py can import RENDER_CHANNELS without dragging in httpx.
"""

from __future__ import annotations

from pathlib import Path

CORE_PROPS_PATH = Path(r"C:\ProgramData\SteelSeries\GG\coreProps.json")

# /classicRedirections also contains "mic", which is a CAPTURE channel. Writing it would
# reroute the microphone, so it is deliberately excluded here and the client asserts
# membership before issuing any PUT.
RENDER_CHANNELS: tuple[str, ...] = ("game", "media", "chat", "aux")

CAPTURE_CHANNELS: tuple[str, ...] = ("mic",)

CLASSIC_MODE = "classic"
