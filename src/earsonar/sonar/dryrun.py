"""Dry-run client.

Overrides exactly one method, so every code path upstream of the write is
byte-identical to production. That is the whole point -- a dry run that takes a
different route through the code proves nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from .client import SonarClient
from .constants import RENDER_CHANNELS

log = logging.getLogger(__name__)


class DryRunSonarClient(SonarClient):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.would_switch: list[tuple[str, str]] = []

    def set_render_outputs(
        self, device_id: str, channels: Sequence[str] = RENDER_CHANNELS, *, verify: bool = True
    ) -> None:
        unknown = set(channels) - set(RENDER_CHANNELS)
        if unknown:
            raise ValueError(
                f"refusing to write non-render channel(s): {', '.join(sorted(unknown))}. "
                f"Writable channels are {', '.join(RENDER_CHANNELS)}."
            )
        for channel in channels:
            self.would_switch.append((channel, device_id))
            log.info("DRY RUN: WOULD PUT %s -> %s", channel, device_id)
