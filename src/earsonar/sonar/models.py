"""Typed views over Sonar's JSON payloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AudioDevice:
    friendly_name: str
    id: str
    data_flow: str  # "render" | "capture"
    role: str
    state: str  # "active" | ...
    is_vad: bool  # Sonar's own virtual audio device
    channels: int = 0

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> AudioDevice:
        return cls(
            friendly_name=raw.get("friendlyName", ""),
            id=raw.get("id", ""),
            data_flow=raw.get("dataFlow", ""),
            role=raw.get("role", ""),
            state=raw.get("state", ""),
            is_vad=bool(raw.get("isVad", False)),
            channels=int(raw.get("channels", 0) or 0),
        )

    @property
    def is_selectable_output(self) -> bool:
        """A real, currently-available physical output.

        Excluding `is_vad` is not optional: Sonar's virtual devices are in the same
        list and their names contain "Sonar", so a substring match could otherwise
        route Sonar into itself.
        """
        return self.data_flow == "render" and not self.is_vad and self.state == "active"


@dataclass(frozen=True)
class Redirection:
    id: str
    device_id: str
    is_running: bool

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> Redirection:
        return cls(
            id=raw.get("id", ""),
            device_id=raw.get("deviceId", ""),
            is_running=bool(raw.get("isRunning", False)),
        )


@dataclass(frozen=True)
class GGEndpoints:
    gg_encrypted: str
    encrypted: str
    address: str

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> GGEndpoints:
        return cls(
            gg_encrypted=raw.get("ggEncryptedAddress", ""),
            encrypted=raw.get("encryptedAddress", ""),
            address=raw.get("address", ""),
        )
