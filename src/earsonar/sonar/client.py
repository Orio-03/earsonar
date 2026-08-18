"""Sonar REST client.

Plain HTTP, no auth, loopback only. The port is discovered at construction and
re-discovered on connection failure, because it changes on every GG restart.
"""

from __future__ import annotations

import logging
import time
import urllib.parse
from collections.abc import Callable, Iterable, Sequence

import httpx

from ..errors import (
    AmbiguousDevice,
    DeviceNotFound,
    RedirectionFailed,
    SonarModeUnsupported,
    SonarUnreachable,
)
from .constants import CLASSIC_MODE, RENDER_CHANNELS
from .discovery import discover_sonar_base_url
from .models import AudioDevice, Redirection

log = logging.getLogger(__name__)

_TRANSPORT_ERRORS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.RemoteProtocolError,
)

# Read-back settle delay. Measured PUT wall time for all four channels is ~140-190 ms.
SETTLE_S = 0.5


class SonarClient:
    def __init__(
        self,
        *,
        timeout: float = 3.0,
        discover: Callable[[], str] = discover_sonar_base_url,
        base_url: str | None = None,
    ) -> None:
        self._timeout = timeout
        self._discover = discover
        self._base_url = base_url
        self._client = httpx.Client(timeout=timeout)

    # --- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> SonarClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def base_url(self) -> str:
        if self._base_url is None:
            self._base_url = self._discover()
        return self._base_url

    # --- transport ---------------------------------------------------------

    def _request(self, method: str, path: str, *, allow_rediscover: bool = True) -> httpx.Response:
        """Issue a request, re-discovering the port once on transport failure.

        GG restarting mid-session moves Sonar to a new port, which is the common
        cause of a sudden connection failure here.
        """
        url = f"{self.base_url}{path}"
        try:
            resp = self._client.request(method, url)
        except _TRANSPORT_ERRORS as e:
            if not allow_rediscover:
                raise SonarUnreachable(f"{method} {url} failed: {e}") from e
            log.info("Sonar unreachable at %s, re-discovering port", self._base_url)
            self._base_url = None
            try:
                self._base_url = self._discover()
            except Exception as inner:
                raise SonarUnreachable(f"Sonar unreachable and re-discovery failed: {inner}") from inner
            return self._request(method, path, allow_rediscover=False)

        if resp.status_code == 404 and allow_rediscover:
            # A stale port can be reclaimed by another local service that 404s
            # everything. Re-discover once before believing the 404.
            log.debug("404 on %s; re-discovering port to rule out a stale address", path)
            previous = self._base_url
            self._base_url = None
            try:
                rediscovered = self._discover()
            except Exception:
                self._base_url = previous
                return resp
            if rediscovered != previous:
                self._base_url = rediscovered
                return self._request(method, path, allow_rediscover=False)
            self._base_url = previous

        return resp

    def _get_json(self, path: str):
        resp = self._request("GET", path)
        if resp.status_code != 200:
            raise SonarUnreachable(f"GET {path} -> HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            return resp.json()
        except ValueError as e:
            raise SonarUnreachable(f"GET {path} returned non-JSON: {e}") from e

    # --- reads -------------------------------------------------------------

    def get_mode(self) -> str:
        return self._get_json("/mode")

    def require_classic_mode(self) -> None:
        mode = self.get_mode()
        if mode != CLASSIC_MODE:
            raise SonarModeUnsupported(
                f"Sonar is in {mode!r} mode, not {CLASSIC_MODE!r}. "
                "Classic redirections do not apply, so earsonar will not change routing."
            )

    def list_devices(self) -> list[AudioDevice]:
        return [AudioDevice.from_json(d) for d in self._get_json("/audioDevices")]

    def list_redirections(self) -> dict[str, Redirection]:
        return {r["id"]: Redirection.from_json(r) for r in self._get_json("/classicRedirections")}

    def current_output_id(self, reference_channel: str = "game") -> str | None:
        """Device ID currently serving `reference_channel`, or None if absent."""
        redirection = self.list_redirections().get(reference_channel)
        return redirection.device_id if redirection else None

    # --- resolution --------------------------------------------------------

    def find_render_device(
        self, name_substr: str, devices: Iterable[AudioDevice] | None = None
    ) -> AudioDevice:
        """Resolve a switch target by friendlyName substring, case-insensitive.

        A device that is powered off or disconnected (e.g. a sleeping Bluetooth
        speaker) is absent from the list entirely, so DeviceNotFound is the normal,
        expected signal for "target unavailable" -- not an error condition.
        """
        devices = list(devices) if devices is not None else self.list_devices()
        needle = name_substr.strip().lower()
        selectable = [d for d in devices if d.is_selectable_output]
        matches = [d for d in selectable if needle in d.friendly_name.lower()]

        if not matches:
            available = "\n  - ".join(d.friendly_name for d in selectable) or "(none)"
            raise DeviceNotFound(
                f"no active physical output matching {name_substr!r}.\nAvailable:\n  - {available}"
            )
        if len(matches) > 1:
            names = "\n  - ".join(d.friendly_name for d in matches)
            raise AmbiguousDevice(
                f"{name_substr!r} matched {len(matches)} devices:\n  - {names}\nMake the name more specific."
            )
        return matches[0]

    def is_available(self, name_substr: str, devices: Iterable[AudioDevice] | None = None) -> bool:
        try:
            self.find_render_device(name_substr, devices)
        except (DeviceNotFound, AmbiguousDevice):
            return False
        return True

    # --- writes ------------------------------------------------------------

    def set_render_outputs(
        self, device_id: str, channels: Sequence[str] = RENDER_CHANNELS, *, verify: bool = True
    ) -> None:
        """Point every render channel at `device_id`, then verify by read-back.

        The PUT status alone is not trusted: a half-applied switch (GG restarting
        mid-call, say) would otherwise pass silently.
        """
        unknown = set(channels) - set(RENDER_CHANNELS)
        if unknown:
            # 'mic' is a capture channel; routing it would move the microphone.
            raise ValueError(
                f"refusing to write non-render channel(s): {', '.join(sorted(unknown))}. "
                f"Writable channels are {', '.join(RENDER_CHANNELS)}."
            )

        encoded = urllib.parse.quote(device_id, safe="")
        for channel in channels:
            resp = self._request("PUT", f"/classicRedirections/{channel}/deviceId/{encoded}")
            if not resp.is_success:
                # Verified working with percent-encoding; raw is insurance against a
                # future GG change, not something observed in practice.
                resp = self._request("PUT", f"/classicRedirections/{channel}/deviceId/{device_id}")
            if not resp.is_success:
                raise RedirectionFailed(
                    f"PUT {channel} -> {device_id} failed: HTTP {resp.status_code} {resp.text[:200]}"
                )

        if not verify:
            return

        time.sleep(SETTLE_S)
        after = self.list_redirections()
        wrong = {
            ch: after[ch].device_id for ch in channels if ch in after and after[ch].device_id != device_id
        }
        missing = [ch for ch in channels if ch not in after]
        if wrong or missing:
            raise RedirectionFailed(
                f"switch to {device_id} did not fully apply. "
                f"mismatched={wrong or '{}'} missing={missing or '[]'}"
            )
        log.info("switched render channels %s -> %s", list(channels), device_id)
