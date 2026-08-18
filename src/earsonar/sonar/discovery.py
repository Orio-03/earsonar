"""Locate Sonar's web server.

The port changes on every GG restart, so this runs at startup and again whenever the
client loses its connection. See docs/SONAR_API.md.
"""

from __future__ import annotations

import json
import logging

import httpx

from ..errors import CorePropsMissing, GGNotRunning, SonarNotReady
from .constants import CORE_PROPS_PATH
from .models import GGEndpoints

log = logging.getLogger(__name__)


def read_core_props(path=CORE_PROPS_PATH) -> GGEndpoints:
    if not path.exists():
        raise CorePropsMissing(
            f"coreProps.json not found at {path}. Is SteelSeries GG installed and has it run once?"
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise CorePropsMissing(f"cannot read {path}: {e}") from e

    endpoints = GGEndpoints.from_json(raw)
    if not endpoints.gg_encrypted:
        raise CorePropsMissing(f"{path} has no 'ggEncryptedAddress' (found keys: {sorted(raw)})")
    return endpoints


def discover_sonar_base_url(endpoints: GGEndpoints | None = None, *, timeout: float = 3.0) -> str:
    """Return Sonar's base URL, e.g. "http://127.0.0.1:56687".

    The GG control endpoint uses a self-signed certificate, so verification is
    disabled -- it is a loopback-only address baked into a local file.
    """
    endpoints = endpoints or read_core_props()
    url = f"https://{endpoints.gg_encrypted}/subApps"

    try:
        with httpx.Client(verify=False, timeout=timeout) as client:  # noqa: S501 - loopback, self-signed
            resp = client.get(url)
            resp.raise_for_status()
            payload = resp.json()
    except httpx.HTTPError as e:
        raise GGNotRunning(
            f"GG control endpoint at {endpoints.gg_encrypted} did not answer ({e}). "
            "Is SteelSeries GG running?"
        ) from e
    except json.JSONDecodeError as e:
        raise GGNotRunning(f"GG /subApps returned non-JSON: {e}") from e

    sub_apps = payload.get("subApps") or {}
    sonar = sub_apps.get("sonar")
    if sonar is None:
        raise SonarNotReady(f"GG reports no 'sonar' sub-app. Present: {sorted(sub_apps)}")

    # Preflight before reading the address, so a stopped Sonar produces a real
    # diagnosis instead of a bare connection-refused later on.
    if not (sonar.get("isEnabled") and sonar.get("isReady") and sonar.get("isRunning")):
        raise SonarNotReady(
            "Sonar sub-app is not running: "
            f"isEnabled={sonar.get('isEnabled')} isReady={sonar.get('isReady')} "
            f"isRunning={sonar.get('isRunning')} exitCode={sonar.get('exitCode')}. "
            "Open SteelSeries GG and make sure Sonar is enabled."
        )

    base = (sonar.get("metadata") or {}).get("webServerAddress", "")
    if not base:
        raise SonarNotReady("sonar.metadata.webServerAddress is empty; Sonar may still be starting up")

    base = base.rstrip("/")
    log.debug("discovered Sonar base URL: %s", base)
    return base
