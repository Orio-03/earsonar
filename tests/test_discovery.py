from __future__ import annotations

import json

import httpx
import pytest

from earsonar.errors import CorePropsMissing, GGNotRunning, SonarNotReady
from earsonar.sonar import discovery
from earsonar.sonar.discovery import discover_sonar_base_url, read_core_props
from earsonar.sonar.models import GGEndpoints

ENDPOINTS = GGEndpoints(gg_encrypted="127.0.0.1:6327", encrypted="", address="")


# --- coreProps.json --------------------------------------------------------


def core_props(tmp_path, payload):
    p = tmp_path / "coreProps.json"
    p.write_text(json.dumps(payload) if isinstance(payload, dict) else payload, encoding="utf-8")
    return p


def test_read_core_props(tmp_path):
    p = core_props(
        tmp_path,
        {
            "encryptedAddress": "127.0.0.1:56489",
            "ggEncryptedAddress": "127.0.0.1:6327",
            "address": "127.0.0.1:56478",
        },
    )
    assert read_core_props(p).gg_encrypted == "127.0.0.1:6327"


def test_missing_file(tmp_path):
    with pytest.raises(CorePropsMissing, match="not found"):
        read_core_props(tmp_path / "absent.json")


def test_malformed_json(tmp_path):
    with pytest.raises(CorePropsMissing, match="cannot read"):
        read_core_props(core_props(tmp_path, "{not json"))


def test_no_gg_address(tmp_path):
    with pytest.raises(CorePropsMissing, match="ggEncryptedAddress"):
        read_core_props(core_props(tmp_path, {"address": "127.0.0.1:1"}))


# --- /subApps preflight ----------------------------------------------------
#
# Transport is covered by the live probe and the fake-server client tests; what
# matters here is the parsing and the preflight diagnosis, so httpx is stubbed.


def stub_subapps(monkeypatch, payload=None, *, raises: Exception | None = None):
    class StubClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url):
            if raises is not None:
                raise raises
            return httpx.Response(200, json=payload, request=httpx.Request("GET", url))

    monkeypatch.setattr(discovery.httpx, "Client", StubClient)


def sonar_entry(**over):
    entry = {
        "isEnabled": True,
        "isReady": True,
        "isRunning": True,
        "exitCode": 0,
        "metadata": {"webServerAddress": "http://127.0.0.1:56687"},
    }
    entry.update(over)
    return {"subApps": {"sonar": entry, "engine": {}, "moments": {}}}


def test_discovers_base_url(monkeypatch):
    stub_subapps(monkeypatch, sonar_entry())
    assert discover_sonar_base_url(ENDPOINTS) == "http://127.0.0.1:56687"


def test_trailing_slash_is_stripped(monkeypatch):
    stub_subapps(monkeypatch, sonar_entry(metadata={"webServerAddress": "http://127.0.0.1:56687/"}))
    assert discover_sonar_base_url(ENDPOINTS) == "http://127.0.0.1:56687"


@pytest.mark.parametrize(
    "override,expected",
    [
        ({"isRunning": False, "exitCode": 3}, "isRunning=False"),
        ({"isReady": False}, "isReady=False"),
        ({"isEnabled": False}, "isEnabled=False"),
    ],
)
def test_preflight_reports_the_offending_flag(monkeypatch, override, expected):
    """A stopped Sonar must be diagnosed here, not as a bare connection refusal later."""
    stub_subapps(monkeypatch, sonar_entry(**override))
    with pytest.raises(SonarNotReady) as exc:
        discover_sonar_base_url(ENDPOINTS)
    assert expected in str(exc.value)


def test_exit_code_is_surfaced(monkeypatch):
    stub_subapps(monkeypatch, sonar_entry(isRunning=False, exitCode=3))
    with pytest.raises(SonarNotReady, match="exitCode=3"):
        discover_sonar_base_url(ENDPOINTS)


def test_empty_web_server_address(monkeypatch):
    stub_subapps(monkeypatch, sonar_entry(metadata={"webServerAddress": ""}))
    with pytest.raises(SonarNotReady, match="empty"):
        discover_sonar_base_url(ENDPOINTS)


def test_missing_sonar_subapp(monkeypatch):
    stub_subapps(monkeypatch, {"subApps": {"engine": {}, "moments": {}}})
    with pytest.raises(SonarNotReady, match="no 'sonar' sub-app"):
        discover_sonar_base_url(ENDPOINTS)


def test_gg_not_running(monkeypatch):
    stub_subapps(monkeypatch, raises=httpx.ConnectError("connection refused"))
    with pytest.raises(GGNotRunning, match="did not answer"):
        discover_sonar_base_url(ENDPOINTS)
