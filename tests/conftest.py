"""Shared fixtures.

The device payload is the real one captured from the development machine on
2026-08-17, including Sonar's own virtual devices -- those are what make the
`isVad` filter necessary, so a sanitised fixture would hide the bug it guards.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


def _dev(name, did, flow="render", role="none", state="active", is_vad=False, channels=2):
    return {
        "friendlyName": name,
        "id": did,
        "dataFlow": flow,
        "role": role,
        "channels": channels,
        "defaultRole": "console",
        "fwUpdateRequired": False,
        "state": state,
        "isVad": is_vad,
    }


IEM_ID = "{0.0.0.00000000}.{84527503-8ad4-4396-88b1-a808b8d1cf66}"
HYPERX_ID = "{0.0.0.00000000}.{7070fa87-7b41-4696-a7ee-3bec8ef8546d}"
JBL_ID = "{0.0.0.00000000}.{aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee}"
MIC_ID = "{0.0.1.00000000}.{e30927bb-6452-4664-9ca9-d9bb35b34c1f}"

# Note the five isVad=True entries whose friendlyNames contain "Sonar".
DEVICES = [
    _dev(
        "SteelSeries Sonar - Media (SteelSeries Sonar Virtual Audio Device)",
        "{0.0.0.00000000}.{564b9f35}",
        role="media",
        is_vad=True,
        channels=8,
    ),
    _dev(
        "SteelSeries Sonar - Aux (SteelSeries Sonar Virtual Audio Device)",
        "{0.0.0.00000000}.{6cdc5434}",
        role="aux",
        is_vad=True,
        channels=8,
    ),
    _dev("Headphones (HyperX Cloud III Wireless)", HYPERX_ID),
    _dev("Realtek Digital Output (Realtek(R) Audio)", "{0.0.0.00000000}.{7599b333}"),
    _dev(
        "SteelSeries Sonar - Microphone (SteelSeries Sonar Virtual Audio Device)",
        "{0.0.0.00000000}.{7c4344dd}",
        role="chatCapture",
        is_vad=True,
    ),
    _dev("Headphones (USB-C to 3.5mm Headphone Jack Adapter)", IEM_ID),
    _dev("1 - LG ULTRAGEAR (AMD High Definition Audio Device)", "{0.0.0.00000000}.{9401bd0f}"),
    _dev("Speakers (5- HyperX QuadCast S)", "{0.0.0.00000000}.{c0cff468}"),
    _dev("4 - DELL S2721DGF (AMD High Definition Audio Device)", "{0.0.0.00000000}.{ddbcf2d3}"),
    _dev(
        "SteelSeries Sonar - Chat (SteelSeries Sonar Virtual Audio Device)",
        "{0.0.0.00000000}.{e7de682b}",
        role="chatRender",
        is_vad=True,
    ),
    _dev(
        "SteelSeries Sonar - Gaming (SteelSeries Sonar Virtual Audio Device)",
        "{0.0.0.00000000}.{f16389d1}",
        role="game",
        is_vad=True,
    ),
    _dev("Microphone (HyperX Cloud III Wireless)", "{0.0.1.00000000}.{67726a89}", flow="capture"),
    _dev(
        "SteelSeries Sonar - Microphone (SteelSeries Sonar Virtual Audio Device)",
        "{0.0.1.00000000}.{c17b79bc}",
        flow="capture",
        role="chatCapture",
        is_vad=True,
    ),
    _dev("Microphone (5- HyperX QuadCast S)", MIC_ID, flow="capture"),
]

# The JBL is deliberately absent from DEVICES -- that is exactly how a disconnected
# Bluetooth speaker appears.
DEVICES_WITH_JBL = [*DEVICES, _dev("Speakers (JBL Charge 5)", JBL_ID)]


class FakeSonar:
    """A real HTTP server speaking Sonar's protocol, recording every write."""

    def __init__(self):
        self.mode = "classic"
        self.devices = list(DEVICES)
        self.routing = {
            "game": IEM_ID,
            "media": IEM_ID,
            "chat": IEM_ID,
            "aux": IEM_ID,
            "mic": MIC_ID,
        }
        self.puts: list[tuple[str, str]] = []  # (channel, decoded device id)
        self.raw_put_paths: list[str] = []
        self.fail_puts_for: set[str] = set()
        self.apply_puts = True  # False simulates a PUT that reports success but does not stick
        self._server = None
        self._thread = None

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://127.0.0.1:{port}"

    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, payload):
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/mode":
                    self._send(200, outer.mode)
                elif self.path == "/audioDevices":
                    self._send(200, outer.devices)
                elif self.path == "/classicRedirections":
                    self._send(
                        200,
                        [{"id": k, "deviceId": v, "isRunning": True} for k, v in outer.routing.items()],
                    )
                else:
                    self._send(404, {"error": "not found"})

            def do_PUT(self):
                import urllib.parse as up

                outer.raw_put_paths.append(self.path)
                parts = self.path.split("/")
                # /classicRedirections/{channel}/deviceId/{id}
                if len(parts) >= 5 and parts[1] == "classicRedirections" and parts[3] == "deviceId":
                    channel = parts[2]
                    device_id = up.unquote("/".join(parts[4:]))
                    if channel in outer.fail_puts_for:
                        self._send(500, {"error": "simulated failure"})
                        return
                    outer.puts.append((channel, device_id))
                    if outer.apply_puts:
                        outer.routing[channel] = device_id
                    self._send(200, {"ok": True})
                else:
                    self._send(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()


@pytest.fixture
def fake_sonar():
    server = FakeSonar().start()
    yield server
    server.stop()


@pytest.fixture
def client(fake_sonar):
    from earsonar.sonar.client import SonarClient

    c = SonarClient(base_url=fake_sonar.base_url, discover=lambda: fake_sonar.base_url, timeout=2.0)
    yield c
    c.close()


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("EARSONAR_HOME", str(tmp_path / "earsonar_home"))
    return tmp_path / "earsonar_home"
