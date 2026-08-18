from __future__ import annotations

import pytest

from earsonar.errors import (
    AmbiguousDevice,
    DeviceNotFound,
    RedirectionFailed,
    SonarModeUnsupported,
    SonarUnreachable,
)
from earsonar.sonar.client import SonarClient
from earsonar.sonar.constants import RENDER_CHANNELS
from earsonar.sonar.dryrun import DryRunSonarClient

from .conftest import DEVICES_WITH_JBL, HYPERX_ID, IEM_ID, JBL_ID, MIC_ID

# --- reads -----------------------------------------------------------------


def test_get_mode(client):
    assert client.get_mode() == "classic"


def test_require_classic_mode_raises_on_streamer(client, fake_sonar):
    fake_sonar.mode = "stream"
    with pytest.raises(SonarModeUnsupported, match="stream"):
        client.require_classic_mode()


def test_list_devices_parses_schema(client):
    devices = client.list_devices()
    assert len(devices) == 14
    iem = next(d for d in devices if d.id == IEM_ID)
    assert iem.data_flow == "render"
    assert iem.is_vad is False
    assert iem.is_selectable_output


def test_list_redirections(client):
    routing = client.list_redirections()
    assert set(routing) == {"game", "media", "chat", "aux", "mic"}
    assert routing["game"].device_id == IEM_ID
    assert routing["mic"].device_id == MIC_ID


def test_current_output_id(client):
    assert client.current_output_id() == IEM_ID
    assert client.current_output_id("nonexistent") is None


# --- device resolution -----------------------------------------------------


def test_find_render_device_never_returns_a_vad(client):
    """The decisive guard: "Sonar" matches five virtual devices by name."""
    with pytest.raises(DeviceNotFound):
        client.find_render_device("SteelSeries Sonar Virtual Audio Device")

    for device in client.list_devices():
        if device.is_vad:
            continue
    # And nothing resolvable is ever a VAD.
    resolved = client.find_render_device("USB-C to 3.5mm")
    assert resolved.is_vad is False


def test_find_render_device_is_case_insensitive(client):
    assert client.find_render_device("usb-c TO 3.5MM").id == IEM_ID


def test_find_render_device_ambiguous(client):
    # "Headphones" matches both the HyperX and the USB-C dongle.
    with pytest.raises(AmbiguousDevice, match="matched 2"):
        client.find_render_device("Headphones")


def test_find_render_device_not_found_lists_alternatives(client):
    with pytest.raises(DeviceNotFound) as exc:
        client.find_render_device("Bose QuietComfort")
    assert "HyperX Cloud III" in str(exc.value)
    # VADs must not be advertised as alternatives either.
    assert "Virtual Audio Device" not in str(exc.value)


def test_capture_devices_are_not_selectable_outputs(client):
    mic = next(d for d in client.list_devices() if d.id == MIC_ID)
    assert mic.is_selectable_output is False


def test_disconnected_bluetooth_speaker_is_simply_absent(client, fake_sonar):
    """A sleeping JBL has no entry at all -- this is the availability oracle."""
    assert client.is_available("JBL Charge 5") is False
    fake_sonar.devices = list(DEVICES_WITH_JBL)
    assert client.is_available("JBL Charge 5") is True
    assert client.find_render_device("JBL Charge 5").id == JBL_ID


# --- writes ----------------------------------------------------------------


def test_set_render_outputs_switches_all_four(client, fake_sonar):
    client.set_render_outputs(HYPERX_ID)
    assert {ch for ch, _ in fake_sonar.puts} == set(RENDER_CHANNELS)
    for channel in RENDER_CHANNELS:
        assert fake_sonar.routing[channel] == HYPERX_ID


def test_set_render_outputs_never_touches_mic(client, fake_sonar):
    client.set_render_outputs(HYPERX_ID)
    assert all(ch != "mic" for ch, _ in fake_sonar.puts)
    assert fake_sonar.routing["mic"] == MIC_ID


def test_set_render_outputs_rejects_mic_explicitly(client, fake_sonar):
    with pytest.raises(ValueError, match="mic"):
        client.set_render_outputs(HYPERX_ID, channels=["game", "mic"])
    assert fake_sonar.puts == []  # rejected before any write went out


def test_device_ids_are_percent_encoded_on_the_wire(client, fake_sonar):
    """Braces are not URL-safe; quote(safe="") is what the live API accepts."""
    client.set_render_outputs(HYPERX_ID)
    assert fake_sonar.raw_put_paths
    for path in fake_sonar.raw_put_paths:
        assert "%7B" in path and "%7D" in path
        assert "{" not in path and "}" not in path
    # ...and the server still decodes back to the exact original id.
    assert all(device_id == HYPERX_ID for _, device_id in fake_sonar.puts)


def test_failed_put_raises(client, fake_sonar):
    fake_sonar.fail_puts_for = {"chat"}
    with pytest.raises(RedirectionFailed, match="chat"):
        client.set_render_outputs(HYPERX_ID)


def test_read_back_catches_a_switch_that_did_not_stick(client, fake_sonar):
    """PUT reports 200 but routing is unchanged -- must not pass silently."""
    fake_sonar.apply_puts = False
    with pytest.raises(RedirectionFailed, match="did not fully apply"):
        client.set_render_outputs(HYPERX_ID)


def test_verify_false_skips_read_back(client, fake_sonar):
    fake_sonar.apply_puts = False
    client.set_render_outputs(HYPERX_ID, verify=False)  # must not raise


# --- transport resilience --------------------------------------------------


def test_rediscovers_port_after_gg_restart(fake_sonar):
    """GG restarting moves Sonar to a new port; the client must follow it."""
    dead = "http://127.0.0.1:9"  # discard port: connections refused
    calls = {"n": 0}

    def discover():
        calls["n"] += 1
        return fake_sonar.base_url

    c = SonarClient(base_url=dead, discover=discover, timeout=1.0)
    try:
        assert c.get_mode() == "classic"
        assert calls["n"] == 1
        assert c.base_url == fake_sonar.base_url
    finally:
        c.close()


def test_unreachable_when_rediscovery_also_fails():
    def discover():
        raise RuntimeError("GG is not running")

    c = SonarClient(base_url="http://127.0.0.1:9", discover=discover, timeout=1.0)
    try:
        with pytest.raises(SonarUnreachable, match="re-discovery failed"):
            c.get_mode()
    finally:
        c.close()


def test_non_json_response_raises(client, fake_sonar):
    with pytest.raises(SonarUnreachable):
        client._get_json("/definitely-not-a-real-path")


# --- dry run ---------------------------------------------------------------


def test_dry_run_records_but_does_not_write(fake_sonar):
    c = DryRunSonarClient(base_url=fake_sonar.base_url, discover=lambda: fake_sonar.base_url)
    try:
        c.set_render_outputs(HYPERX_ID)
        assert len(c.would_switch) == len(RENDER_CHANNELS)
        assert fake_sonar.puts == []
        assert fake_sonar.routing["game"] == IEM_ID  # untouched
    finally:
        c.close()


def test_dry_run_still_refuses_mic(fake_sonar):
    c = DryRunSonarClient(base_url=fake_sonar.base_url, discover=lambda: fake_sonar.base_url)
    try:
        with pytest.raises(ValueError, match="mic"):
            c.set_render_outputs(HYPERX_ID, channels=["mic"])
    finally:
        c.close()
