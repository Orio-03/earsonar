"""Standalone SteelSeries Sonar API probe -- stdlib only, no package imports.

This is the Stage 1 risk-retirement tool. It exists to answer, before any other code
is written, whether the redirection PUT actually works and in what exact form.

Read-only by default. It will not change your audio unless you pass --apply.

    python probe_sonar.py                          # dump discovery + devices + routing
    python probe_sonar.py --apply --to "HyperX"    # switch all render channels
    python probe_sonar.py --encoding raw --apply --to "JBL"
"""

from __future__ import annotations

import argparse
import json
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CORE_PROPS = Path(r"C:\ProgramData\SteelSeries\GG\coreProps.json")

# "mic" also appears in /classicRedirections but is a CAPTURE channel. Never write it.
RENDER_CHANNELS = ("game", "media", "chat", "aux")

_UNVERIFIED = ssl.create_default_context()
_UNVERIFIED.check_hostname = False
_UNVERIFIED.verify_mode = ssl.CERT_NONE


def _request(url: str, method: str = "GET", timeout: float = 5.0) -> tuple[int, str]:
    """Return (status, body). Raises only on transport failure, not on HTTP status."""
    req = urllib.request.Request(url, method=method)
    ctx = _UNVERIFIED if url.startswith("https://") else None
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def _get_json(url: str, timeout: float = 5.0):
    status, body = _request(url, "GET", timeout)
    if status != 200:
        raise RuntimeError(f"GET {url} -> HTTP {status}: {body[:200]}")
    return json.loads(body)


def discover_sonar_base_url(verbose: bool = True) -> str:
    """coreProps.json -> GG /subApps -> sonar webServerAddress.

    The sonar port changes on every GG restart, so this must run at startup and
    again on any connection failure.
    """
    if not CORE_PROPS.exists():
        raise RuntimeError(f"coreProps.json not found at {CORE_PROPS} -- is SteelSeries GG installed?")
    props = json.loads(CORE_PROPS.read_text(encoding="utf-8"))
    gg = props.get("ggEncryptedAddress")
    if not gg:
        raise RuntimeError(f"coreProps.json has no ggEncryptedAddress: {props}")

    sub_apps = _get_json(f"https://{gg}/subApps")["subApps"]
    sonar = sub_apps.get("sonar")
    if sonar is None:
        raise RuntimeError(f"no 'sonar' sub-app; present: {sorted(sub_apps)}")

    # Preflight before touching metadata -- turns "connection refused" into a real diagnosis.
    if not (sonar.get("isEnabled") and sonar.get("isReady") and sonar.get("isRunning")):
        raise RuntimeError(
            "Sonar sub-app is not ready: "
            f"isEnabled={sonar.get('isEnabled')} isReady={sonar.get('isReady')} "
            f"isRunning={sonar.get('isRunning')} exitCode={sonar.get('exitCode')}"
        )

    base = (sonar.get("metadata") or {}).get("webServerAddress", "")
    if not base:
        raise RuntimeError("sonar.metadata.webServerAddress is empty")
    if verbose:
        print(f"  GG control port : {gg}")
        print(f"  Sonar base URL  : {base}")
    return base.rstrip("/")


def list_devices(base: str) -> list[dict]:
    return _get_json(f"{base}/audioDevices")


def list_redirections(base: str) -> list[dict]:
    return _get_json(f"{base}/classicRedirections")


def find_render_device(devices: list[dict], needle: str) -> dict:
    """Resolve a target by friendlyName substring.

    The isVad filter is essential: Sonar's own virtual devices are in this list and
    their friendlyNames contain "Sonar", so a naive match can route Sonar into itself.
    """
    needle_l = needle.lower()
    matches = [
        d
        for d in devices
        if d.get("dataFlow") == "render"
        and not d.get("isVad", False)
        and d.get("state") == "active"
        and needle_l in d.get("friendlyName", "").lower()
    ]
    if not matches:
        avail = [
            d["friendlyName"]
            for d in devices
            if d.get("dataFlow") == "render" and not d.get("isVad", False) and d.get("state") == "active"
        ]
        raise RuntimeError(
            f"no active physical render device matching {needle!r}. Available:\n  - " + "\n  - ".join(avail)
        )
    if len(matches) > 1:
        names = "\n  - ".join(d["friendlyName"] for d in matches)
        raise RuntimeError(f"{needle!r} is ambiguous, matched {len(matches)}:\n  - {names}")
    return matches[0]


def set_render_outputs(base: str, device_id: str, encoding: str = "auto") -> dict[str, str]:
    """PUT every render channel to device_id. Returns {channel: attempt_note}.

    Device IDs contain braces, which are not URL-safe, so the encoding question is
    settled empirically here.
    """
    notes: dict[str, str] = {}
    orders = {
        "quote": [("quote", urllib.parse.quote(device_id, safe=""))],
        "raw": [("raw", device_id)],
        "auto": [("quote", urllib.parse.quote(device_id, safe="")), ("raw", device_id)],
    }[encoding]

    for channel in RENDER_CHANNELS:
        last = ""
        for label, encoded in orders:
            url = f"{base}/classicRedirections/{channel}/deviceId/{encoded}"
            status, body = _request(url, "PUT")
            last = f"{label}->HTTP {status}"
            if 200 <= status < 300:
                notes[channel] = last
                break
            print(f"    {channel}: {label} encoding got HTTP {status}: {body[:160]}")
        else:
            notes[channel] = f"FAILED ({last})"
    return notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="actually change the audio output")
    ap.add_argument("--to", metavar="NAME", help="target device friendlyName substring")
    ap.add_argument("--encoding", choices=("auto", "quote", "raw"), default="auto")
    args = ap.parse_args()

    print("=== discovery ===")
    base = discover_sonar_base_url()

    mode = _get_json(f"{base}/mode")
    print(f"  mode            : {mode!r}")
    if mode != "classic":
        print(f"  !! mode is {mode!r}, not 'classic' -- /classicRedirections does not apply")

    devices = list_devices(base)
    print("\n=== render devices ===")
    for d in sorted(devices, key=lambda x: (x.get("isVad", False), x.get("friendlyName", ""))):
        if d.get("dataFlow") != "render":
            continue
        tag = "[VAD]" if d.get("isVad") else "     "
        print(f"  {tag} {d.get('state', '?'):8} {d.get('friendlyName', '?')}")

    by_id = {d["id"]: d.get("friendlyName", "?") for d in devices}
    print("\n=== current routing ===")
    for r in list_redirections(base):
        kind = "capture" if r["id"] == "mic" else "render "
        print(f"  {kind} {r['id']:6} -> {by_id.get(r['deviceId'], '(not in device list)')}")

    if not args.apply:
        print("\n(read-only; pass --apply --to NAME to switch)")
        return 0

    if not args.to:
        print("\nERROR: --apply requires --to NAME", file=sys.stderr)
        return 2

    target = find_render_device(devices, args.to)
    print(f"\n=== applying ===\n  target: {target['friendlyName']}\n  id    : {target['id']}")

    t0 = time.perf_counter()
    notes = set_render_outputs(base, target["id"], args.encoding)
    elapsed = (time.perf_counter() - t0) * 1000
    for ch, note in notes.items():
        print(f"    {ch:6} {note}")
    print(f"  PUT wall time: {elapsed:.0f} ms")

    # Never trust the PUT response alone -- read back and verify.
    time.sleep(0.5)
    after = {r["id"]: r for r in list_redirections(base)}
    print("\n=== verification ===")
    ok = True
    for ch in RENDER_CHANNELS:
        got = after[ch]["deviceId"]
        good = got == target["id"]
        ok &= good
        print(
            f"  {'OK  ' if good else 'FAIL'} {ch:6} -> {by_id.get(got, got)} "
            f"(isRunning={after[ch].get('isRunning')})"
        )
    print(f"  mic untouched: {by_id.get(after['mic']['deviceId'], '?')}")

    print(
        "\nRESULT:",
        "all render channels switched" if ok else "MISMATCH -- switch did not fully apply",
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
