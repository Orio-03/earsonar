# SteelSeries Sonar local API

Reverse-engineered, undocumented, and unsupported by SteelSeries. Everything below was
verified live against **GG / Sonar on 2026-08-17**.

## Discovery

The Sonar port **changes on every GG restart**, so it must be discovered at startup and
re-discovered on any connection failure. Never hardcode it.

```
1. Read C:\ProgramData\SteelSeries\GG\coreProps.json
     {"encryptedAddress":"...","ggEncryptedAddress":"127.0.0.1:6327","address":"..."}

2. GET https://{ggEncryptedAddress}/subApps        <- self-signed cert, verification MUST be off

3. subApps.sonar.metadata.webServerAddress          -> e.g. http://127.0.0.1:56687
```

`ggEncryptedAddress` has been stable at port **6327** across observations, but read it from
the file anyway.

**Preflight before using the address.** `subApps.sonar` carries `isEnabled`, `isReady`,
`isRunning`, `exitCode`. Check those first — it converts a bare "connection refused" into a
diagnosable error.

Note the asymmetry: the GG control endpoint is **HTTPS with a self-signed cert**, while the
Sonar sub-app address is **plain HTTP with no cert and no authentication**.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/mode` | → `"classic"`. Streamer mode returns something else and invalidates `/classicRedirections`. |
| GET | `/audioDevices` | Full device list, both render and capture. |
| GET | `/classicRedirections` | Current routing. |
| PUT | `/classicRedirections/{channel}/deviceId/{deviceId}` | **Verified working.** One call per channel. |

### `/audioDevices` schema

```json
{
  "friendlyName": "Headphones (USB-C to 3.5mm Headphone Jack Adapter)",
  "id": "{0.0.0.00000000}.{84527503-8ad4-4396-88b1-a808b8d1cf66}",
  "dataFlow": "render",
  "role": "none",
  "channels": 2,
  "defaultRole": "console",
  "fwUpdateRequired": false,
  "state": "active",
  "isVad": false
}
```

**`isVad` is the field that matters.** Sonar's own virtual audio devices appear in this list
with `isVad: true`, and their `friendlyName`s contain the word "Sonar". A naive substring match
can therefore resolve a target to a Sonar VAD and route Sonar into itself.

Always filter targets with:

```python
d["dataFlow"] == "render" and not d["isVad"] and d["state"] == "active"
```

On this machine that reduces 11 render devices to 6 real ones.

### `/classicRedirections`

```json
[{"id": "aux",   "deviceId": "{0.0.0.00000000}.{8452...}", "isRunning": true},
 {"id": "chat",  "deviceId": "...", "isRunning": true},
 {"id": "game",  "deviceId": "...", "isRunning": true},
 {"id": "media", "deviceId": "...", "isRunning": true},
 {"id": "mic",   "deviceId": "{0.0.1.00000000}.{e309...}", "isRunning": true}]
```

**`mic` is a capture channel** sitting in the same list as the four render channels. Writing it
would reroute the microphone. `RENDER_CHANNELS` is `("game", "media", "chat", "aux")` and the
client asserts membership so `mic` is structurally unreachable.

## The PUT — verified behaviour

```
PUT http://127.0.0.1:56687/classicRedirections/game/deviceId/%7B0.0.0.00000000%7D.%7B7070fa87-...%7D
-> HTTP 200
```

Confirmed on 2026-08-17 by switching all four channels to the HyperX Cloud III and back to the
USB-C dongle, verifying by read-back each time.

- **URL encoding: settled.** Device IDs contain braces, which are not URL-safe. Applying
  `urllib.parse.quote(device_id, safe="")` (`{` → `%7B`, `}` → `%7D`) returns **HTTP 200 on the
  first attempt**. The raw-string fallback was never needed. The client keeps the fallback only
  as cheap insurance against a future GG change.
- **No request body required.** A bare PUT with no payload and no `Content-Type` succeeds.
- **No authentication.** No headers, tokens, or cookies.
- **Timing.** All four channel PUTs complete in **~140–190 ms** total. A 500 ms settle before
  read-back is comfortable.
- **`isRunning` stays `true`** through the switch; it is not a useful signal for detecting that
  a switch landed.
- **Always read back.** The client re-reads `/classicRedirections` and compares all four channels
  rather than trusting the PUT status, and raises `RedirectionFailed` on mismatch.

## Device availability

A Bluetooth speaker that is powered off or disconnected is **absent from `/audioDevices`
entirely** — it does not appear with an inactive `state`. So Sonar's own device list is the
correct availability oracle for a switch target.

Do **not** use Windows PnP status for this. It is misleading here: for the JBL Charge 5 while
disconnected, the `Bluetooth` and `MEDIA` nodes report `Status: OK` while the actual
`AudioEndpoint` reports `Unknown`.

## Gotchas

- Port churn on GG restart (see Discovery).
- Streamer mode: `/mode` returns something other than `"classic"` and the classic redirection
  shape no longer applies. Detect and degrade rather than misbehave.
- Self-signed cert on the GG endpoint only.
- The user can change routing in the Sonar UI at any time; poll `/classicRedirections` to detect
  drift rather than fighting them.
