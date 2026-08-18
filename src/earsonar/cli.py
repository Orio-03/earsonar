"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys

from . import config as config_mod
from . import logging_setup, paths
from .errors import EarSonarError
from .sonar.client import SonarClient
from .sonar.dryrun import DryRunSonarClient


def _make_client(cfg, dry_run: bool):
    cls = DryRunSonarClient if (dry_run or cfg.dry_run) else SonarClient
    return cls(timeout=cfg.sonar.timeout_s)


# --- commands --------------------------------------------------------------


def cmd_status(args, cfg) -> int:
    with _make_client(cfg, args.dry_run) as client:
        client.require_classic_mode()
        devices = client.list_devices()
        by_id = {d.id: d.friendly_name for d in devices}
        routing = client.list_redirections()

        print(f"Sonar   : {client.base_url}  (mode: {client.get_mode()})")
        print("\nRouting:")
        for channel, redirection in sorted(routing.items()):
            kind = "capture" if channel == "mic" else "render "
            print(f"  {kind} {channel:6} -> {by_id.get(redirection.device_id, '(unavailable device)')}")

        print("\nTargets:")
        for label, name in (("iem", cfg.targets.iem_name), ("speaker", cfg.targets.speaker_name)):
            try:
                device = client.find_render_device(name, devices)
                print(f"  {label:8} OK          {device.friendly_name}")
            except EarSonarError as e:
                print(f"  {label:8} UNAVAILABLE {name!r} -- {type(e).__name__}")
    return 0


def cmd_switch(args, cfg) -> int:
    name = cfg.targets.iem_name if args.to == "iem" else cfg.targets.speaker_name
    with _make_client(cfg, args.dry_run) as client:
        client.require_classic_mode()
        device = client.find_render_device(name)
        client.set_render_outputs(device.id, cfg.sonar.channels)
        prefix = "DRY RUN: would switch" if isinstance(client, DryRunSonarClient) else "switched"
        print(f"{prefix} {args.to} -> {device.friendly_name}")
    return 0


def cmd_doctor(args, cfg) -> int:
    """Everything that must be true for `run` to work, checked in order."""
    problems: list[str] = []

    def check(label: str, fn):
        try:
            detail = fn()
            print(f"  [ok]   {label}{f'  {detail}' if detail else ''}")
            return True
        except Exception as e:  # noqa: BLE001 - doctor reports, never crashes
            print(f"  [FAIL] {label}\n           {type(e).__name__}: {e}")
            problems.append(label)
            return False

    print("earsonar doctor\n")
    print(f"  home   : {paths.home()}")
    print(f"  config : {paths.config_file()}{'' if paths.config_file().exists() else '  (using defaults)'}")
    print()

    print("Sonar:")
    client = None
    try:
        client = SonarClient(timeout=cfg.sonar.timeout_s)
        if check("GG reachable, Sonar discovered", lambda: client.base_url):
            check("Sonar mode", lambda: repr(client.get_mode()))
            devices = None
            try:
                devices = client.list_devices()
                print(
                    f"  [ok]   {len(devices)} audio devices "
                    f"({sum(d.is_selectable_output for d in devices)} selectable outputs)"
                )
            except Exception as e:  # noqa: BLE001
                print(f"  [FAIL] listing devices\n           {e}")
                problems.append("device list")

            if devices is not None:
                for label, name in (
                    ("iem", cfg.targets.iem_name),
                    ("speaker", cfg.targets.speaker_name),
                ):
                    try:
                        device = client.find_render_device(name, devices)
                        print(f"  [ok]   target {label:8} {device.friendly_name}")
                    except EarSonarError as e:
                        # A sleeping Bluetooth speaker is expected, not a misconfiguration.
                        severity = "warn" if label == "speaker" else "FAIL"
                        print(f"  [{severity}] target {label:8} {name!r} not available -- {type(e).__name__}")
                        if severity == "FAIL":
                            problems.append(f"target {label}")
    finally:
        if client is not None:
            client.close()

    print("\nVision:")
    check("face landmarker asset present", lambda: _asset_detail())
    check("camera opens", lambda: _camera_detail(cfg))
    if paths.model_file().exists():
        print(f"  [ok]   trained model  {paths.model_file()}")
    else:
        print(f"  [warn] no trained model yet at {paths.model_file()}")
        print("           run `earsonar capture` then `earsonar train`")

    print()
    if problems:
        print(f"{len(problems)} problem(s): {', '.join(problems)}")
        return 1
    print("all good")
    return 0


def _asset_detail() -> str:
    asset = paths.face_landmarker_asset()
    if not asset.exists():
        raise FileNotFoundError(f"{asset} is missing")
    return f"{asset.stat().st_size / 1e6:.1f} MB"


def _camera_detail(cfg) -> str:
    """Check the camera produces a real image, not merely that it opens.

    A webcam stuck in a bad state still opens, still reports a resolution, and still
    returns ok=True from read() -- while handing back all-zero pixels. Checking only
    the return flag reports a healthy camera when nothing is actually being captured.
    """
    import cv2

    cap = cv2.VideoCapture(cfg.camera.index, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"camera index {cfg.camera.index} would not open")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.height)

        frames = []
        for _ in range(10):
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
        if not frames:
            raise RuntimeError("camera opened but returned no frames (is another app using it?)")

        last = frames[-1]
        size = f"{last.shape[1]}x{last.shape[0]}"
        brightest = max(float(f.mean()) for f in frames)
        variation = max(float(f.std()) for f in frames)

        if brightest < 1.0 and variation < 1.0:
            raise RuntimeError(
                f"camera returns blank black frames at {size}. It is enumerating but not "
                "capturing. Unplug and replug the webcam (or disable/re-enable it in Device "
                "Manager); also check nothing is covering the lens."
            )
        if variation < 3.0:
            raise RuntimeError(
                f"camera frames at {size} are nearly featureless (std {variation:.1f}) -- "
                "the lens is probably covered."
            )
        return f"{size}, image OK (mean {brightest:.0f})"
    finally:
        cap.release()


def cmd_capture(args, cfg) -> int:
    from .tools import capture

    return capture.main(resume=args.resume, session_id=args.session, guided=args.guided, reps=args.reps)


def cmd_train(args, cfg) -> int:
    from .tools import train_cli

    return train_cli.main(force=args.force, seed=args.seed)


def cmd_probe(args, cfg) -> int:
    from .tools import probe_sonar

    argv = []
    if args.apply:
        argv += ["--apply", "--to", args.to or ""]
    sys.argv = ["probe_sonar", *argv]
    return probe_sonar.main()


# --- parser ----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="earsonar", description=__doc__)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--config", type=str, default=None, help="path to config.toml")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("status", help="show current routing and target availability")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("switch", help="switch output now")
    p.add_argument("--to", choices=("iem", "speaker"), required=True)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_switch)

    p = sub.add_parser("doctor", help="check everything needed to run")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("capture", help="record a labelled training session from the webcam")
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue the most recent session instead of starting a new one "
        "(use this after quitting part-way through a sitting)",
    )
    p.add_argument("--session", default=None, help="resume a specific session id")
    p.add_argument(
        "--guided",
        action="store_true",
        help="the tool drives put-in/take-out cycles and labels automatically, instead "
        "of you holding w/n. Produces many short alternations, which is what makes a "
        "clip-grouped evaluation meaningful.",
    )
    p.add_argument("--reps", type=int, default=6, help="guided alternations per scenario")
    p.set_defaults(func=cmd_capture)

    p = sub.add_parser("train", help="fit the ear classifier on captured sessions")
    p.add_argument("--force", action="store_true", help="save even if the quality bar is not met")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("probe-sonar", help="low-level Sonar API probe")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--to", default=None)
    p.set_defaults(func=cmd_probe)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging_setup.setup(args.log_level, console=True)
    try:
        from pathlib import Path

        cfg = config_mod.load(Path(args.config) if args.config else None)
        return args.func(args, cfg)
    except EarSonarError as e:
        print(f"\n{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as e:
        # An empty or unusable dataset is a normal user-facing condition, not a crash.
        print(f"\n{e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
