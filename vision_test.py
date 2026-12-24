"""Standalone webcam diagnostic script for ZENO Vision (Phase 1)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from vision import CameraError, probe_cameras, run_webcam_preview


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the standalone webcam test."""
    parser = argparse.ArgumentParser(
        description="ZENO Vision Phase 1 — standalone laptop webcam preview test."
    )
    parser.add_argument(
        "--camera-index",
        "--index",
        dest="camera_index",
        type=int,
        default=0,
        help="Camera device index to open (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Optional capture width in pixels (default: camera native).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Optional capture height in pixels (default: camera native).",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Probe camera indices 0..4 and list available devices.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run camera probing or the live OpenCV webcam preview."""
    args = parse_args(argv)

    if args.list_cameras:
        try:
            found = probe_cameras()
        except CameraError as exc:
            print(f"Camera error: {exc}", file=sys.stderr)
            return 1
        if not found:
            print("No available cameras detected on indices 0..4.")
            return 1
        print(f"Available camera indices: {', '.join(str(i) for i in found)}")
        return 0

    return run_webcam_preview(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
    )


if __name__ == "__main__":
    raise SystemExit(main())
