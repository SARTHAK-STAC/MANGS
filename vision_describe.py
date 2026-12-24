"""Standalone CLI to capture one webcam frame and describe it via local qwen3-vl:4b."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from vision import CameraError
from vision.scene import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_VISION_MODEL,
    SceneError,
    describe_camera_scene,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for single-frame local visual question answering."""
    parser = argparse.ArgumentParser(
        description="ZENO Vision V2.0 — answer visual questions about the webcam view locally via Ollama."
    )
    parser.add_argument(
        "--camera-index",
        "--index",
        dest="camera_index",
        type=int,
        default=0,
        help="Camera device index to capture from (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested camera capture width in pixels (default: 1280).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested camera capture height in pixels (default: 720).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("ZENO_VISION_MODEL", DEFAULT_VISION_MODEL),
        help=f"Local Ollama vision model name (default: {DEFAULT_VISION_MODEL}).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("ZENO_OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
        help=f"Local Ollama server URL (default: {DEFAULT_OLLAMA_HOST}).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Visual question about the captured frame (default: asks what objects/people are visible).",
    )
    parser.add_argument(
        "--max-image-dim",
        type=int,
        default=None,
        help="Optional maximum longest-edge pixel size when encoding frame for VLM (default: unscaled).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Capture one webcam frame, describe it via local Ollama, print result, and exit."""
    args = parse_args(argv)

    kwargs = {
        "camera_index": args.camera_index,
        "width": args.width,
        "height": args.height,
        "model_name": args.model,
        "host": args.host,
        "prompt": args.prompt,
    }
    if args.max_image_dim is not None:
        kwargs["max_image_dim"] = args.max_image_dim

    try:
        description = describe_camera_scene(**kwargs)
    except CameraError as exc:
        print(f"Camera error: {exc}", file=sys.stderr)
        return 1
    except SceneError as exc:
        print(f"Scene analysis error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled by user.")
        return 1

    print(f"ZENO: {description}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
