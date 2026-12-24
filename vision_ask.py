"""Standalone CLI for ZENO hybrid scene understanding (YOLO + local Qwen3-VL)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from vision import CameraError, DetectionError, SceneError
from vision.hybrid import analyze_camera_hybrid
from vision.scene import DEFAULT_OLLAMA_HOST, DEFAULT_VISION_MODEL


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for single-frame hybrid visual Q&A."""
    parser = argparse.ArgumentParser(
        description="ZENO Vision V2.0 Milestone 3 — hybrid YOLO + Qwen3-VL visual Q&A."
    )
    parser.add_argument(
        "--prompt",
        "--question",
        dest="prompt",
        type=str,
        default=None,
        help="Visual question about the captured frame (default: asks what is visible).",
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
        "--yolo-model",
        type=str,
        default="yolo11n.pt",
        help="Ultralytics YOLO model weights path/name (default: yolo11n.pt).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.40,
        help="YOLO minimum detection confidence in (0.0, 1.0] (default: 0.40).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=640,
        help="YOLO inference image size (default: 640).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="YOLO inference device (default: cpu).",
    )
    parser.add_argument(
        "--vision-model",
        "--model",
        dest="vision_model",
        type=str,
        default=os.getenv("ZENO_VISION_MODEL", DEFAULT_VISION_MODEL),
        help=f"Local Ollama vision-language model (default: {DEFAULT_VISION_MODEL}).",
    )
    parser.add_argument(
        "--max-image-dim",
        type=int,
        default=None,
        help="Optional maximum longest-edge pixel size when encoding frame for VLM (default: unscaled).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("ZENO_OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
        help=f"Local Ollama server URL (default: {DEFAULT_OLLAMA_HOST}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output including bounding boxes and timings.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Capture one frame, run YOLO + Qwen3-VL, print structured results, and exit."""
    args = parse_args(argv)

    kwargs = {
        "camera_index": args.camera_index,
        "width": args.width,
        "height": args.height,
        "question": args.prompt,
        "model_path": args.yolo_model,
        "confidence": args.confidence,
        "image_size": args.image_size,
        "device": args.device,
        "vision_model": args.vision_model,
        "ollama_host": args.host,
    }
    if args.max_image_dim is not None:
        kwargs["max_image_dim"] = args.max_image_dim

    try:
        result = analyze_camera_hybrid(**kwargs)
    except CameraError as exc:
        print(f"Camera error: {exc}", file=sys.stderr)
        return 1
    except DetectionError as exc:
        print(f"YOLO detection error: {exc}", file=sys.stderr)
        return 1
    except SceneError as exc:
        print(f"Vision reasoning error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled by user.")
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(f"ZENO: {result.answer}")
    if result.detections:
        print(f"Detections ({result.object_count}):")
        for det in result.detections:
            print(
                f"  - {det.label} ({det.confidence * 100:.0f}%) "
                f"bbox={list(det.bbox)}"
            )
    else:
        print("Detections (0): none")
    print(
        f"Frame: {result.frame_width}x{result.frame_height} | "
        f"YOLO: {result.yolo_ms:.0f}ms | VLM: {result.vlm_ms:.0f}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
