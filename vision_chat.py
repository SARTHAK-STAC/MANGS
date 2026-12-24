"""Manual interactive text terminal interface for ZENO Vision Q&A."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from vision.assistant import VisionResponse, ZENOAssistant
from vision.scene import DEFAULT_OLLAMA_HOST, DEFAULT_VISION_MODEL

_EXIT_COMMANDS: frozenset[str] = frozenset({"exit", "quit", "bye"})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for manual text-triggered ZENO Vision Q&A."""
    parser = argparse.ArgumentParser(
        description="ZENO V2.1 — Manual text-driven visual Q&A interface."
    )
    parser.add_argument(
        "--camera-index",
        "--index",
        dest="camera_index",
        type=int,
        default=0,
        help="Camera device index to capture from on each question (default: 0).",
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
        "--vision-model",
        dest="vision_model",
        type=str,
        default=os.getenv("ZENO_VISION_MODEL", DEFAULT_VISION_MODEL),
        help=f"Local Ollama vision model name (default: {DEFAULT_VISION_MODEL}).",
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
        "--host",
        type=str,
        default=os.getenv("ZENO_OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
        help=f"Local Ollama server URL (default: {DEFAULT_OLLAMA_HOST}).",
    )
    parser.add_argument(
        "--max-image-dim",
        type=int,
        default=None,
        help="Optional max longest-edge size when encoding frames for VLM.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print structured detections, frame size, and timings after each response.",
    )
    return parser.parse_args(argv)


def _format_debug_details(response: VisionResponse) -> list[str]:
    """Build readable debug lines for detections and timings."""
    lines: list[str] = []
    if response.detections:
        lines.append(f"[debug] Detections ({response.object_count}):")
        for det in response.detections:
            lines.append(
                f"  - {det.label} ({det.confidence * 100:.0f}%) bbox={list(det.bbox)}"
            )
    else:
        lines.append("[debug] Detections (0): none")

    timings = response.timings
    yolo_s = "n/a" if timings.get("yolo_ms") is None else f"{timings['yolo_ms']:.1f}ms"
    vlm_s = "n/a" if timings.get("vlm_ms") is None else f"{timings['vlm_ms']:.1f}ms"
    tot_s = "n/a" if timings.get("total_ms") is None else f"{timings['total_ms']:.1f}ms"
    dims = (
        f"{response.frame_width}x{response.frame_height}"
        if response.frame_width is not None and response.frame_height is not None
        else "n/a"
    )
    lines.append(
        f"[debug] Frame: {dims} | YOLO: {yolo_s} | VLM: {vlm_s} | Total: {tot_s}"
    )
    return lines


def run_chat_loop(assistant: ZENOAssistant, debug: bool = False) -> int:
    """Run interactive terminal visual Q&A until exit, EOF, or Ctrl+C."""
    print("ZENO Vision Ready")
    if debug:
        print(
            f"[debug] model={assistant.vision_model} | "
            f"camera_index={assistant.camera_index} | "
            f"requested={assistant.width}x{assistant.height}"
        )
    print()

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nZENO: Goodbye.")
            break

        if not question:
            continue

        if question.lower() in _EXIT_COMMANDS:
            print("ZENO: Goodbye.")
            break

        response = assistant.ask(question)
        if response.success:
            print(f"ZENO: {response.answer}\n")
        else:
            print(f"ZENO: Sorry, I could not complete that visual request ({response.error}).\n")

        if debug:
            for line in _format_debug_details(response):
                print(line)
            print()

    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point managing one persistent ZENOAssistant session."""
    args = parse_args(argv)
    try:
        with ZENOAssistant(
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
            model_path=args.yolo_model,
            confidence=args.confidence,
            image_size=args.image_size,
            device=args.device,
            vision_model=args.vision_model,
            ollama_host=args.host,
            max_image_dim=args.max_image_dim,
        ) as assistant:
            return run_chat_loop(assistant, debug=args.debug)
    except Exception as exc:
        print(f"Initialization error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
