"""Standalone real-time YOLO object detection CLI for ZENO Vision (Phase 2)."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

try:
    import cv2
except ImportError:  # pragma: no cover - handled gracefully at runtime
    cv2 = None  # type: ignore[assignment]

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from vision import CameraError, WebcamCamera
from vision.detector import Detection, DetectionError, YOLODetector


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for real-time YOLO webcam object detection."""
    parser = argparse.ArgumentParser(
        description="ZENO Vision Phase 2 — local real-time YOLO object detection."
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
        default="yolo11n.pt",
        help="Ultralytics YOLO model weights path/name (default: yolo11n.pt).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.40,
        help="Minimum detection confidence threshold in (0.0, 1.0] (default: 0.40).",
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
        help="Inference device (default: cpu).",
    )
    return parser.parse_args(argv)


def _format_label_summary(detections: Sequence[Detection], max_items: int = 4) -> str:
    """Format detected object labels concisely for the HUD overlay."""
    if not detections:
        return "none"
    counts = Counter(det.label for det in detections)
    parts = [
        f"{label}({count})" if count > 1 else label
        for label, count in counts.most_common(max_items)
    ]
    if len(counts) > max_items:
        parts.append(f"+{len(counts) - max_items} more")
    return ", ".join(parts)


def draw_detection_hud(
    image,
    camera_index: int,
    frame_width: int,
    frame_height: int,
    capture_fps: float,
    inference_fps: float,
    capture_ms: float,
    inference_ms: float,
    detections: Sequence[Detection],
):
    """Draw the ZENO Vision HUD with actual dimensions, capture/inference FPS, and labels."""
    if cv2 is None:
        raise DetectionError("opencv-python is not installed.")

    height, width = int(image.shape[0]), int(image.shape[1])
    hud_image = image.copy()
    labels_text = _format_label_summary(detections)

    line1 = (
        f"ZENO Vision | Cam {camera_index}: LIVE | {frame_width}x{frame_height} | "
        f"Cap: {capture_fps:.1f} FPS ({capture_ms:.0f}ms) | "
        f"Infer: {inference_fps:.1f} FPS ({inference_ms:.0f}ms) | Press Q to close"
    )
    line2 = f"Objects: {len(detections)} | Labels: {labels_text}"

    banner_height = 54
    cv2.rectangle(hud_image, (0, 0), (width, min(height, banner_height)), (20, 20, 20), -1)
    cv2.putText(
        hud_image,
        line1,
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 255, 160),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        hud_image,
        line2,
        (10, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return hud_image


def run_detection(
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    model_path: str = "yolo11n.pt",
    confidence: float = 0.40,
    image_size: int = 640,
    device: str = "cpu",
    window_name: str = "ZENO Vision - YOLO Detection",
) -> int:
    """Open the webcam at requested resolution, run YOLO detection, and clean up safely."""
    if cv2 is None:
        print("Vision error: opencv-python is not installed.", file=sys.stderr)
        return 1

    try:
        detector = YOLODetector(
            model_path=model_path,
            confidence=confidence,
            image_size=image_size,
            device=device,
        )
        camera = WebcamCamera(camera_index=camera_index, width=width, height=height)
    except (CameraError, DetectionError) as exc:
        print(f"Initialization error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Opening camera index {camera_index} "
        f"(requested={width}x{height}, model={model_path}, conf={confidence:.2f}, "
        f"imgsz={image_size}, device={device})..."
    )

    try:
        camera.open()
        if (camera.width, camera.height) != (width, height):
            print(
                f"Requested {width}x{height}; camera fell back to actual capture resolution "
                f"{camera.width}x{camera.height}."
            )
        else:
            print(f"Actual camera capture resolution: {camera.width}x{camera.height}")
        print("Loading YOLO model locally (this may download weights on first run)...")
        detector.load()
        print("ZENO Vision detection LIVE. Press 'Q' in the window or Ctrl+C to exit.")

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        smoothed_infer_fps = 0.0
        smoothed_infer_ms = 0.0
        smoothed_cap_ms = 0.0
        consecutive_failures = 0

        while True:
            try:
                cam_frame = camera.read_frame()
                consecutive_failures = 0
            except CameraError as exc:
                consecutive_failures += 1
                if consecutive_failures >= camera.max_consecutive_failures:
                    print(f"Camera stream lost: {exc}", file=sys.stderr)
                    return 1
                time.sleep(0.05)
                continue

            smoothed_cap_ms = (
                cam_frame.capture_ms
                if smoothed_cap_ms == 0.0
                else (0.85 * smoothed_cap_ms + 0.15 * cam_frame.capture_ms)
            )

            t_start = time.perf_counter()
            detections = detector.detect(cam_frame.image)
            infer_elapsed = time.perf_counter() - t_start
            infer_ms = infer_elapsed * 1000.0
            smoothed_infer_ms = (
                infer_ms
                if smoothed_infer_ms == 0.0
                else (0.85 * smoothed_infer_ms + 0.15 * infer_ms)
            )
            if infer_elapsed > 0:
                inst_fps = 1.0 / infer_elapsed
                smoothed_infer_fps = (
                    inst_fps
                    if smoothed_infer_fps == 0.0
                    else (0.85 * smoothed_infer_fps + 0.15 * inst_fps)
                )

            annotated = detector.annotate(cam_frame.image, detections)
            display = draw_detection_hud(
                annotated,
                camera_index=camera_index,
                frame_width=cam_frame.width,
                frame_height=cam_frame.height,
                capture_fps=cam_frame.fps,
                inference_fps=smoothed_infer_fps,
                capture_ms=smoothed_cap_ms,
                inference_ms=smoothed_infer_ms,
                detections=detections,
            )
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                print("Closing detection window (Q pressed).")
                break

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("Closing detection window (window closed).")
                break

    except KeyboardInterrupt:
        print("\nClosing detection (Ctrl+C).")
    except (CameraError, DetectionError) as exc:
        print(f"Vision error: {exc}", file=sys.stderr)
        return 1
    finally:
        camera.release()
        detector.close()
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except (Exception, KeyboardInterrupt):
            pass
        print("Camera released, detector closed, and OpenCV windows destroyed.")

    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ZENO Vision YOLO object detection."""
    args = parse_args(argv)
    return run_detection(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        model_path=args.model,
        confidence=args.confidence,
        image_size=args.image_size,
        device=args.device,
    )


if __name__ == "__main__":
    raise SystemExit(main())
