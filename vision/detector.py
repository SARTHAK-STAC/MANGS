"""Local Ultralytics YOLO object detection for ZENO Vision (Phase 2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

try:
    import cv2
except ImportError:  # pragma: no cover - handled gracefully at runtime
    cv2 = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:  # pragma: no cover - handled gracefully at runtime
    np = None  # type: ignore[assignment]


class DetectionError(RuntimeError):
    """Raised when detector configuration, frame validation, model load, or inference fails."""


@dataclass(frozen=True)
class Detection:
    """Structured representation of a single detected object."""

    label: str
    confidence: float
    class_id: int
    bbox: tuple[int, int, int, int]


_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 220, 140),
    (255, 180, 40),
    (80, 170, 255),
    (240, 110, 200),
    (120, 240, 240),
    (130, 140, 255),
)


def _require_cv2():
    """Return the cv2 module or raise DetectionError if opencv-python is missing."""
    if cv2 is None:
        raise DetectionError("opencv-python is not installed.")
    return cv2


def _validate_frame(frame: Any) -> Any:
    """Validate that frame is a non-empty 2D or 3D image array."""
    if frame is None:
        raise DetectionError("Invalid input frame: received None.")

    size = getattr(frame, "size", 0)
    shape = getattr(frame, "shape", None)
    if shape is None or size == 0:
        raise DetectionError("Invalid input frame: image is empty or missing shape.")

    if len(shape) not in (2, 3) or shape[0] <= 0 or shape[1] <= 0:
        raise DetectionError(f"Invalid input frame shape: {shape!r}.")

    if len(shape) == 3 and shape[2] not in (1, 3, 4):
        raise DetectionError(f"Invalid input frame channel count: {shape!r}.")

    return frame


def _resolve_class_name(names: Any, class_id: int) -> str:
    """Resolve a class ID into a readable label from Ultralytics names mapping."""
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _to_list(values: Any) -> list[Any]:
    """Convert a tensor/ndarray/sequence to a plain Python list."""
    if values is None:
        return []
    if hasattr(values, "tolist"):
        return list(values.tolist())
    return list(values)


class YOLODetector:
    """Lazy-loading local Ultralytics YOLO detector for CPU/device object detection."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence: float = 0.40,
        image_size: int = 640,
        device: str = "cpu",
    ) -> None:
        if not isinstance(model_path, str) or not model_path.strip():
            raise DetectionError("Model path must be a non-empty string.")

        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or math.isnan(float(confidence))
            or not (0.0 < float(confidence) <= 1.0)
        ):
            raise DetectionError(
                f"Invalid confidence {confidence!r}: must be a number in (0.0, 1.0]."
            )

        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
            raise DetectionError(
                f"Invalid image size {image_size!r}: must be a positive integer."
            )

        if not isinstance(device, str) or not device.strip():
            raise DetectionError("Device must be a non-empty string (e.g. 'cpu').")

        self.model_path = model_path.strip()
        self.confidence = float(confidence)
        self.image_size = image_size
        self.device = device.strip()
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        """Return True when the YOLO model has been loaded into memory."""
        return self._model is not None

    def load(self) -> None:
        """Load the Ultralytics YOLO model lazily."""
        if self._model is not None:
            return

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectionError(
                "ultralytics is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            self._model = YOLO(self.model_path)
        except Exception as exc:
            self._model = None
            raise DetectionError(
                f"Failed to load YOLO model '{self.model_path}': {exc}"
            ) from exc

    def detect(self, frame: Any) -> list[Detection]:
        """Run local object detection on a single validated image frame."""
        valid_frame = _validate_frame(frame)
        if self._model is None:
            self.load()

        try:
            results = self._model.predict(
                source=valid_frame,
                imgsz=self.image_size,
                conf=self.confidence,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            raise DetectionError(f"YOLO inference failed: {exc}") from exc

        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        names = getattr(result, "names", None)
        if names is None:
            names = getattr(self._model, "names", {})

        xyxy_list = _to_list(getattr(boxes, "xyxy", None))
        conf_list = _to_list(getattr(boxes, "conf", None))
        cls_list = _to_list(getattr(boxes, "cls", None))

        detections: list[Detection] = []
        for coords, conf_val, cls_val in zip(xyxy_list, conf_list, cls_list):
            if len(coords) < 4:
                continue
            x1, y1, x2, y2 = (int(round(float(v))) for v in coords[:4])
            class_id = int(round(float(cls_val)))
            score = float(conf_val)
            label = _resolve_class_name(names, class_id)
            detections.append(
                Detection(
                    label=label,
                    confidence=score,
                    class_id=class_id,
                    bbox=(x1, y1, x2, y2),
                )
            )

        return detections

    def annotate(self, frame: Any, detections: Sequence[Detection]) -> Any:
        """Draw bounding boxes, labels, and confidence percentages onto a copy of frame."""
        valid_frame = _validate_frame(frame)
        mod = _require_cv2()
        annotated = valid_frame.copy()

        height, width = int(annotated.shape[0]), int(annotated.shape[1])
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            color = _PALETTE[det.class_id % len(_PALETTE)]
            mod.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            tag = f"{det.label} {det.confidence * 100:.0f}%"
            text_y = y1 - 8 if y1 >= 24 else y1 + 18
            bg_top = max(0, text_y - 16)
            bg_bottom = min(height - 1, text_y + 4)
            bg_right = min(width - 1, x1 + max(80, len(tag) * 9 + 8))

            mod.rectangle(annotated, (x1, bg_top), (bg_right, bg_bottom), color, -1)
            mod.putText(
                annotated,
                tag,
                (x1 + 4, text_y),
                mod.FONT_HERSHEY_SIMPLEX,
                0.5,
                (15, 15, 15),
                1,
                mod.LINE_AA,
            )

        return annotated

    def close(self) -> None:
        """Release model references cleanly."""
        self._model = None

    def __enter__(self) -> YOLODetector:
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
