"""MANGS integration service for text-triggered visual question answering."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

from vision.detector import Detection
from vision.hybrid import HybridSceneAnalyzer, HybridSceneResult
from vision.scene import DEFAULT_VISION_MODEL, SceneError, _validate_prompt


def _serialize_detection(det: Detection) -> dict[str, Any]:
    """Serialize a YOLO Detection while preserving label, score, class_id, and bbox."""
    return {
        "label": det.label,
        "confidence": round(det.confidence, 4),
        "class_id": det.class_id,
        "bbox": list(det.bbox),
    }


def _round_timing(value: float | None, digits: int = 1) -> float | None:
    """Round a timing metric when available, leaving missing timings as None."""
    return None if value is None else round(float(value), digits)


@dataclass(frozen=True)
class VisionResponse:
    """Structured response returned by ZENOAssistant.ask()."""

    success: bool
    question: str
    answer: str | None
    object_count: int
    detections: tuple[Detection, ...]
    timings: dict[str, float | None]
    error: str | None = None
    detected_labels: tuple[str, ...] = ()
    frame_width: int | None = None
    frame_height: int | None = None
    raw_result: HybridSceneResult | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the vision response into a JSON-compatible dictionary."""
        return {
            "success": self.success,
            "question": self.question,
            "answer": self.answer,
            "object_count": self.object_count,
            "detected_labels": list(self.detected_labels),
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "detections": [_serialize_detection(det) for det in self.detections],
            "timings": {
                "yolo_ms": _round_timing(self.timings.get("yolo_ms")),
                "vlm_ms": _round_timing(self.timings.get("vlm_ms")),
                "total_ms": _round_timing(self.timings.get("total_ms")),
            },
            "error": self.error,
        }


class ZENOAssistant:
    """Stateful, text-driven visual Q&A interface backed by one HybridSceneAnalyzer."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int | None = 1280,
        height: int | None = 720,
        model_path: str = "yolo11n.pt",
        confidence: float = 0.40,
        image_size: int = 640,
        device: str = "cpu",
        vision_model: str | None = None,
        ollama_host: str | None = None,
        max_image_dim: int | None = None,
        analyzer: HybridSceneAnalyzer | None = None,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._owns_analyzer = analyzer is None
        self._analyzer = analyzer or HybridSceneAnalyzer(
            model_path=model_path,
            confidence=confidence,
            image_size=image_size,
            device=device,
            vision_model=vision_model,
            ollama_host=ollama_host,
            release_detector_after_detect=False,
            max_image_dim=max_image_dim,
        )
        self._lock = threading.RLock()
        self._closed = False

    @property
    def is_closed(self) -> bool:
        """Return True once close() has been called on this assistant."""
        return self._closed

    @property
    def vision_model(self) -> str:
        """Return the configured local Ollama vision model name."""
        describer = getattr(self._analyzer, "describer", None)
        return getattr(describer, "model_name", DEFAULT_VISION_MODEL)

    @property
    def analyzer(self) -> HybridSceneAnalyzer:
        """Expose the underlying persistent HybridSceneAnalyzer."""
        return self._analyzer

    def ask(self, question: str | None = None) -> VisionResponse:
        """Capture one frame, run hybrid vision reasoning, release camera, and return VisionResponse."""
        with self._lock:
            if self._closed:
                raise SceneError(
                    "ZENOAssistant is closed and cannot process further visual requests."
                )

            raw_question = "" if question is None else str(question).strip()
            try:
                resolved_question = _validate_prompt(question)
            except SceneError as exc:
                return VisionResponse(
                    success=False,
                    question=raw_question,
                    answer=None,
                    object_count=0,
                    detections=(),
                    timings={"yolo_ms": None, "vlm_ms": None, "total_ms": None},
                    error=f"{type(exc).__name__}: {exc}",
                )

            t_start = time.perf_counter()
            try:
                result = self._analyzer.analyze_camera(
                    camera_index=self.camera_index,
                    width=self.width,
                    height=self.height,
                    question=resolved_question,
                )
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                return VisionResponse(
                    success=False,
                    question=resolved_question,
                    answer=None,
                    object_count=0,
                    detections=(),
                    timings={
                        "yolo_ms": None,
                        "vlm_ms": None,
                        "total_ms": round(elapsed_ms, 1),
                    },
                    error=f"{type(exc).__name__}: {exc}",
                )

            total_ms = (time.perf_counter() - t_start) * 1000.0
            return VisionResponse(
                success=True,
                question=result.question,
                answer=result.answer,
                object_count=result.object_count,
                detections=result.detections,
                timings={
                    "yolo_ms": round(result.yolo_ms, 1),
                    "vlm_ms": round(result.vlm_ms, 1),
                    "total_ms": round(total_ms, 1),
                },
                error=None,
                detected_labels=result.detected_labels,
                frame_width=result.frame_width,
                frame_height=result.frame_height,
                raw_result=result,
            )

    def close(self) -> None:
        """Close the owned HybridSceneAnalyzer once (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._owns_analyzer:
                self._analyzer.close()

    def __enter__(self) -> ZENOAssistant:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
