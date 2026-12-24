"""Hybrid scene understanding combining local YOLO detections and Ollama Qwen3-VL."""

from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass
from typing import Any, Sequence

from vision.camera import CameraFrame, WebcamCamera
from vision.detector import Detection, YOLODetector
from vision.scene import (
    DEFAULT_SCENE_PROMPT,
    SceneDescriber,
    SceneError,
    _validate_prompt,
)


@dataclass(frozen=True)
class HybridSceneResult:
    """Structured result from single-frame YOLO detection + Qwen3-VL reasoning."""

    answer: str
    question: str
    detections: tuple[Detection, ...]
    object_count: int
    detected_labels: tuple[str, ...]
    frame_width: int
    frame_height: int
    yolo_ms: float
    vlm_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the hybrid scene result into a JSON-compatible dictionary."""
        return {
            "answer": self.answer,
            "question": self.question,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "object_count": self.object_count,
            "detected_labels": list(self.detected_labels),
            "detections": [
                {
                    "label": det.label,
                    "confidence": round(det.confidence, 4),
                    "class_id": det.class_id,
                    "bbox": list(det.bbox),
                }
                for det in self.detections
            ],
            "yolo_ms": round(self.yolo_ms, 1),
            "vlm_ms": round(self.vlm_ms, 1),
        }


def build_hybrid_prompt(question: str, detections: Sequence[Detection]) -> str:
    """Combine a user visual question with supplemental, non-authoritative YOLO hints."""
    cleaned_question = _validate_prompt(question)

    if detections:
        hint_lines = [
            f"- {det.label} (confidence {det.confidence * 100:.0f}%, bbox={list(det.bbox)})"
            for det in detections
        ]
        hints_block = "\n".join(hint_lines)
        supplement = (
            "Supplemental local object-detector hints (may contain false positives or miss objects; "
            "verify everything directly against the image):\n"
            f"{hints_block}"
        )
    else:
        supplement = (
            "Supplemental local object-detector hints: no objects were detected above the "
            "confidence threshold. Rely directly on the image."
        )

    return (
        f"Question: {cleaned_question}\n\n"
        f"{supplement}\n\n"
        "Instructions: Answer the question directly in 1 to 2 clear sentences using only what is "
        "visibly confirmed in the image. Treat detector hints as suggestions only, not as guaranteed "
        "truth. If something is unclear or not visible, state that honestly and never invent objects "
        "or activities."
    )


class HybridSceneAnalyzer:
    """Runs local YOLO detection and local Qwen3-VL reasoning on a single frame."""

    def __init__(
        self,
        detector: YOLODetector | None = None,
        describer: SceneDescriber | None = None,
        model_path: str = "yolo11n.pt",
        confidence: float = 0.40,
        image_size: int = 640,
        device: str = "cpu",
        vision_model: str | None = None,
        ollama_host: str | None = None,
        release_detector_after_detect: bool = False,
        max_image_dim: int | None = None,
    ) -> None:
        self._owns_detector = detector is None
        self._owns_describer = describer is None
        self._release_detector_after_detect = bool(release_detector_after_detect)
        self._detector_released = False
        self._describer_verified = False
        self._closed = False
        self._lock = threading.RLock()
        self.detector = detector or YOLODetector(
            model_path=model_path,
            confidence=confidence,
            image_size=image_size,
            device=device,
        )
        self.describer = describer or SceneDescriber(
            model_name=vision_model,
            host=ollama_host,
            max_image_dim=max_image_dim,
        )

    @property
    def is_closed(self) -> bool:
        """Return True once close() has been called on this analyzer."""
        return self._closed

    def _ensure_describer_available(self) -> None:
        """Verify Ollama model availability once per analyzer lifecycle unless unverified."""
        if self._describer_verified and getattr(self.describer, "_verified", True):
            return
        self.describer.check_availability()
        self._describer_verified = True

    def _release_owned_detector(self) -> None:
        """Close the owned YOLO detector once and force garbage collection."""
        if not self._owns_detector or self._detector_released:
            return
        try:
            self.detector.close()
        finally:
            self._detector_released = True
            gc.collect()

    def close(self) -> None:
        """Release owned detector and VLM HTTP session resources exactly once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._release_owned_detector()
            finally:
                if self._owns_describer:
                    self.describer.close()

    def __enter__(self) -> HybridSceneAnalyzer:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def analyze_frame(self, frame: Any, question: str | None = None) -> HybridSceneResult:
        """Run YOLO detection and Qwen3-VL reasoning on the same validated image frame."""
        resolved_question = _validate_prompt(question)

        with self._lock:
            if self._closed:
                raise SceneError("HybridSceneAnalyzer is closed.")

            self._ensure_describer_available()

            self._detector_released = False
            try:
                t_yolo = time.perf_counter()
                detections_list = self.detector.detect(frame)
                yolo_ms = (time.perf_counter() - t_yolo) * 1000.0
            finally:
                if self._release_detector_after_detect:
                    self._release_owned_detector()

            hybrid_prompt = build_hybrid_prompt(resolved_question, detections_list)

            t_vlm = time.perf_counter()
            answer = self.describer.describe_frame(frame, prompt=hybrid_prompt)
            vlm_ms = (time.perf_counter() - t_vlm) * 1000.0

        shape = getattr(frame, "shape", (0, 0))
        height = int(shape[0]) if len(shape) >= 2 else 0
        width = int(shape[1]) if len(shape) >= 2 else 0
        ordered_labels = tuple(dict.fromkeys(det.label for det in detections_list))

        return HybridSceneResult(
            answer=answer,
            question=resolved_question,
            detections=tuple(detections_list),
            object_count=len(detections_list),
            detected_labels=ordered_labels,
            frame_width=width,
            frame_height=height,
            yolo_ms=yolo_ms,
            vlm_ms=vlm_ms,
        )

    def analyze_camera(
        self,
        camera_index: int = 0,
        width: int | None = 1280,
        height: int | None = 720,
        question: str | None = None,
    ) -> HybridSceneResult:
        """Capture exactly one webcam frame, release the camera, and run hybrid analysis."""
        resolved_question = _validate_prompt(question)

        with self._lock:
            if self._closed:
                raise SceneError("HybridSceneAnalyzer is closed.")

            self._ensure_describer_available()

            camera = WebcamCamera(camera_index=camera_index, width=width, height=height)
            try:
                camera.open()
                cam_frame = camera.initial_frame
                if not isinstance(cam_frame, CameraFrame):
                    cam_frame = camera.read_frame()
            finally:
                camera.release()

            return self.analyze_frame(cam_frame.image, question=resolved_question)


def analyze_camera_hybrid(
    camera_index: int = 0,
    width: int | None = 1280,
    height: int | None = 720,
    question: str | None = DEFAULT_SCENE_PROMPT,
    model_path: str = "yolo11n.pt",
    confidence: float = 0.40,
    image_size: int = 640,
    device: str = "cpu",
    vision_model: str | None = None,
    ollama_host: str | None = None,
    release_detector_after_detect: bool = True,
    max_image_dim: int | None = None,
) -> HybridSceneResult:
    """Convenience wrapper to run a single-frame hybrid query and release all resources."""
    with HybridSceneAnalyzer(
        model_path=model_path,
        confidence=confidence,
        image_size=image_size,
        device=device,
        vision_model=vision_model,
        ollama_host=ollama_host,
        release_detector_after_detect=release_detector_after_detect,
        max_image_dim=max_image_dim,
    ) as analyzer:
        return analyzer.analyze_camera(
            camera_index=camera_index,
            width=width,
            height=height,
            question=question,
        )
