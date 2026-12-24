"""ZENO Vision: webcam capture, YOLO detection, local VLM, and hybrid scene analysis."""

from __future__ import annotations

from vision.assistant import (
    VisionResponse,
    ZENOAssistant,
)
from vision.camera import (
    CameraError,
    CameraFrame,
    WebcamCamera,
    probe_cameras,
    run_webcam_preview,
)
from vision.detector import (
    Detection,
    DetectionError,
    YOLODetector,
)
from vision.hybrid import (
    HybridSceneAnalyzer,
    HybridSceneResult,
    analyze_camera_hybrid,
    build_hybrid_prompt,
)
from vision.router import (
    IntentClassification,
    RouteResult,
    VisionRouter,
    classify_visual_intent,
)
from vision.scene import (
    SceneDescriber,
    SceneError,
    describe_camera_scene,
    encode_frame_to_base64,
)

__all__ = [
    "CameraError",
    "CameraFrame",
    "Detection",
    "DetectionError",
    "HybridSceneAnalyzer",
    "HybridSceneResult",
    "IntentClassification",
    "RouteResult",
    "SceneDescriber",
    "SceneError",
    "VisionResponse",
    "VisionRouter",
    "WebcamCamera",
    "YOLODetector",
    "ZENOAssistant",
    "analyze_camera_hybrid",
    "build_hybrid_prompt",
    "classify_visual_intent",
    "describe_camera_scene",
    "encode_frame_to_base64",
    "probe_cameras",
    "run_webcam_preview",
]
