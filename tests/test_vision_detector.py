"""Unit tests for ZENO Vision Phase 2 YOLO object detection (mocked model & webcam)."""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import vision
import vision_detect
from vision.camera import CameraFrame
from vision.detector import Detection, DetectionError, YOLODetector


class TestYOLODetector(unittest.TestCase):
    def test_detector_init_does_not_load_model(self) -> None:
        with patch("ultralytics.YOLO") as mock_yolo:
            detector = YOLODetector(model_path="yolo11n.pt", confidence=0.40, image_size=640, device="cpu")
            self.assertFalse(detector.is_loaded)
            mock_yolo.assert_not_called()

    def test_lazy_model_loading(self) -> None:
        fake_model = MagicMock()
        fake_result = MagicMock()
        fake_result.boxes = None
        fake_model.predict.return_value = [fake_result]

        with patch("ultralytics.YOLO", return_value=fake_model) as mock_yolo:
            detector = YOLODetector()
            self.assertFalse(detector.is_loaded)
            mock_yolo.assert_not_called()

            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            detections = detector.detect(frame)
            self.assertEqual(detections, [])
            self.assertTrue(detector.is_loaded)
            mock_yolo.assert_called_once_with("yolo11n.pt")

            # Subsequent detect reuses loaded model
            detector.detect(frame)
            mock_yolo.assert_called_once()

    def test_invalid_confidence_raises(self) -> None:
        for bad_conf in (0.0, -0.2, 1.01, float("nan"), True, "0.4"):
            with self.assertRaises(DetectionError, msg=f"Should reject {bad_conf!r}"):
                YOLODetector(confidence=bad_conf)  # type: ignore[arg-type]

    def test_invalid_image_size_raises(self) -> None:
        for bad_size in (0, -640, 640.5, True, "640"):
            with self.assertRaises(DetectionError, msg=f"Should reject {bad_size!r}"):
                YOLODetector(image_size=bad_size)  # type: ignore[arg-type]

    def test_invalid_input_frame_raises(self) -> None:
        detector = YOLODetector()
        for bad_frame in (
            None,
            np.array([], dtype=np.uint8),
            np.zeros((0, 640, 3), dtype=np.uint8),
            np.zeros((480,), dtype=np.uint8),
            np.zeros((480, 640, 5), dtype=np.uint8),
        ):
            with self.assertRaises(DetectionError):
                detector.detect(bad_frame)

    def test_successful_single_object_detection(self) -> None:
        fake_boxes = MagicMock()
        fake_boxes.xyxy = np.array([[10.4, 20.6, 110.2, 220.8]])
        fake_boxes.conf = np.array([0.87])
        fake_boxes.cls = np.array([0.0])

        fake_result = MagicMock()
        fake_result.boxes = fake_boxes
        fake_result.names = {0: "person"}

        fake_model = MagicMock()
        fake_model.predict.return_value = [fake_result]

        with patch("ultralytics.YOLO", return_value=fake_model):
            detector = YOLODetector(confidence=0.40, image_size=640, device="cpu")
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            detections = detector.detect(frame)

        self.assertEqual(len(detections), 1)
        det = detections[0]
        self.assertEqual(det.label, "person")
        self.assertAlmostEqual(det.confidence, 0.87, places=4)
        self.assertEqual(det.class_id, 0)
        self.assertEqual(det.bbox, (10, 21, 110, 221))
        fake_model.predict.assert_called_once_with(
            source=frame, imgsz=640, conf=0.40, device="cpu", verbose=False
        )

    def test_multiple_object_detection(self) -> None:
        fake_boxes = MagicMock()
        fake_boxes.xyxy = np.array([[5, 5, 50, 50], [100, 120, 300, 400]])
        fake_boxes.conf = np.array([0.92, 0.64])
        fake_boxes.cls = np.array([0, 41])

        fake_result = MagicMock()
        fake_result.boxes = fake_boxes
        fake_result.names = {0: "person", 41: "cup"}

        fake_model = MagicMock()
        fake_model.predict.return_value = [fake_result]

        with patch("ultralytics.YOLO", return_value=fake_model):
            detector = YOLODetector()
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            detections = detector.detect(frame)

        self.assertEqual([d.label for d in detections], ["person", "cup"])
        self.assertEqual([d.class_id for d in detections], [0, 41])
        self.assertEqual(detections[1].bbox, (100, 120, 300, 400))

    def test_annotation_draws_boxes_and_preserves_original_frame(self) -> None:
        original = np.zeros((240, 320, 3), dtype=np.uint8)
        snapshot = original.copy()
        detections = [
            Detection(label="cup", confidence=0.75, class_id=41, bbox=(40, 50, 140, 180))
        ]

        detector = YOLODetector()
        annotated = detector.annotate(original, detections)

        self.assertTrue(np.array_equal(original, snapshot))
        self.assertIsNot(annotated, original)
        self.assertFalse(np.array_equal(annotated, original))

    def test_model_loading_failure_raises_detection_error(self) -> None:
        with patch("ultralytics.YOLO", side_effect=RuntimeError("weights missing")):
            detector = YOLODetector(model_path="missing.pt")
            with self.assertRaises(DetectionError) as ctx:
                detector.load()
            self.assertIn("Failed to load YOLO model", str(ctx.exception))
            self.assertFalse(detector.is_loaded)

    def test_inference_failure_raises_detection_error(self) -> None:
        fake_model = MagicMock()
        fake_model.predict.side_effect = RuntimeError("cpu tensor error")
        with patch("ultralytics.YOLO", return_value=fake_model):
            detector = YOLODetector()
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            with self.assertRaises(DetectionError) as ctx:
                detector.detect(frame)
            self.assertIn("YOLO inference failed", str(ctx.exception))

    def test_detector_close_releases_model_reference(self) -> None:
        fake_model = MagicMock()
        with patch("ultralytics.YOLO", return_value=fake_model):
            detector = YOLODetector()
            detector.load()
            self.assertTrue(detector.is_loaded)
            detector.close()
            self.assertFalse(detector.is_loaded)
            # Idempotent second close
            detector.close()
            self.assertFalse(detector.is_loaded)

    def test_vision_init_exports_phase1_and_phase2(self) -> None:
        self.assertIs(vision.YOLODetector, YOLODetector)
        self.assertIs(vision.DetectionError, DetectionError)
        self.assertIs(vision.Detection, Detection)
        self.assertTrue(hasattr(vision, "WebcamCamera"))


class TestVisionDetectCLI(unittest.TestCase):
    def test_cli_arg_parsing_defaults_and_overrides(self) -> None:
        defaults = vision_detect.parse_args([])
        self.assertEqual(defaults.camera_index, 0)
        self.assertEqual(defaults.width, 1280)
        self.assertEqual(defaults.height, 720)
        self.assertEqual(defaults.model, "yolo11n.pt")
        self.assertAlmostEqual(defaults.confidence, 0.40)
        self.assertEqual(defaults.image_size, 640)
        self.assertEqual(defaults.device, "cpu")

        custom = vision_detect.parse_args(
            [
                "--index",
                "2",
                "--width",
                "1920",
                "--height",
                "1080",
                "--confidence",
                "0.55",
                "--image-size",
                "640",
                "--model",
                "yolo11s.pt",
            ]
        )
        self.assertEqual(custom.camera_index, 2)
        self.assertEqual(custom.width, 1920)
        self.assertEqual(custom.height, 1080)
        self.assertAlmostEqual(custom.confidence, 0.55)
        self.assertEqual(custom.image_size, 640)
        self.assertEqual(custom.model, "yolo11s.pt")

    def test_cli_lifecycle_hud_actual_dimensions_and_q_cleanup(self) -> None:
        # Simulate camera returning 1280x720 even when 1920x1080 was requested
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        cam_frame = CameraFrame(
            image=img, width=1280, height=720, fps=28.5, frame_number=1, capture_ms=12.0
        )

        fake_cam = MagicMock()
        fake_cam.width = 1280
        fake_cam.height = 720
        fake_cam.max_consecutive_failures = 10
        fake_cam.read_frame.return_value = cam_frame

        fake_detector = MagicMock()
        fake_detector.detect.return_value = [
            Detection(label="person", confidence=0.91, class_id=0, bbox=(10, 10, 100, 200))
        ]
        fake_detector.annotate.return_value = img.copy()

        fake_cv2 = MagicMock()
        fake_cv2.WINDOW_NORMAL = 0
        fake_cv2.WND_PROP_VISIBLE = 4
        fake_cv2.FONT_HERSHEY_SIMPLEX = 0
        fake_cv2.LINE_AA = 16
        fake_cv2.waitKey.return_value = ord("q")
        fake_cv2.getWindowProperty.return_value = 1.0

        with patch.object(vision_detect, "WebcamCamera", return_value=fake_cam) as mock_cam_cls, patch.object(
            vision_detect, "YOLODetector", return_value=fake_detector
        ) as mock_det_cls, patch.object(vision_detect, "cv2", fake_cv2):
            rc = vision_detect.run_detection(camera_index=1, width=1920, height=1080, image_size=640)

        self.assertEqual(rc, 0)
        mock_cam_cls.assert_called_once_with(camera_index=1, width=1920, height=1080)
        mock_det_cls.assert_called_once_with(
            model_path="yolo11n.pt", confidence=0.40, image_size=640, device="cpu"
        )
        fake_cam.open.assert_called_once()
        fake_detector.load.assert_called_once()
        fake_detector.detect.assert_called_once()
        fake_cv2.imshow.assert_called_once()
        hud_calls = [c[0][1] for c in fake_cv2.putText.call_args_list]
        self.assertTrue(
            any(
                "ZENO Vision | Cam 1: LIVE | 1280x720" in text
                and "Cap:" in text
                and "Infer:" in text
                and "Press Q to close" in text
                for text in hud_calls
            ),
            hud_calls,
        )
        self.assertTrue(any("Objects: 1 | Labels: person" in text for text in hud_calls), hud_calls)
        fake_cam.release.assert_called_once()
        fake_detector.close.assert_called_once()
        fake_cv2.destroyAllWindows.assert_called_once()

    def test_cli_cleans_up_when_detection_raises(self) -> None:
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        cam_frame = CameraFrame(
            image=img, width=1920, height=1080, fps=30.0, frame_number=1, capture_ms=15.0
        )

        fake_cam = MagicMock()
        fake_cam.width = 1920
        fake_cam.height = 1080
        fake_cam.max_consecutive_failures = 10
        fake_cam.read_frame.return_value = cam_frame

        fake_detector = MagicMock()
        fake_detector.detect.side_effect = DetectionError("boom")

        fake_cv2 = MagicMock()
        err = io.StringIO()
        with patch.object(vision_detect, "WebcamCamera", return_value=fake_cam), patch.object(
            vision_detect, "YOLODetector", return_value=fake_detector
        ), patch.object(vision_detect, "cv2", fake_cv2), contextlib.redirect_stderr(err):
            rc = vision_detect.run_detection(camera_index=0)

        self.assertEqual(rc, 1)
        self.assertIn("boom", err.getvalue())
        fake_cam.release.assert_called_once()
        fake_detector.close.assert_called_once()
        fake_cv2.destroyAllWindows.assert_called_once()

    def test_cli_rejects_invalid_resolution_before_opening_camera(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = vision_detect.run_detection(camera_index=0, width=-1, height=1080)
        self.assertEqual(rc, 1)
        self.assertIn("Invalid capture width", err.getvalue())


if __name__ == "__main__":
    unittest.main()
