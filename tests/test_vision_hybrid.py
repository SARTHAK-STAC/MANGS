"""Unit tests for ZENO Vision V2.0 Milestone 3 hybrid scene understanding."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import vision
import vision_ask
from vision import camera as cam_mod
from vision.camera import CameraError, CameraFrame
from vision.detector import Detection, DetectionError
from vision.hybrid import (
    HybridSceneAnalyzer,
    HybridSceneResult,
    analyze_camera_hybrid,
    build_hybrid_prompt,
)
from vision.scene import SceneError


class TestHybridSceneUnderstanding(unittest.TestCase):
    def test_init_is_lazy_and_vision_exports_present(self) -> None:
        mock_det = MagicMock()
        mock_desc = MagicMock()
        analyzer = HybridSceneAnalyzer(detector=mock_det, describer=mock_desc)
        mock_det.detect.assert_not_called()
        mock_desc.check_availability.assert_not_called()
        mock_desc.describe_frame.assert_not_called()
        analyzer.close()
        self.assertIs(vision.HybridSceneAnalyzer, HybridSceneAnalyzer)
        self.assertIs(vision.HybridSceneResult, HybridSceneResult)

    def test_yolo_and_vlm_integration_returns_structured_result(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        detections = [
            Detection(label="person", confidence=0.92, class_id=0, bbox=(100, 50, 600, 700)),
            Detection(label="laptop", confidence=0.81, class_id=63, bbox=(300, 350, 800, 680)),
        ]

        mock_det = MagicMock()
        mock_det.detect.return_value = detections
        mock_desc = MagicMock()
        mock_desc.describe_frame.return_value = "A person is sitting at a desk in front of a laptop."

        analyzer = HybridSceneAnalyzer(detector=mock_det, describer=mock_desc)
        result = analyzer.analyze_frame(frame, question="What is on my desk?")

        mock_desc.check_availability.assert_called_once()
        mock_det.detect.assert_called_once_with(frame)
        mock_desc.describe_frame.assert_called_once()
        sent_frame = mock_desc.describe_frame.call_args.args[0]
        self.assertIs(sent_frame, frame)
        sent_prompt = mock_desc.describe_frame.call_args.kwargs["prompt"]
        self.assertIn("Question: What is on my desk?", sent_prompt)
        self.assertIn("person (confidence 92%, bbox=[100, 50, 600, 700])", sent_prompt)
        self.assertIn("supplemental", sent_prompt.lower())
        self.assertIn("never invent objects or activities", sent_prompt.lower())

        self.assertEqual(result.answer, "A person is sitting at a desk in front of a laptop.")
        self.assertEqual(result.object_count, 2)
        self.assertEqual(result.detected_labels, ("person", "laptop"))
        self.assertEqual(result.frame_width, 1280)
        self.assertEqual(result.frame_height, 720)
        as_dict = result.to_dict()
        self.assertEqual(as_dict["detections"][0]["bbox"], [100, 50, 600, 700])
        self.assertEqual(as_dict["detections"][1]["label"], "laptop")

    def test_empty_yolo_detections_still_runs_vlm_with_non_authoritative_prompt(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_det = MagicMock()
        mock_det.detect.return_value = []
        mock_desc = MagicMock()
        mock_desc.describe_frame.return_value = "I see an empty wooden desk surface."

        analyzer = HybridSceneAnalyzer(detector=mock_det, describer=mock_desc)
        result = analyzer.analyze_frame(frame, question="What do you see?")

        self.assertEqual(result.object_count, 0)
        self.assertEqual(result.detections, ())
        self.assertEqual(result.detected_labels, ())
        self.assertEqual(result.answer, "I see an empty wooden desk surface.")
        prompt = build_hybrid_prompt("What do you see?", [])
        self.assertIn("no objects were detected", prompt)

    def test_custom_and_invalid_questions(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        analyzer = HybridSceneAnalyzer(detector=MagicMock(), describer=MagicMock())
        for bad in ("", "   ", "\n"):
            with self.assertRaises(SceneError):
                analyzer.analyze_frame(frame, question=bad)

    def test_model_failures_propagate_cleanly(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # YOLO failure
        bad_det = MagicMock()
        bad_det.detect.side_effect = DetectionError("YOLO weights missing")
        ok_desc = MagicMock()
        analyzer1 = HybridSceneAnalyzer(detector=bad_det, describer=ok_desc)
        with self.assertRaises(DetectionError):
            analyzer1.analyze_frame(frame, question="What is visible?")
        ok_desc.describe_frame.assert_not_called()

        # VLM failure
        ok_det = MagicMock()
        ok_det.detect.return_value = []
        bad_desc = MagicMock()
        bad_desc.describe_frame.side_effect = SceneError("Ollama timed out")
        analyzer2 = HybridSceneAnalyzer(detector=ok_det, describer=bad_desc)
        with self.assertRaises(SceneError):
            analyzer2.analyze_frame(frame, question="What is visible?")

    def test_camera_capture_and_cleanup_on_success_and_failures(self) -> None:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        cam_frame = CameraFrame(image=img, width=1280, height=720, fps=30.0, frame_number=1)

        # Success
        fake_cam_ok = MagicMock()
        fake_cam_ok.read_frame.return_value = cam_frame
        mock_det = MagicMock()
        mock_det.detect.return_value = []
        mock_desc = MagicMock()
        mock_desc.describe_frame.return_value = "Clear view."

        with patch("vision.hybrid.WebcamCamera", return_value=fake_cam_ok):
            res = HybridSceneAnalyzer(detector=mock_det, describer=mock_desc).analyze_camera(
                camera_index=0, width=1280, height=720, question="Describe this."
            )
        self.assertEqual(res.answer, "Clear view.")
        fake_cam_ok.open.assert_called_once()
        fake_cam_ok.read_frame.assert_called_once()
        fake_cam_ok.release.assert_called_once()

        # Camera read error -> released
        fake_cam_err = MagicMock()
        fake_cam_err.read_frame.side_effect = CameraError("camera busy")
        with patch("vision.hybrid.WebcamCamera", return_value=fake_cam_err):
            with self.assertRaises(CameraError):
                HybridSceneAnalyzer(detector=mock_det, describer=mock_desc).analyze_camera(
                    camera_index=1
                )
        fake_cam_err.release.assert_called_once()

        # Detection error after capture -> camera already released
        fake_cam_det_err = MagicMock()
        fake_cam_det_err.read_frame.return_value = cam_frame
        bad_det = MagicMock()
        bad_det.detect.side_effect = DetectionError("infer fail")
        with patch("vision.hybrid.WebcamCamera", return_value=fake_cam_det_err):
            with self.assertRaises(DetectionError):
                HybridSceneAnalyzer(detector=bad_det, describer=mock_desc).analyze_camera(
                    camera_index=0
                )
        fake_cam_det_err.release.assert_called_once()

    def test_single_shot_releases_owned_detector_and_collects_before_vlm(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        events: list[str] = []

        mock_det = MagicMock()
        mock_det.detect.side_effect = lambda _f: (
            events.append("detect")
            or [Detection(label="person", confidence=0.9, class_id=0, bbox=(1, 2, 3, 4))]
        )
        mock_det.close.side_effect = lambda: events.append("det_close")

        mock_desc = MagicMock()
        mock_desc.check_availability.side_effect = lambda: events.append("check")
        mock_desc.describe_frame.side_effect = lambda _f, prompt=None: (
            events.append("describe") or "A person is present."
        )
        mock_desc.close.side_effect = lambda: events.append("desc_close")

        with patch("vision.hybrid.YOLODetector", return_value=mock_det), patch(
            "vision.hybrid.SceneDescriber", return_value=mock_desc
        ), patch("vision.hybrid.gc.collect", side_effect=lambda: events.append("gc") or 0):
            with HybridSceneAnalyzer(release_detector_after_detect=True) as analyzer:
                result = analyzer.analyze_frame(frame, question="Who is there?")

        self.assertEqual(
            events,
            ["check", "detect", "det_close", "gc", "describe", "desc_close"],
        )
        mock_det.close.assert_called_once()
        mock_desc.close.assert_called_once()
        self.assertEqual(result.answer, "A person is present.")
        self.assertEqual(result.to_dict()["object_count"], 1)

    def test_analyze_camera_hybrid_uses_single_shot_cleanup(self) -> None:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        cam_frame = CameraFrame(image=img, width=1280, height=720, fps=30.0, frame_number=1)
        events: list[str] = []

        fake_cam = MagicMock()
        fake_cam.read_frame.return_value = cam_frame
        fake_cam.release.side_effect = lambda: events.append("cam_release")

        mock_det = MagicMock()
        mock_det.detect.side_effect = lambda _f: events.append("detect") or []
        mock_det.close.side_effect = lambda: events.append("det_close")

        mock_desc = MagicMock()
        mock_desc.check_availability.side_effect = lambda: events.append("check")
        mock_desc.describe_frame.side_effect = lambda _f, prompt=None: (
            events.append("describe") or "Clean room."
        )
        mock_desc.close.side_effect = lambda: events.append("desc_close")

        with patch("vision.hybrid.WebcamCamera", return_value=fake_cam), patch(
            "vision.hybrid.YOLODetector", return_value=mock_det
        ), patch("vision.hybrid.SceneDescriber", return_value=mock_desc), patch(
            "vision.hybrid.gc.collect", side_effect=lambda: events.append("gc") or 0
        ):
            res = analyze_camera_hybrid(question="What is visible?")

        self.assertEqual(res.answer, "Clean room.")
        self.assertEqual(
            events,
            ["check", "cam_release", "detect", "det_close", "gc", "describe", "desc_close"],
        )
        mock_det.close.assert_called_once()
        mock_desc.close.assert_called_once()

    def test_single_shot_cleanup_on_yolo_and_vlm_failures(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # YOLO failure -> owned detector still released and GC'd, VLM not called
        bad_det = MagicMock()
        bad_det.detect.side_effect = DetectionError("YOLO boom")
        ok_desc = MagicMock()
        with patch("vision.hybrid.YOLODetector", return_value=bad_det), patch(
            "vision.hybrid.SceneDescriber", return_value=ok_desc
        ), patch("vision.hybrid.gc.collect") as mock_gc:
            with self.assertRaises(DetectionError):
                with HybridSceneAnalyzer(release_detector_after_detect=True) as analyzer:
                    analyzer.analyze_frame(frame, question="What is visible?")
        bad_det.close.assert_called_once()
        mock_gc.assert_called_once()
        ok_desc.describe_frame.assert_not_called()
        ok_desc.close.assert_called_once()

        # VLM failure in single-shot -> detector released before VLM fail, describer closed on exit
        events: list[str] = []
        ok_det = MagicMock()
        ok_det.detect.side_effect = lambda _f: events.append("detect") or []
        ok_det.close.side_effect = lambda: events.append("det_close")
        bad_desc = MagicMock()

        def fail_vlm(_f, prompt=None):
            events.append("describe_fail")
            raise SceneError("VLM timeout")

        bad_desc.describe_frame.side_effect = fail_vlm
        bad_desc.close.side_effect = lambda: events.append("desc_close")

        with patch("vision.hybrid.YOLODetector", return_value=ok_det), patch(
            "vision.hybrid.SceneDescriber", return_value=bad_desc
        ), patch("vision.hybrid.gc.collect", side_effect=lambda: events.append("gc") or 0):
            with self.assertRaises(SceneError):
                with HybridSceneAnalyzer(release_detector_after_detect=True) as analyzer:
                    analyzer.analyze_frame(frame, question="What is visible?")
        self.assertEqual(events, ["detect", "det_close", "gc", "describe_fail", "desc_close"])
        ok_det.close.assert_called_once()

    def test_persistent_mode_reuses_detector_until_close(self) -> None:
        frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
        frame2 = np.ones((480, 640, 3), dtype=np.uint8)

        # Owned detector in default persistent mode: kept warm across calls, freed on close()
        owned_det = MagicMock()
        owned_det.detect.return_value = []
        owned_desc = MagicMock()
        owned_desc.describe_frame.return_value = "Desk view."

        with patch("vision.hybrid.YOLODetector", return_value=owned_det) as mock_det_cls, patch(
            "vision.hybrid.SceneDescriber", return_value=owned_desc
        ), patch("vision.hybrid.gc.collect") as mock_gc:
            analyzer = HybridSceneAnalyzer()
            analyzer.analyze_frame(frame1, question="Frame 1?")
            analyzer.analyze_frame(frame2, question="Frame 2?")
            mock_det_cls.assert_called_once()
            self.assertEqual(owned_det.detect.call_count, 2)
            owned_det.close.assert_not_called()
            mock_gc.assert_not_called()

            analyzer.close()
            owned_det.close.assert_called_once()
            mock_gc.assert_called_once()
            owned_desc.close.assert_called_once()

        # Persistent context manager still cleans up owned detector on VLM failure
        owned_det_err = MagicMock()
        owned_det_err.detect.return_value = []
        bad_desc = MagicMock()
        bad_desc.describe_frame.side_effect = SceneError("VLM error")
        with patch("vision.hybrid.YOLODetector", return_value=owned_det_err), patch(
            "vision.hybrid.SceneDescriber", return_value=bad_desc
        ), patch("vision.hybrid.gc.collect") as mock_gc_err:
            with self.assertRaises(SceneError):
                with HybridSceneAnalyzer() as analyzer:
                    analyzer.analyze_frame(frame1, question="Fail after detect")
        owned_det_err.close.assert_called_once()
        mock_gc_err.assert_called_once()
        bad_desc.close.assert_called_once()

        # Caller-injected external detector is never closed even if release_detector_after_detect=True
        external_det = MagicMock()
        external_det.detect.return_value = []
        external_desc = MagicMock()
        external_desc.describe_frame.return_value = "Shared view."
        with patch("vision.hybrid.gc.collect") as mock_gc_ext:
            with HybridSceneAnalyzer(
                detector=external_det,
                describer=external_desc,
                release_detector_after_detect=True,
            ) as shared_analyzer:
                shared_analyzer.analyze_frame(frame1, question="Shared?")
        external_det.close.assert_not_called()
        external_desc.close.assert_not_called()
        mock_gc_ext.assert_not_called()

    def test_analyze_camera_reuses_initial_frame_without_second_read(self) -> None:
        first_img = np.full((720, 1280, 3), 42, dtype=np.uint8)
        cam_frame = CameraFrame(
            image=first_img, width=1280, height=720, fps=0.0, frame_number=1, capture_ms=12.5
        )

        # 1. Mocked WebcamCamera providing initial_frame skips read_frame() completely
        fake_cam = MagicMock()
        fake_cam.initial_frame = cam_frame
        mock_det = MagicMock()
        mock_det.detect.return_value = []
        mock_desc = MagicMock()
        mock_desc.describe_frame.return_value = "Initial frame reused."

        with patch("vision.hybrid.WebcamCamera", return_value=fake_cam):
            res = HybridSceneAnalyzer(detector=mock_det, describer=mock_desc).analyze_camera(
                camera_index=0, width=1280, height=720, question="What is visible?"
            )

        self.assertEqual(res.answer, "Initial frame reused.")
        fake_cam.open.assert_called_once()
        fake_cam.read_frame.assert_not_called()
        fake_cam.release.assert_called_once()
        self.assertIs(mock_det.detect.call_args.args[0], first_img)
        self.assertIs(mock_desc.describe_frame.call_args.args[0], first_img)

        # 2. Real WebcamCamera backed by mocked cv2 performs exactly ONE cap.read() total
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (True, first_img)
        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4
        created_cameras: list[cam_mod.WebcamCamera] = []
        real_cam_cls = cam_mod.WebcamCamera

        def make_real_cam(*args, **kwargs):
            inst = real_cam_cls(*args, **kwargs)
            created_cameras.append(inst)
            return inst

        mock_det_real = MagicMock()
        mock_det_real.detect.return_value = [
            Detection(label="cup", confidence=0.85, class_id=41, bbox=(10, 10, 50, 50))
        ]
        mock_desc_real = MagicMock()
        mock_desc_real.describe_frame.return_value = "A cup on the desk."

        with patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", return_value=fake_cap
        ), patch("vision.hybrid.WebcamCamera", side_effect=make_real_cam):
            res_real = HybridSceneAnalyzer(
                detector=mock_det_real, describer=mock_desc_real
            ).analyze_camera(camera_index=0, width=1280, height=720, question="Describe it.")

        self.assertEqual(len(created_cameras), 1)
        self.assertEqual(fake_cap.read.call_count, 1)
        fake_cap.release.assert_called_once()
        self.assertIsNone(created_cameras[0].initial_frame)
        self.assertIs(mock_det_real.detect.call_args.args[0], first_img)
        self.assertIs(mock_desc_real.describe_frame.call_args.args[0], first_img)
        self.assertEqual(res_real.to_dict()["object_count"], 1)

    def test_analyze_camera_releases_on_capture_and_yolo_failures_with_initial_frame(self) -> None:
        # 1. Capture failure during open() -> cap released, neither YOLO nor VLM runs
        bad_cap = MagicMock()
        bad_cap.isOpened.return_value = True
        bad_cap.read.return_value = (False, None)
        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4

        mock_det = MagicMock()
        mock_desc = MagicMock()
        with patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", return_value=bad_cap
        ), patch("vision.hybrid.WebcamCamera", side_effect=cam_mod.WebcamCamera):
            with self.assertRaises(CameraError):
                HybridSceneAnalyzer(detector=mock_det, describer=mock_desc).analyze_camera(
                    camera_index=0, width=None, height=None, question="Fail on open?"
                )
        bad_cap.release.assert_called_once()
        mock_det.detect.assert_not_called()
        mock_desc.describe_frame.assert_not_called()

        # 2. YOLO failure after initial_frame reuse -> camera already released cleanly
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        good_cap = MagicMock()
        good_cap.isOpened.return_value = True
        good_cap.read.return_value = (True, img)
        events: list[str] = []
        good_cap.release.side_effect = lambda: events.append("cam_release")
        failing_det = MagicMock()

        def fail_detect(_frame):
            events.append("detect_fail")
            raise DetectionError("YOLO boom")

        failing_det.detect.side_effect = fail_detect

        with patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", return_value=good_cap
        ), patch("vision.hybrid.WebcamCamera", side_effect=cam_mod.WebcamCamera):
            with self.assertRaises(DetectionError):
                HybridSceneAnalyzer(detector=failing_det, describer=mock_desc).analyze_camera(
                    camera_index=0, width=1280, height=720, question="YOLO error?"
                )
        self.assertEqual(good_cap.read.call_count, 1)
        self.assertEqual(events, ["cam_release", "detect_fail"])
        good_cap.release.assert_called_once()
        mock_desc.describe_frame.assert_not_called()

        # 3. Compatibility when an unconfigured/legacy mock omits a CameraFrame initial_frame
        fallback_frame = CameraFrame(image=img, width=1280, height=720, fps=30.0, frame_number=1)
        legacy_cam = MagicMock()
        legacy_cam.initial_frame = None
        legacy_cam.read_frame.return_value = fallback_frame
        ok_det = MagicMock()
        ok_det.detect.return_value = []
        mock_desc.describe_frame.return_value = "Fallback read ok."
        with patch("vision.hybrid.WebcamCamera", return_value=legacy_cam):
            res_legacy = HybridSceneAnalyzer(detector=ok_det, describer=mock_desc).analyze_camera(
                question="Fallback test?"
            )
        self.assertEqual(res_legacy.answer, "Fallback read ok.")
        legacy_cam.open.assert_called_once()
        legacy_cam.read_frame.assert_called_once()
        legacy_cam.release.assert_called_once()

    def test_hybrid_preserves_full_frame_for_yolo_while_resizing_for_vlm(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        yolo_shapes: list[tuple[int, ...]] = []
        vlm_payload_dims: list[tuple[int, int]] = []

        import base64
        import cv2
        import requests

        mock_det = MagicMock()

        def capture_yolo_frame(arg_frame):
            yolo_shapes.append(arg_frame.shape)
            return [Detection(label="person", confidence=0.9, class_id=0, bbox=(0, 0, 100, 200))]

        mock_det.detect.side_effect = capture_yolo_frame

        session = MagicMock(spec=requests.Session)
        tag_resp = MagicMock()
        tag_resp.json.return_value = {"models": [{"name": "qwen3-vl:2b"}]}
        tag_resp.raise_for_status.return_value = None
        chat_resp = MagicMock()
        chat_resp.json.return_value = {"message": {"content": "A person is visible."}}
        chat_resp.raise_for_status.return_value = None
        session.get.return_value = tag_resp

        def inspect_vlm_post(_url, json=None, **_kwargs):
            arr = np.frombuffer(base64.b64decode(json["messages"][1]["images"][0]), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            vlm_payload_dims.append((int(img.shape[0]), int(img.shape[1])))
            return chat_resp

        session.post.side_effect = inspect_vlm_post

        from vision.scene import SceneDescriber

        describer = SceneDescriber(model_name="qwen3-vl:2b", max_image_dim=640, session=session)
        with HybridSceneAnalyzer(detector=mock_det, describer=describer) as analyzer:
            res = analyzer.analyze_frame(frame, question="Who is visible?")

        self.assertEqual(yolo_shapes, [(720, 1280, 3)])
        self.assertEqual(vlm_payload_dims, [(360, 640)])
        self.assertEqual(frame.shape, (720, 1280, 3))
        self.assertEqual(res.frame_width, 1280)
        self.assertEqual(res.frame_height, 720)
        self.assertEqual(session.post.call_args.kwargs["json"]["model"], "qwen3-vl:2b")


class TestVisionAskCLI(unittest.TestCase):
    def test_cli_text_and_json_output(self) -> None:
        sample = HybridSceneResult(
            answer="There is a laptop on the desk.",
            question="What is on the desk?",
            detections=(
                Detection(label="laptop", confidence=0.88, class_id=63, bbox=(10, 20, 300, 400)),
            ),
            object_count=1,
            detected_labels=("laptop",),
            frame_width=1280,
            frame_height=720,
            yolo_ms=55.2,
            vlm_ms=1420.5,
        )

        out = io.StringIO()
        with patch("vision_ask.analyze_camera_hybrid", return_value=sample) as mock_run, contextlib.redirect_stdout(out):
            rc = vision_ask.main(["--prompt", "What is on the desk?", "--camera-index", "0"])
        self.assertEqual(rc, 0)
        mock_run.assert_called_once()
        text = out.getvalue()
        self.assertIn("ZENO: There is a laptop on the desk.", text)
        self.assertIn("Detections (1):", text)
        self.assertIn("laptop (88%) bbox=[10, 20, 300, 400]", text)

        out_json = io.StringIO()
        with patch("vision_ask.analyze_camera_hybrid", return_value=sample), contextlib.redirect_stdout(out_json):
            rc_json = vision_ask.main(["--json", "--question", "What is on the desk?"])
        self.assertEqual(rc_json, 0)
        parsed = json.loads(out_json.getvalue())
        self.assertEqual(parsed["object_count"], 1)
        self.assertEqual(parsed["detections"][0]["label"], "laptop")

    def test_cli_error_exit_codes(self) -> None:
        for exc_cls, expected in (
            (CameraError, "Camera error:"),
            (DetectionError, "YOLO detection error:"),
            (SceneError, "Vision reasoning error:"),
        ):
            err = io.StringIO()
            with patch("vision_ask.analyze_camera_hybrid", side_effect=exc_cls("broken")), contextlib.redirect_stderr(err):
                rc = vision_ask.main([])
            self.assertEqual(rc, 1)
            self.assertIn(expected, err.getvalue())

    def test_cli_forwards_model_selection_and_max_image_dim(self) -> None:
        sample = HybridSceneResult(
            answer="Clean desk.",
            question="What is visible?",
            detections=(),
            object_count=0,
            detected_labels=(),
            frame_width=1280,
            frame_height=720,
            yolo_ms=10.0,
            vlm_ms=500.0,
        )
        out = io.StringIO()
        with patch("vision_ask.analyze_camera_hybrid", return_value=sample) as mock_run, contextlib.redirect_stdout(out):
            rc = vision_ask.main(["--model", "qwen3-vl:2b", "--max-image-dim", "512"])
        self.assertEqual(rc, 0)
        self.assertEqual(mock_run.call_args.kwargs["vision_model"], "qwen3-vl:2b")
        self.assertEqual(mock_run.call_args.kwargs["max_image_dim"], 512)


class TestPersistentAnalyzerLifecycle(unittest.TestCase):
    def test_persistent_session_reuses_yolo_session_and_releases_camera_each_request(self) -> None:
        import requests

        frame_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_boxes = MagicMock()
        fake_boxes.xyxy = np.array([[10, 20, 100, 200]])
        fake_boxes.conf = np.array([0.9])
        fake_boxes.cls = np.array([0])
        fake_result = MagicMock()
        fake_result.boxes = fake_boxes
        fake_result.names = {0: "person"}
        fake_yolo_model = MagicMock()
        fake_yolo_model.predict.return_value = [fake_result]

        caps: list[MagicMock] = []

        def open_cap_factory(_idx):
            cap = MagicMock()
            cap.isOpened.return_value = True
            cap.read.return_value = (True, frame_img)
            caps.append(cap)
            return cap

        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4

        session = MagicMock(spec=requests.Session)
        tag_resp = MagicMock()
        tag_resp.json.return_value = {"models": [{"name": "qwen3-vl:4b"}, {"name": "qwen3-vl:2b"}]}
        tag_resp.raise_for_status.return_value = None
        session.get.return_value = tag_resp

        chat_answers = ["Ans 1.", "Ans 2.", "Ans 3."]

        def chat_post(_url, json=None, **_kwargs):
            resp = MagicMock()
            resp.json.return_value = {"message": {"content": chat_answers[session.post.call_count - 1]}}
            resp.raise_for_status.return_value = None
            return resp

        session.post.side_effect = chat_post

        from vision.scene import SceneDescriber

        with patch("ultralytics.YOLO", return_value=fake_yolo_model) as mock_yolo_cls, patch.object(
            cam_mod, "cv2", fake_cv2
        ), patch.object(cam_mod, "_open_capture", side_effect=open_cap_factory), patch(
            "vision.hybrid.WebcamCamera", side_effect=cam_mod.WebcamCamera
        ), patch("vision.hybrid.gc.collect") as mock_gc:
            # Verify default qwen3-vl:4b as well as persistent session reuse
            describer = SceneDescriber(session=session)
            self.assertEqual(describer.model_name, "qwen3-vl:4b")

            with HybridSceneAnalyzer(describer=describer) as analyzer:
                for idx, question in enumerate(("Q1?", "Q2?", "Q3?")):
                    res = analyzer.analyze_camera(camera_index=0, width=1280, height=720, question=question)
                    self.assertEqual(res.answer, f"Ans {idx + 1}.")
                    self.assertTrue(analyzer.detector.is_loaded)
                    # Camera was opened, read once, and released before returning
                    caps[idx].read.assert_called_once()
                    caps[idx].release.assert_called_once()
                self.assertFalse(analyzer.is_closed)

            # Exiting persistent analyzer releases owned detector ONCE (already exited -> idempotent)
            analyzer.close()
            self.assertTrue(analyzer.is_closed)
            self.assertFalse(analyzer.detector.is_loaded)
            mock_yolo_cls.assert_called_once_with("yolo11n.pt")
            self.assertEqual(fake_yolo_model.predict.call_count, 3)
            session.get.assert_called_once()  # /api/tags checked once across 3 requests
            self.assertEqual(session.post.call_count, 3)
            for call in session.post.call_args_list:
                self.assertEqual(call.kwargs["json"]["model"], "qwen3-vl:4b")
            mock_gc.assert_called_once()

            # Using a closed analyzer fails cleanly without opening camera
            with self.assertRaises(SceneError):
                analyzer.analyze_frame(frame_img, question="After close?")
            with self.assertRaises(SceneError):
                analyzer.analyze_camera(question="After close?")
            self.assertEqual(len(caps), 3)

    def test_persistent_model_selection_owned_session_close_once_and_persistent_vs_single_shot(self) -> None:
        import requests

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_result = MagicMock()
        fake_result.boxes = None
        fake_yolo_model = MagicMock()
        fake_yolo_model.predict.return_value = [fake_result]

        owned_session = MagicMock(spec=requests.Session)
        tag_resp = MagicMock()
        tag_resp.json.return_value = {"models": [{"name": "qwen3-vl:2b"}]}
        tag_resp.raise_for_status.return_value = None
        chat_resp = MagicMock()
        chat_resp.json.return_value = {"message": {"content": "Tiny model ok."}}
        chat_resp.raise_for_status.return_value = None
        owned_session.get.return_value = tag_resp
        owned_session.post.return_value = chat_resp

        with patch("ultralytics.YOLO", return_value=fake_yolo_model) as mock_yolo_cls, patch(
            "vision.scene.requests.Session", return_value=owned_session
        ), patch("vision.hybrid.gc.collect") as mock_gc:
            analyzer = HybridSceneAnalyzer(vision_model="qwen3-vl:2b")
            analyzer.analyze_frame(frame, question="First?")
            analyzer.analyze_frame(frame, question="Second?")
            self.assertTrue(analyzer.detector.is_loaded)
            owned_session.close.assert_not_called()

            # Close twice -> owned detector and owned requests.Session each released EXACTLY once
            analyzer.close()
            analyzer.close()
            mock_yolo_cls.assert_called_once()
            owned_session.get.assert_called_once()
            self.assertEqual(owned_session.post.call_count, 2)
            self.assertEqual(owned_session.post.call_args.kwargs["json"]["model"], "qwen3-vl:2b")
            owned_session.close.assert_called_once()
            mock_gc.assert_called_once()

        # Compare single-shot analyze_camera_hybrid: reloads & immediately frees YOLO on each request
        fake_cam = MagicMock()
        fake_cam.initial_frame = CameraFrame(image=frame, width=640, height=480, fps=30.0, frame_number=1)
        ss_session = MagicMock(spec=requests.Session)
        ss_session.get.return_value = tag_resp
        ss_session.post.return_value = chat_resp
        with patch("ultralytics.YOLO", return_value=fake_yolo_model) as mock_ss_yolo, patch(
            "vision.hybrid.WebcamCamera", return_value=fake_cam
        ), patch("vision.scene.requests.Session", return_value=ss_session), patch(
            "vision.hybrid.gc.collect"
        ) as mock_ss_gc:
            analyze_camera_hybrid(vision_model="qwen3-vl:2b", question="Shot 1?")
            analyze_camera_hybrid(vision_model="qwen3-vl:2b", question="Shot 2?")
        self.assertEqual(mock_ss_yolo.call_count, 2)
        self.assertEqual(mock_ss_gc.call_count, 2)
        self.assertEqual(ss_session.close.call_count, 2)

    def test_persistent_exception_cleanup_leaves_no_resources_open(self) -> None:
        import requests

        frame_img = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_result = MagicMock()
        fake_result.boxes = None
        fake_yolo_model = MagicMock()
        fake_yolo_model.predict.side_effect = [
            [fake_result],
            RuntimeError("YOLO mid-session error"),
        ]

        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.read.return_value = (True, frame_img)
        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4

        owned_session = MagicMock(spec=requests.Session)
        tag_resp = MagicMock()
        tag_resp.json.return_value = {"models": [{"name": "qwen3-vl:4b"}]}
        tag_resp.raise_for_status.return_value = None
        chat_resp = MagicMock()
        chat_resp.json.return_value = {"message": {"content": "First ok."}}
        chat_resp.raise_for_status.return_value = None
        owned_session.get.return_value = tag_resp
        owned_session.post.return_value = chat_resp

        with patch("ultralytics.YOLO", return_value=fake_yolo_model), patch(
            "vision.scene.requests.Session", return_value=owned_session
        ), patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", return_value=cap
        ), patch("vision.hybrid.WebcamCamera", side_effect=cam_mod.WebcamCamera), patch(
            "vision.hybrid.gc.collect"
        ) as mock_gc:
            with self.assertRaises(DetectionError):
                with HybridSceneAnalyzer() as analyzer:
                    r1 = analyzer.analyze_camera(question="Call 1?")
                    self.assertEqual(r1.answer, "First ok.")
                    analyzer.analyze_camera(question="Call 2 fails YOLO!")

        self.assertEqual(cap.release.call_count, 2)
        self.assertTrue(analyzer.is_closed)
        self.assertFalse(analyzer.detector.is_loaded)
        owned_session.close.assert_called_once()
        mock_gc.assert_called_once()

    def test_concurrent_access_to_analyzer_and_same_camera_is_serialized(self) -> None:
        import threading
        import time as pytime

        frame_img = np.zeros((480, 640, 3), dtype=np.uint8)
        state_lock = threading.Lock()
        active_analyzer = 0
        max_analyzer = 0
        active_cam = 0
        max_cam = 0

        class SlowDet:
            def detect(self, _f):
                nonlocal active_analyzer, max_analyzer
                with state_lock:
                    active_analyzer += 1
                    max_analyzer = max(max_analyzer, active_analyzer)
                pytime.sleep(0.03)
                with state_lock:
                    active_analyzer -= 1
                return []

            def close(self):
                pass

        class SlowDesc:
            _verified = False

            def check_availability(self):
                self._verified = True

            def describe_frame(self, _f, prompt=None):
                nonlocal active_analyzer, max_analyzer
                with state_lock:
                    active_analyzer += 1
                    max_analyzer = max(max_analyzer, active_analyzer)
                pytime.sleep(0.02)
                with state_lock:
                    active_analyzer -= 1
                return "Serialized ok."

            def close(self):
                pass

        # 1. Two threads calling the same HybridSceneAnalyzer concurrently never overlap
        analyzer = HybridSceneAnalyzer(detector=SlowDet(), describer=SlowDesc())
        results: list[str] = []
        errors: list[BaseException] = []

        def run_analyzer_worker(q: str) -> None:
            try:
                results.append(analyzer.analyze_frame(frame_img, question=q).answer)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=run_analyzer_worker, args=("T1?",))
        t2 = threading.Thread(target=run_analyzer_worker, args=("T2?",))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        analyzer.close()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(max_analyzer, 1)

        # 2. Two threads opening the SAME camera_index across distinct WebcamCamera instances never overlap
        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4

        def open_cap_concurrency(_idx):
            nonlocal active_cam, max_cam
            with state_lock:
                active_cam += 1
                max_cam = max(max_cam, active_cam)
            cap = MagicMock()
            cap.isOpened.return_value = True
            cap.read.return_value = (True, frame_img)

            def release_cap():
                nonlocal active_cam
                with state_lock:
                    active_cam -= 1

            cap.release.side_effect = release_cap
            return cap

        cam_errors: list[BaseException] = []

        def run_cam_worker() -> None:
            try:
                cam = cam_mod.WebcamCamera(camera_index=0, width=None, height=None)
                try:
                    cam.open()
                    pytime.sleep(0.03)
                finally:
                    cam.release()
            except BaseException as exc:  # pragma: no cover
                cam_errors.append(exc)

        with patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", side_effect=open_cap_concurrency
        ):
            c1 = threading.Thread(target=run_cam_worker)
            c2 = threading.Thread(target=run_cam_worker)
            c1.start()
            c2.start()
            c1.join(timeout=5.0)
            c2.join(timeout=5.0)

        self.assertEqual(cam_errors, [])
        self.assertEqual(max_cam, 1)
        self.assertEqual(active_cam, 0)


if __name__ == "__main__":
    unittest.main()
