"""Unit tests for ZENO V2.1 Stage 7 MANGS Vision Integration Layer (mocked hardware & Ollama)."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import vision
import vision_chat
from vision import camera as cam_mod
from vision import scene as scene_mod
from vision.assistant import VisionResponse, ZENOAssistant
from vision.camera import CameraError
from vision.detector import Detection, DetectionError
from vision.hybrid import HybridSceneAnalyzer, HybridSceneResult
from vision.scene import SceneError

_REAL_SESSION_CLS = requests.Session


class TestVisionAssistant(unittest.TestCase):
    @staticmethod
    def _mock_yolo_model(detections_label: str = "person") -> MagicMock:
        boxes = MagicMock()
        boxes.xyxy = np.array([[10.0, 20.0, 210.0, 420.0]])
        boxes.conf = np.array([0.93])
        boxes.cls = np.array([0.0])
        res = MagicMock()
        res.boxes = boxes
        res.names = {0: detections_label}
        model = MagicMock()
        model.predict.return_value = [res]
        return model

    def test_no_webcam_activation_on_module_import_and_init_is_lazy(self) -> None:
        with patch.object(cam_mod, "cv2") as mock_cv2:
            importlib.reload(vision)
            importlib.reload(vision_chat)
            mock_cv2.VideoCapture.assert_not_called()

        with patch("ultralytics.YOLO") as mock_yolo, patch.object(
            cam_mod, "_open_capture"
        ) as mock_open, patch.object(scene_mod.requests, "Session") as mock_sess_cls:
            mock_sess = MagicMock(spec=_REAL_SESSION_CLS)
            mock_sess_cls.return_value = mock_sess
            with patch.dict("os.environ", {}, clear=True):
                assistant = ZENOAssistant()

            self.assertEqual(assistant.vision_model, "qwen3-vl:4b")
            self.assertFalse(assistant.is_closed)
            mock_open.assert_not_called()
            mock_yolo.assert_not_called()
            mock_sess.get.assert_not_called()
            mock_sess.post.assert_not_called()
            assistant.close()

        self.assertIs(vision.ZENOAssistant, ZENOAssistant)
        self.assertIs(vision.VisionResponse, VisionResponse)

    def test_single_and_multiple_questions_reuse_yolo_session_and_release_camera(self) -> None:
        frame_img = np.zeros((720, 1280, 3), dtype=np.uint8)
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
        fake_yolo = self._mock_yolo_model("person")

        sess = MagicMock(spec=_REAL_SESSION_CLS)
        tag_resp = MagicMock()
        tag_resp.json.return_value = {
            "models": [{"name": "qwen3-vl:4b"}, {"name": "qwen3-vl:2b"}]
        }
        tag_resp.raise_for_status.return_value = None
        sess.get.return_value = tag_resp

        answers = [
            "A person is sitting at a desk.",
            "Yes, a person is in front of the camera.",
            "There is a dark doorway in the background.",
        ]

        def post_side_effect(*_args, **_kwargs):
            idx = sess.post.call_count - 1
            resp = MagicMock()
            resp.json.return_value = {"message": {"content": answers[idx]}}
            resp.raise_for_status.return_value = None
            return resp

        sess.post.side_effect = post_side_effect

        with patch("ultralytics.YOLO", return_value=fake_yolo) as mock_yolo_cls, patch.object(
            cam_mod, "cv2", fake_cv2
        ), patch.object(cam_mod, "_open_capture", side_effect=open_cap_factory), patch.object(
            scene_mod.requests, "Session", return_value=sess
        ):
            with ZENOAssistant(vision_model="qwen3-vl:2b") as assistant:
                self.assertEqual(assistant.vision_model, "qwen3-vl:2b")

                r1 = assistant.ask("What is in front of me?")
                self.assertEqual(len(caps), 1)
                caps[0].release.assert_called_once()

                r2 = assistant.ask("Is there a person in front of me?")
                self.assertEqual(len(caps), 2)
                caps[1].release.assert_called_once()

                r3 = assistant.ask("Describe the background.")
                self.assertEqual(len(caps), 3)
                caps[2].release.assert_called_once()

                self.assertTrue(r1.success)
                self.assertEqual(r1.answer, answers[0])
                self.assertEqual(r1.object_count, 1)
                self.assertEqual(r1.detections[0].label, "person")
                self.assertEqual(r1.detections[0].bbox, (10, 20, 210, 420))
                self.assertIsNone(r1.error)
                self.assertIsNotNone(r1.raw_result)

                self.assertTrue(r2.success)
                self.assertEqual(r2.answer, answers[1])

                self.assertTrue(r3.success)
                self.assertEqual(r3.answer, answers[2])

                # YOLO loaded lazily ONCE and reused; /api/tags checked ONCE across 3 questions
                mock_yolo_cls.assert_called_once_with("yolo11n.pt")
                self.assertEqual(fake_yolo.predict.call_count, 3)
                sess.get.assert_called_once()
                self.assertEqual(sess.post.call_count, 3)
                for c in sess.post.call_args_list:
                    self.assertEqual(c.kwargs["json"]["model"], "qwen3-vl:2b")

            # Idempotent second close() does not close session or detector twice
            assistant.close()
            self.assertTrue(assistant.is_closed)
            self.assertFalse(assistant.analyzer.detector.is_loaded)
            sess.close.assert_called_once()

    def test_structured_response_json_serialization_preserves_hybrid_data(self) -> None:
        raw = HybridSceneResult(
            answer="I see a laptop and a cup.",
            question="What is on the desk?",
            detections=(
                Detection(label="laptop", confidence=0.8842, class_id=63, bbox=(50, 60, 450, 360)),
                Detection(label="cup", confidence=0.612, class_id=41, bbox=(500, 200, 580, 320)),
            ),
            object_count=2,
            detected_labels=("laptop", "cup"),
            frame_width=1280,
            frame_height=720,
            yolo_ms=42.5,
            vlm_ms=6100.3,
        )
        mock_analyzer = MagicMock(spec=HybridSceneAnalyzer)
        mock_analyzer.analyze_camera.return_value = raw

        assistant = ZENOAssistant(analyzer=mock_analyzer)
        resp = assistant.ask("What is on the desk?")
        as_dict = json.loads(json.dumps(resp.to_dict()))

        self.assertTrue(as_dict["success"])
        self.assertEqual(as_dict["question"], "What is on the desk?")
        self.assertEqual(as_dict["answer"], "I see a laptop and a cup.")
        self.assertEqual(as_dict["object_count"], 2)
        self.assertEqual(as_dict["detected_labels"], ["laptop", "cup"])
        self.assertEqual(as_dict["frame_width"], 1280)
        self.assertEqual(as_dict["frame_height"], 720)
        self.assertEqual(len(as_dict["detections"]), 2)
        self.assertEqual(as_dict["detections"][0]["bbox"], [50, 60, 450, 360])
        self.assertAlmostEqual(as_dict["detections"][0]["confidence"], 0.8842, places=4)
        self.assertEqual(as_dict["timings"]["yolo_ms"], 42.5)
        self.assertEqual(as_dict["timings"]["vlm_ms"], 6100.3)
        self.assertIsNotNone(as_dict["timings"]["total_ms"])
        self.assertIsNone(as_dict["error"])

        # External injected analyzer is NOT closed by ZENOAssistant.close()
        assistant.close()
        mock_analyzer.close.assert_not_called()

    def test_camera_yolo_and_vlm_failures_return_structured_null_response(self) -> None:
        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4
        frame_img = np.zeros((480, 640, 3), dtype=np.uint8)

        # 1. Empty prompt rejected cleanly without opening camera
        mock_analyzer_empty = MagicMock(spec=HybridSceneAnalyzer)
        a_empty = ZENOAssistant(analyzer=mock_analyzer_empty)
        bad_q = a_empty.ask("   ")
        self.assertFalse(bad_q.success)
        self.assertIsNone(bad_q.answer)
        self.assertIn("empty", str(bad_q.error).lower())
        self.assertIsNone(bad_q.timings["yolo_ms"])
        self.assertIsNone(bad_q.timings["vlm_ms"])
        self.assertIsNone(bad_q.timings["total_ms"])
        mock_analyzer_empty.analyze_camera.assert_not_called()

        # 2. Camera unavailable error -> CameraError captured cleanly, camera released
        bad_cap = MagicMock()
        bad_cap.isOpened.return_value = False
        sess = MagicMock(spec=_REAL_SESSION_CLS)
        tag_resp = MagicMock()
        tag_resp.json.return_value = {"models": [{"name": "qwen3-vl:4b"}]}
        tag_resp.raise_for_status.return_value = None
        sess.get.return_value = tag_resp

        with patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", return_value=bad_cap
        ), patch.object(scene_mod.requests, "Session", return_value=sess):
            with ZENOAssistant() as a_cam_fail:
                r_cam = a_cam_fail.ask("What is visible?")

        cam_json = json.loads(json.dumps(r_cam.to_dict()))
        self.assertFalse(cam_json["success"])
        self.assertIsNone(cam_json["answer"])
        self.assertEqual(cam_json["object_count"], 0)
        self.assertIn("CameraError", cam_json["error"])
        self.assertIsNone(cam_json["timings"]["yolo_ms"])
        self.assertIsNone(cam_json["timings"]["vlm_ms"])
        bad_cap.release.assert_called_once()
        sess.close.assert_called_once()

        # 3. YOLO & VLM errors -> camera still released cleanly and failure serialized with null timings
        good_cap = MagicMock()
        good_cap.isOpened.return_value = True
        good_cap.read.return_value = (True, frame_img)
        fake_yolo = MagicMock()
        fake_yolo.predict.side_effect = RuntimeError("YOLO boom")
        sess_vlm = MagicMock(spec=_REAL_SESSION_CLS)
        sess_vlm.get.return_value = tag_resp

        with patch("ultralytics.YOLO", return_value=fake_yolo), patch.object(
            cam_mod, "cv2", fake_cv2
        ), patch.object(cam_mod, "_open_capture", return_value=good_cap), patch.object(
            scene_mod.requests, "Session", return_value=sess_vlm
        ):
            with ZENOAssistant() as a_yolo_fail:
                r_yolo = a_yolo_fail.ask("See anything?")
                self.assertFalse(r_yolo.success)
                self.assertIsNone(r_yolo.answer)
                self.assertIn("DetectionError", str(r_yolo.error))
                self.assertIsNone(r_yolo.timings["yolo_ms"])
                self.assertIsNone(r_yolo.timings["vlm_ms"])
                good_cap.release.assert_called_once()

        # Direct VLM SceneError via mocked analyzer -> failure response with null timings
        vlm_err_analyzer = MagicMock(spec=HybridSceneAnalyzer)
        vlm_err_analyzer.analyze_camera.side_effect = SceneError("Ollama timed out")
        a_vlm = ZENOAssistant(analyzer=vlm_err_analyzer)
        r_vlm = a_vlm.ask("Describe scene")
        self.assertFalse(r_vlm.success)
        self.assertIsNone(r_vlm.answer)
        self.assertIn("Ollama timed out", str(r_vlm.error))
        self.assertIsNone(r_vlm.timings["yolo_ms"])
        self.assertIsNone(r_vlm.timings["vlm_ms"])

    def test_requests_rejected_after_close(self) -> None:
        mock_analyzer = MagicMock(spec=HybridSceneAnalyzer)
        assistant = ZENOAssistant(analyzer=mock_analyzer)
        assistant.close()
        assistant.close()  # idempotent
        with self.assertRaises(SceneError) as ctx:
            assistant.ask("What is visible?")
        self.assertIn("closed", str(ctx.exception).lower())
        mock_analyzer.analyze_camera.assert_not_called()


class TestVisionChatCLI(unittest.TestCase):
    def test_interactive_chat_prompts_debug_and_clean_exit(self) -> None:
        resp1 = VisionResponse(
            success=True,
            question="What is in front of me?",
            answer="I see a laptop and a coffee mug.",
            object_count=1,
            detections=(Detection(label="laptop", confidence=0.91, class_id=63, bbox=(10, 20, 300, 400)),),
            timings={"yolo_ms": 48.0, "vlm_ms": 5100.0, "total_ms": 6200.0},
            error=None,
            detected_labels=("laptop",),
            frame_width=1280,
            frame_height=720,
        )
        fake_assistant = MagicMock(spec=ZENOAssistant)
        fake_assistant.vision_model = "qwen3-vl:4b"
        fake_assistant.camera_index = 0
        fake_assistant.width = 1280
        fake_assistant.height = 720
        fake_assistant.ask.return_value = resp1
        fake_assistant.__enter__.return_value = fake_assistant
        fake_assistant.__exit__.return_value = None

        out = io.StringIO()
        with patch("vision_chat.ZENOAssistant", return_value=fake_assistant), patch(
            "builtins.input",
            side_effect=["   ", "What is in front of me?", "exit"],
        ), contextlib.redirect_stdout(out):
            rc = vision_chat.main(["--debug"])

        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("ZENO Vision Ready", text)
        self.assertIn("ZENO: I see a laptop and a coffee mug.", text)
        self.assertIn("[debug] Detections (1):", text)
        self.assertIn("laptop (91%) bbox=[10, 20, 300, 400]", text)
        self.assertIn("ZENO: Goodbye.", text)
        # Empty line ignored; exit did not call ask()
        fake_assistant.ask.assert_called_once_with("What is in front of me?")
        fake_assistant.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
