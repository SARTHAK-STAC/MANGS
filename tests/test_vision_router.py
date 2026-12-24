"""Unit tests for ZENO V2.1 Stage 8 visual intent routing and MANGS Brain integration."""

from __future__ import annotations

import contextlib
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

import brain
import main
import voice
from vision import camera as cam_mod
from vision import scene as scene_mod
from vision.router import CLARIFICATION_PROMPT, VisionRouter, classify_visual_intent

_REAL_SESSION_CLS = requests.Session


class TestVisualIntentClassification(unittest.TestCase):
    def test_explicit_visual_queries_detected(self) -> None:
        for query in (
            "What is in front of me?",
            "What objects are on my desk?",
            "Is someone standing in front of me?",
            "Is there a person visible?",
            "Is anyone visible?",
            "Describe what you can see.",
            "Read the text on the screen.",
            "What am I looking at?",
            "Can you see a person?",
            "Describe my surroundings.",
            "Check the webcam and tell me who is there.",
            "What am I holding in my hand?",
        ):
            res = classify_visual_intent(query)
            self.assertEqual(res.intent, "visual", f"Expected visual for {query!r}, got {res}")
            self.assertEqual(res.question, query.strip())

    def test_normal_conversational_and_idiomatic_see_look_watch_stay_normal(self) -> None:
        for query in (
            "What is artificial intelligence?",
            "Tell me a joke.",
            "What is the weather?",
            "Explain binary search.",
            "Can you see why this Python script failed?",
            "Let's see what tomorrow's forecast looks like.",
            "Look up how quicksort works.",
            "I like to watch a movie on weekends.",
            "What time is it on my smartwatch?",
            "Open notepad",
            "Find my resume pdf",
        ):
            res = classify_visual_intent(query)
            self.assertEqual(res.intent, "normal", f"Expected normal for {query!r}, got {res}")

    def test_ambiguous_queries_classified_as_ambiguous(self) -> None:
        for query in (
            "Can you see?",
            "Look at this.",
            "Take a look",
            "What is this?",
            "Check this out.",
            "Describe this",
            "See anything?",
        ):
            res = classify_visual_intent(query)
            self.assertEqual(res.intent, "ambiguous", f"Expected ambiguous for {query!r}, got {res}")


class TestVisionRouterAndBrainIntegration(unittest.TestCase):
    @staticmethod
    def _mock_response(payload: dict) -> MagicMock:
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = payload
        resp.raise_for_status.return_value = None
        return resp

    def test_lazy_init_no_startup_camera_and_normal_behavior_unchanged(self) -> None:
        ollama_session = MagicMock(spec=_REAL_SESSION_CLS)
        ollama_session.get.return_value = self._mock_response(
            {"models": [{"name": "qwen3:4b"}]}
        )
        ollama_session.post.return_value = self._mock_response(
            {"message": {"role": "assistant", "content": "Artificial intelligence is..."}}
        )

        with patch.object(cam_mod, "_open_capture") as mock_open, patch(
            "vision.router.ZENOAssistant"
        ) as mock_assistant_cls:
            zb = brain.ZenoBrain(session=ollama_session, check_on_init=True)
            self.assertFalse(zb.vision_router.has_assistant)
            mock_assistant_cls.assert_not_called()
            mock_open.assert_not_called()

            # Normal & ambiguous requests never create ZENOAssistant or open webcam
            normal_reply = zb.ask("What is artificial intelligence?")
            self.assertEqual(normal_reply, "Artificial intelligence is...")
            self.assertEqual(ollama_session.post.call_count, 1)

            ambig_reply = zb.ask("Look at this.")
            self.assertEqual(ambig_reply, CLARIFICATION_PROMPT)
            self.assertFalse(zb.vision_router.has_assistant)
            mock_assistant_cls.assert_not_called()
            mock_open.assert_not_called()
            # Clarification still leaves brain usable without hitting Ollama
            self.assertEqual(ollama_session.post.call_count, 1)

            zb.close()
            ollama_session.close.assert_not_called()

    def test_confirmed_visual_requests_lazy_reuse_yolo_session_and_camera_lifecycle(self) -> None:
        frame_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        caps: list[MagicMock] = []

        def open_cap(_idx):
            cap = MagicMock()
            cap.isOpened.return_value = True
            cap.read.return_value = (True, frame_img)
            caps.append(cap)
            return cap

        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4

        boxes = MagicMock()
        boxes.xyxy = np.array([[50, 40, 300, 450]])
        boxes.conf = np.array([0.89])
        boxes.cls = np.array([0])
        yolo_res = MagicMock()
        yolo_res.boxes = boxes
        yolo_res.names = {0: "person"}
        fake_yolo = MagicMock()
        fake_yolo.predict.return_value = [yolo_res]

        brain_sess = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess.post.return_value = self._mock_response(
            {"message": {"role": "assistant", "content": "Here is a joke about bugs."}}
        )

        vision_sess = MagicMock(spec=_REAL_SESSION_CLS)
        vision_sess.get.return_value = self._mock_response(
            {"models": [{"name": "qwen3-vl:4b"}]}
        )
        vision_sess.post.side_effect = [
            self._mock_response(
                {"message": {"content": "A person is sitting at a desk with a laptop."}}
            ),
            self._mock_response(
                {"message": {"content": "The text on the screen appears too blurry to read clearly."}}
            ),
        ]

        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess.get.return_value = self._mock_response({"models": []})
        rm_sess.post.return_value = self._mock_response({"model": "qwen3:4b", "done": True, "done_reason": "unload"})
        from resource_manager import OllamaResourceManager

        mgr = OllamaResourceManager(session=rm_sess)

        with patch("ultralytics.YOLO", return_value=fake_yolo) as mock_yolo_cls, patch.object(
            cam_mod, "cv2", fake_cv2
        ), patch.object(cam_mod, "_open_capture", side_effect=open_cap), patch.object(
            scene_mod.requests, "Session", return_value=vision_sess
        ):
            zb = brain.ZenoBrain(
                session=brain_sess,
                check_on_init=False,
                resource_manager=mgr,
            )
            self.assertFalse(zb.vision_router.has_assistant)

            # Normal call uses Brain Ollama only
            r_normal = zb.ask("Tell me a joke.")
            self.assertEqual(r_normal, "Here is a joke about bugs.")
            self.assertFalse(zb.vision_router.has_assistant)
            self.assertEqual(len(caps), 0)

            # Visual call 1 lazily creates ZENOAssistant
            r_vis1 = zb.ask("What objects are on my desk?")
            self.assertEqual(r_vis1, "A person is sitting at a desk with a laptop.")
            self.assertTrue(zb.vision_router.has_assistant)
            self.assertEqual(len(caps), 1)
            caps[0].release.assert_called_once()
            # Brain Ollama was NOT called to embellish or invent details
            self.assertEqual(brain_sess.post.call_count, 1)

            # Visual call 2 reuses SAME assistant, YOLO model, and vision session; opens/closes new camera
            r_vis2 = zb.ask("Read the text on the screen.")
            self.assertIn("too blurry to read clearly", r_vis2)
            self.assertEqual(len(caps), 2)
            caps[1].release.assert_called_once()
            mock_yolo_cls.assert_called_once_with("yolo11n.pt")
            self.assertEqual(fake_yolo.predict.call_count, 2)
            vision_sess.get.assert_called_once()
            self.assertEqual(vision_sess.post.call_count, 2)

            zb.close()
            zb.close()  # idempotent
            vision_sess.close.assert_called_once()
            self.assertFalse(zb.vision_router._assistant.analyzer.detector.is_loaded)

    def test_vision_failure_handled_honestly(self) -> None:
        brain_sess = MagicMock(spec=_REAL_SESSION_CLS)
        fake_assistant = MagicMock()
        fake_assistant.ask.return_value = MagicMock(
            success=False,
            answer=None,
            error="CameraError: Could not open camera index 0.",
            to_dict=lambda: {"success": False, "answer": None, "error": "CameraError"},
        )
        router = VisionRouter(assistant=fake_assistant)
        zb = brain.ZenoBrain(session=brain_sess, check_on_init=False, vision_router=router)
        try:
            reply = zb.ask("What is in front of me?")
            self.assertIn("couldn't check with the camera", reply.lower())
            self.assertIn("cameraerror", reply.lower())
            brain_sess.post.assert_not_called()
        finally:
            zb.close()
            # Injected external assistant owned by caller is not closed
            fake_assistant.close.assert_not_called()

    def test_main_startup_voice_sapi5_and_clean_shutdown(self) -> None:
        class FakeTTS:
            def __init__(self) -> None:
                self.spoken: list[str] = []

            def speak(self, text: str) -> None:
                self.spoken.append(text)

            def stop(self) -> None:
                pass

            def is_speaking(self) -> bool:
                return False

        fake_tts = FakeTTS()
        voice.set_tts_engine(fake_tts)

        frame_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        caps: list[MagicMock] = []

        def open_cap(_idx):
            cap = MagicMock()
            cap.isOpened.return_value = True
            cap.read.return_value = (True, frame_img)
            caps.append(cap)
            return cap

        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4
        fake_yolo = MagicMock()
        yolo_res = MagicMock()
        yolo_res.boxes = None
        fake_yolo.predict.return_value = [yolo_res]

        brain_sess = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess.get.return_value = self._mock_response({"models": [{"name": "qwen3:4b"}]})
        brain_sess.post.return_value = self._mock_response(
            {"message": {"role": "assistant", "content": "Why did the programmer quit? No arrays."}}
        )

        vision_sess = MagicMock(spec=_REAL_SESSION_CLS)
        vision_sess.get.return_value = self._mock_response(
            {"models": [{"name": "qwen3-vl:4b"}]}
        )
        vision_sess.post.return_value = self._mock_response(
            {"message": {"content": "I see a wooden desk and a mug."}}
        )

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            "Hey Zeno, tell me a joke",
            "Hey Zeno, what objects are on my desk?",
            "Hey Zeno, exit",
        ]

        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess.get.return_value = self._mock_response({"models": []})
        rm_sess.post.return_value = self._mock_response({"done": True, "done_reason": "unload"})

        out = io.StringIO()
        session_iter = iter([brain_sess, rm_sess, vision_sess])

        with patch.object(
            requests, "Session", side_effect=lambda: next(session_iter)
        ), patch("ultralytics.YOLO", return_value=fake_yolo), patch.object(
            cam_mod, "cv2", fake_cv2
        ), patch.object(cam_mod, "_open_capture", side_effect=open_cap), patch(
            "main.VoiceListener", return_value=fake_listener
        ), contextlib.redirect_stdout(out):
            rc = main.main(["--mode", "voice"])

        self.assertEqual(rc, 0)
        # Only 1 camera capture for the visual turn; joke turn did not touch camera
        self.assertEqual(len(caps), 1)
        caps[0].release.assert_called_once()
        self.assertEqual(
            fake_tts.spoken,
            [
                "Why did the programmer quit? No arrays.",
                "I see a wooden desk and a mug.",
                "Goodbye.",
            ],
        )
        brain_sess.close.assert_called_once()
        vision_sess.close.assert_called_once()

        # RouteResult JSON serialization sanity check
        sample_json = json.loads(
            json.dumps(
                VisionRouter()
                .route("What is the weather?")
                .to_dict()
            )
        )
        self.assertFalse(sample_json["handled"])
        self.assertEqual(sample_json["intent"], "normal")


if __name__ == "__main__":
    unittest.main()
