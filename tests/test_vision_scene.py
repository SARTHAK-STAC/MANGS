"""Unit tests for ZENO Vision V2.0 local scene understanding and VQA (mocked Ollama & webcam)."""

from __future__ import annotations

import base64
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import requests

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import vision
import vision_describe
from vision.camera import CameraError, CameraFrame
from vision.scene import (
    DEFAULT_NUM_PREDICT,
    DEFAULT_SCENE_PROMPT,
    DEFAULT_VISION_MODEL,
    SceneDescriber,
    SceneError,
    describe_camera_scene,
    encode_frame_to_base64,
    strip_thinking,
)


class TestSceneUnderstanding(unittest.TestCase):
    @staticmethod
    def _mock_response(payload: dict, status_code: int = 200) -> MagicMock:
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = payload
        resp.raise_for_status.return_value = None
        return resp

    def test_init_does_not_contact_ollama_and_exports_preserved(self) -> None:
        session = MagicMock(spec=requests.Session)
        describer = SceneDescriber(session=session)
        session.get.assert_not_called()
        session.post.assert_not_called()
        describer.close()
        self.assertIs(vision.SceneDescriber, SceneDescriber)
        self.assertIs(vision.SceneError, SceneError)
        self.assertTrue(hasattr(vision, "YOLODetector"))
        self.assertTrue(hasattr(vision, "WebcamCamera"))

    def test_encode_frame_to_base64_validation_and_jpeg_output(self) -> None:
        for bad in (
            None,
            np.array([], dtype=np.uint8),
            np.zeros((0, 64, 3), dtype=np.uint8),
            np.zeros((64, 64, 5), dtype=np.uint8),
        ):
            with self.assertRaises(SceneError):
                encode_frame_to_base64(bad)

        img = np.zeros((120, 160, 3), dtype=np.uint8)
        b64 = encode_frame_to_base64(img)
        raw = base64.b64decode(b64)
        self.assertTrue(raw.startswith(b"\xff\xd8"))  # JPEG SOI marker

    def test_ollama_unavailable_and_missing_vision_model(self) -> None:
        session_down = MagicMock(spec=requests.Session)
        session_down.get.side_effect = requests.exceptions.ConnectionError("refused")
        describer_down = SceneDescriber(session=session_down)
        with self.assertRaises(SceneError) as ctx_down:
            describer_down.check_availability()
        self.assertIn("Ollama is not running", str(ctx_down.exception))

        session_missing = MagicMock(spec=requests.Session)
        session_missing.get.return_value = self._mock_response({"models": [{"name": "qwen3:4b"}]})
        describer_missing = SceneDescriber(model_name="qwen3-vl:4b", session=session_missing)
        with self.assertRaises(SceneError) as ctx_missing:
            describer_missing.check_availability()
        self.assertIn("ollama pull qwen3-vl:4b", str(ctx_missing.exception))

    def test_different_questions_and_image_passed_to_ollama(self) -> None:
        session = MagicMock(spec=requests.Session)
        session.get.return_value = self._mock_response({"models": [{"name": "qwen3-vl:4b"}]})
        session.post.side_effect = [
            self._mock_response(
                {
                    "message": {
                        "role": "assistant",
                        "content": "Looking at the image...\n</think>\n\nThere is a laptop and a phone on the desk.",
                    }
                }
            ),
            self._mock_response(
                {
                    "message": {
                        "role": "assistant",
                        "content": "No, the mug is not clearly visible in the frame.",
                    }
                }
            ),
        ]

        describer = SceneDescriber(session=session)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        ans1 = describer.answer_question(frame, "What objects are on my desk?")
        ans2 = describer.describe_frame(frame, prompt="What color is the mug?")

        self.assertEqual(ans1, "There is a laptop and a phone on the desk.")
        self.assertEqual(ans2, "No, the mug is not clearly visible in the frame.")

        payload1 = session.post.call_args_list[0].kwargs["json"]
        payload2 = session.post.call_args_list[1].kwargs["json"]
        self.assertEqual(payload1["model"], "qwen3-vl:4b")
        self.assertFalse(payload1["think"])
        self.assertEqual(payload1["messages"][1]["content"], "What objects are on my desk?")
        self.assertEqual(len(payload1["messages"][1]["images"]), 1)
        self.assertTrue(
            base64.b64decode(payload1["messages"][1]["images"][0]).startswith(b"\xff\xd8")
        )
        self.assertEqual(payload2["messages"][1]["content"], "What color is the mug?")
        self.assertIn("instead of guessing", payload1["messages"][0]["content"])
        self.assertEqual(strip_thinking("<think>abc</think>Hello."), "Hello.")

    def test_empty_or_invalid_prompts_rejected(self) -> None:
        session = MagicMock(spec=requests.Session)
        describer = SceneDescriber(session=session)
        frame = np.zeros((120, 160, 3), dtype=np.uint8)

        for bad_prompt in ("", "   ", "\n\t", 123):
            with self.assertRaises(SceneError, msg=f"Should reject prompt {bad_prompt!r}"):
                describer.describe_frame(frame, prompt=bad_prompt)  # type: ignore[arg-type]
            with self.assertRaises(SceneError, msg=f"Should reject question {bad_prompt!r}"):
                describer.answer_question(frame, bad_prompt)  # type: ignore[arg-type]

        session.get.assert_not_called()
        session.post.assert_not_called()

        # Default prompt is a visual question
        self.assertTrue(DEFAULT_SCENE_PROMPT.endswith("?"))

    def test_empty_response_and_timeout_errors(self) -> None:
        session = MagicMock(spec=requests.Session)
        session.get.return_value = self._mock_response({"models": [{"name": "qwen3-vl:4b"}]})
        describer = SceneDescriber(session=session)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        session.post.return_value = self._mock_response({"message": {"content": "</think>   "}})
        with self.assertRaises(SceneError):
            describer.describe_frame(frame)

        session.post.side_effect = requests.exceptions.Timeout("timed out")
        with self.assertRaises(SceneError) as ctx_timeout:
            describer.describe_frame(frame)
        self.assertIn("timed out", str(ctx_timeout.exception))

    def test_camera_released_after_success_and_after_failures(self) -> None:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        cam_frame = CameraFrame(image=img, width=1280, height=720, fps=30.0, frame_number=1)

        # Success case: camera opened, single frame read, released
        fake_cam_ok = MagicMock()
        fake_cam_ok.read_frame.return_value = cam_frame
        fake_describer_ok = MagicMock()
        fake_describer_ok.describe_frame.return_value = "A desk with a laptop."

        with patch("vision.scene.WebcamCamera", return_value=fake_cam_ok):
            ans = describe_camera_scene(
                camera_index=0, width=1280, height=720, describer=fake_describer_ok
            )
        self.assertEqual(ans, "A desk with a laptop.")
        fake_cam_ok.open.assert_called_once()
        fake_cam_ok.read_frame.assert_called_once()
        fake_cam_ok.release.assert_called_once()

        # Camera read failure: camera released
        fake_cam_read_err = MagicMock()
        fake_cam_read_err.read_frame.side_effect = CameraError("invalid frame")
        with patch("vision.scene.WebcamCamera", return_value=fake_cam_read_err):
            with self.assertRaises(CameraError):
                describe_camera_scene(camera_index=0, describer=fake_describer_ok)
        fake_cam_read_err.release.assert_called_once()

        # Inference failure: camera released
        fake_cam_inf_err = MagicMock()
        fake_cam_inf_err.read_frame.return_value = cam_frame
        fake_describer_err = MagicMock()
        fake_describer_err.describe_frame.side_effect = SceneError("inference failed")

        with patch("vision.scene.WebcamCamera", return_value=fake_cam_inf_err):
            with self.assertRaises(SceneError):
                describe_camera_scene(
                    camera_index=2, width=1280, height=720, describer=fake_describer_err
                )
        fake_cam_inf_err.release.assert_called_once()

    def test_vision_describe_cli_vqa_and_error_handling(self) -> None:
        out = io.StringIO()
        with patch(
            "vision_describe.describe_camera_scene",
            return_value="I can see a laptop on the desk.",
        ) as mock_fn, contextlib.redirect_stdout(out):
            rc = vision_describe.main(
                ["--camera-index", "1", "--prompt", "What objects are on my desk?"]
            )

        self.assertEqual(rc, 0)
        mock_fn.assert_called_once_with(
            camera_index=1,
            width=1280,
            height=720,
            model_name="qwen3-vl:4b",
            host="http://localhost:11434",
            prompt="What objects are on my desk?",
        )
        self.assertIn("ZENO: I can see a laptop on the desk.", out.getvalue())

        # Empty prompt via CLI returns error code 1
        err_prompt = io.StringIO()
        with contextlib.redirect_stderr(err_prompt):
            rc_empty = vision_describe.main(["--prompt", "   "])
        self.assertEqual(rc_empty, 1)
        self.assertIn("question cannot be empty", err_prompt.getvalue())

        err = io.StringIO()
        with patch(
            "vision_describe.describe_camera_scene",
            side_effect=CameraError("Camera 1 unavailable"),
        ), contextlib.redirect_stderr(err):
            rc_err = vision_describe.main(["--index", "1"])
        self.assertEqual(rc_err, 1)
        self.assertIn("Camera error: Camera 1 unavailable", err.getvalue())

    def test_image_resizing_preserves_aspect_ratio_and_leaves_original_unchanged(self) -> None:
        landscape = np.random.default_rng(7).integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
        snapshot = landscape.copy()

        def decode_dims(b64_str: str) -> tuple[int, int]:
            arr = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            self.assertIsNotNone(img)
            return int(img.shape[0]), int(img.shape[1])

        # Landscape 1280x720 -> 640x360 and 512x288
        self.assertEqual(decode_dims(encode_frame_to_base64(landscape, max_image_dim=640)), (360, 640))
        self.assertEqual(decode_dims(encode_frame_to_base64(landscape, max_image_dim=512)), (288, 512))
        # Original frame never resized or mutated in place
        self.assertEqual(landscape.shape, (720, 1280, 3))
        self.assertTrue(np.array_equal(landscape, snapshot))

        # Portrait 1000x500 -> 500x250; smaller image 480x640 stays unscaled at 640
        portrait = np.zeros((1000, 500, 3), dtype=np.uint8)
        self.assertEqual(decode_dims(encode_frame_to_base64(portrait, max_image_dim=500)), (500, 250))
        small = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertEqual(decode_dims(encode_frame_to_base64(small, max_image_dim=640)), (480, 640))

        # Backward compatibility when max_image_dim omitted
        self.assertEqual(decode_dims(encode_frame_to_base64(landscape)), (720, 1280))

        # Invalid max_image_dim rejected cleanly
        for bad_dim in (0, -640, True, "640"):
            with self.assertRaises(SceneError):
                encode_frame_to_base64(landscape, max_image_dim=bad_dim)  # type: ignore[arg-type]
            with self.assertRaises(SceneError):
                SceneDescriber(max_image_dim=bad_dim)  # type: ignore[arg-type]

    def test_model_selection_timeout_generation_limits_and_backward_compatibility(self) -> None:
        session = MagicMock(spec=requests.Session)
        session.get.return_value = self._mock_response(
            {"models": [{"name": "qwen3-vl:4b"}, {"name": "qwen3-vl:2b"}]}
        )
        session.post.return_value = self._mock_response(
            {"message": {"role": "assistant", "content": "A desk and monitor are visible."}}
        )

        # Default preserves qwen3-vl:4b, keep_alive="10m", max_image_dim=None, tuned DEFAULT_NUM_PREDICT
        with patch.dict("os.environ", {}, clear=True):
            default_desc = SceneDescriber(session=session)
        self.assertEqual(default_desc.model_name, DEFAULT_VISION_MODEL)
        self.assertEqual(default_desc.model_name, "qwen3-vl:4b")
        self.assertEqual(default_desc.keep_alive, "10m")
        self.assertEqual(default_desc.num_predict, DEFAULT_NUM_PREDICT)
        self.assertIsNone(default_desc.max_image_dim)

        # Optional qwen3-vl:2b model selection + custom timeout/generation limits + max_image_dim
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        custom_desc = SceneDescriber(
            model_name="qwen3-vl:2b",
            timeout=95.0,
            check_timeout=7.5,
            keep_alive="10m",
            num_predict=1024,
            max_image_dim=512,
            session=session,
        )
        answer = custom_desc.describe_frame(frame, prompt="What is on the desk?")
        self.assertEqual(answer, "A desk and monitor are visible.")

        self.assertEqual(session.get.call_args.kwargs["timeout"], 7.5)
        post_kwargs = session.post.call_args.kwargs
        self.assertEqual(post_kwargs["timeout"], 95.0)
        payload = post_kwargs["json"]
        self.assertEqual(payload["model"], "qwen3-vl:2b")
        self.assertEqual(payload["keep_alive"], "10m")
        self.assertEqual(payload["options"]["num_predict"], 1024)
        decoded = cv2.imdecode(
            np.frombuffer(base64.b64decode(payload["messages"][1]["images"][0]), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertEqual(decoded.shape[:2], (288, 512))
        self.assertEqual(frame.shape, (720, 1280, 3))

        # Invalid num_predict rejected
        for bad_np in (0, -100, True, "512"):
            with self.assertRaises(SceneError):
                SceneDescriber(num_predict=bad_np, session=session)  # type: ignore[arg-type]

        # Generation limit truncation produces a clear SceneError diagnostic
        session.post.return_value = self._mock_response(
            {"done_reason": "length", "message": {"role": "assistant", "content": ""}}
        )
        with self.assertRaises(SceneError) as ctx_len:
            custom_desc.describe_frame(frame, prompt="Check truncation?")
        self.assertIn("generation limit", str(ctx_len.exception))

        # CLI forwards --model qwen3-vl:2b and --max-image-dim cleanly
        out = io.StringIO()
        with patch(
            "vision_describe.describe_camera_scene",
            return_value="Clean desk.",
        ) as mock_cli, contextlib.redirect_stdout(out):
            rc = vision_describe.main(["--model", "qwen3-vl:2b", "--max-image-dim", "640"])
        self.assertEqual(rc, 0)
        self.assertEqual(mock_cli.call_args.kwargs["model_name"], "qwen3-vl:2b")
        self.assertEqual(mock_cli.call_args.kwargs["max_image_dim"], 640)


if __name__ == "__main__":
    unittest.main()
