"""Tests for voice loop resilience against Ollama timeouts, connection errors, and vision failures."""

from __future__ import annotations

import contextlib
import io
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
from resource_manager import MemorySnapshot, OllamaResourceManager
from vision import camera as cam_mod
from vision import scene as scene_mod

_REAL_SESSION_CLS = requests.Session


def _mock_resp(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


class _RecordingTTS:
    def __init__(self, fail_on_speak: bool = False) -> None:
        self.spoken: list[str] = []
        self.stops = 0
        self.fail_on_speak = fail_on_speak

    def speak(self, text: str) -> None:
        if self.fail_on_speak:
            raise RuntimeError("SAPI5 audio failure")
        self.spoken.append(text)

    def stop(self) -> None:
        self.stops += 1

    def is_speaking(self) -> bool:
        return False


class TestVoiceLoopResilience(unittest.TestCase):
    def test_timeout_retry_exhausted_keeps_voice_loop_alive_and_cleans_history(self) -> None:
        fake_tts = _RecordingTTS()
        voice.set_tts_engine(fake_tts)

        brain_sess = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3:4b"}]})
        # "Hey Zeno, tell me a joke." -> cold timeout + retry timeout (2 POSTs)
        # Next turn: "Hey Zeno, what is 2 plus 2?" -> succeeds (3rd POST)
        brain_sess.post.side_effect = [
            requests.exceptions.ReadTimeout("HTTPConnectionPool read timed out"),
            requests.exceptions.ReadTimeout("HTTPConnectionPool read timed out"),
            _mock_resp({"message": {"content": "Two plus two is four."}}),
        ]

        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess.get.side_effect = [
            _mock_resp({"models": []}),  # initial prepare check
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),  # recover /api/tags alive
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),  # recover /api/ps
        ]

        it_sess = iter([brain_sess, rm_sess])
        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            "Hey, Zeno",
            "Tell me a joke.",
            "Hey Zeno, what is 2 plus 2?",
            "Hey Zeno, exit",
        ]

        with patch.object(requests, "Session", side_effect=lambda: next(it_sess)), patch(
            "resource_manager.OllamaResourceManager.read_system_memory",
            return_value=MemorySnapshot(available_gb=3.5, used_pct=77.0, source="psutil"),
        ), patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            io.StringIO()
        ):
            rc = main.main(["--mode", "voice"])

        self.assertEqual(rc, 0)
        self.assertEqual(brain_sess.post.call_count, 3)
        # First reply: listening ack; second: honest spoken timeout; third: recovered answer; fourth: goodbye
        self.assertEqual(fake_tts.spoken[0], "Yes, I'm listening.")
        self.assertIn("took too long", fake_tts.spoken[1].lower())
        self.assertNotIn("httpconnectionpool", fake_tts.spoken[1].lower())
        self.assertEqual(fake_tts.spoken[2], "Two plus two is four.")
        self.assertEqual(fake_tts.spoken[3], "Goodbye.")

        # Conversation history sent on the successful post contains ONLY that turn (failed turn rolled back)
        sent_messages = brain_sess.post.call_args_list[2].kwargs["json"]["messages"]
        self.assertEqual(len(sent_messages[1:]), 1)
        self.assertEqual(sent_messages[1]["role"], "user")
        self.assertEqual(
            sent_messages[1]["content"].removesuffix(" /no_think"),
            "what is 2 plus 2?",
        )
        brain_sess.close.assert_called_once()
        rm_sess.close.assert_called_once()

    def test_ollama_connection_failure_and_subsequent_recovery_in_voice_mode(self) -> None:
        fake_tts = _RecordingTTS()
        voice.set_tts_engine(fake_tts)

        brain_sess = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3:4b"}]})
        brain_sess.post.side_effect = [
            requests.exceptions.ConnectionError("Connection refused"),
            _mock_resp({"message": {"content": "I am back online now."}}),
        ]

        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess.get.return_value = _mock_resp({"models": []})
        it_sess = iter([brain_sess, rm_sess])

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            "Hey Zeno, tell me a joke.",
            "Hey Zeno, are you there?",
            "Hey Zeno stop",
            "Hey Zeno exit",
        ]

        with patch.object(requests, "Session", side_effect=lambda: next(it_sess)), patch(
            "resource_manager.OllamaResourceManager.read_system_memory",
            return_value=MemorySnapshot(available_gb=3.5, used_pct=77.0, source="psutil"),
        ), patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            io.StringIO()
        ):
            rc = main.main(["--mode", "voice"])

        self.assertEqual(rc, 0)
        self.assertIn("ollama is not running", fake_tts.spoken[0].lower())
        self.assertEqual(fake_tts.spoken[1], "I am back online now.")
        self.assertEqual(fake_tts.spoken[2], "Goodbye.")
        self.assertGreaterEqual(fake_tts.stops, 2)

        # Failed turn did not linger in history before second turn
        second_msgs = brain_sess.post.call_args_list[1].kwargs["json"]["messages"]
        self.assertEqual(len(second_msgs[1:]), 1)
        self.assertEqual(second_msgs[1]["role"], "user")
        self.assertEqual(
            second_msgs[1]["content"].removesuffix(" /no_think"),
            "are you there?",
        )
        brain_sess.close.assert_called_once()
        rm_sess.close.assert_called_once()

    def test_voice_loop_catches_unexpected_brain_ask_exceptions_and_recovers(self) -> None:
        fake_tts = _RecordingTTS()
        voice.set_tts_engine(fake_tts)

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            "Hey Zeno, tell me a joke.",
            "Hey Zeno, check connection.",
            "Hey Zeno, what time is it?",
            "Hey Zeno, exit",
        ]
        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.side_effect = [
            requests.exceptions.Timeout("escaped timeout"),
            requests.exceptions.ConnectionError("escaped connection drop"),
            "It is half past three.",
        ]

        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            io.StringIO()
        ):
            rc = main.run_voice_mode(mock_brain)

        self.assertEqual(rc, 0)
        self.assertEqual(fake_tts.spoken[0], "The AI model took too long and timed out. Please try again.")
        self.assertIn("could not connect", fake_tts.spoken[1].lower())
        self.assertEqual(fake_tts.spoken[2], "It is half past three.")
        self.assertEqual(fake_tts.spoken[3], "Goodbye.")

    def test_visual_failure_preserves_camera_cleanup_and_keeps_voice_loop_alive(self) -> None:
        fake_tts = _RecordingTTS()
        voice.set_tts_engine(fake_tts)

        frame_img = np.zeros((480, 640, 3), dtype=np.uint8)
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
        brain_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3:4b"}]})
        brain_sess.post.return_value = _mock_resp({"message": {"content": "I am working normally."}})

        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess.get.return_value = _mock_resp({"models": []})
        rm_sess.post.return_value = _mock_resp({"model": "qwen3-vl:4b", "done": True, "done_reason": "unload"})

        vision_sess = MagicMock(spec=_REAL_SESSION_CLS)
        vision_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3-vl:4b"}]})
        vision_sess.post.side_effect = requests.exceptions.ConnectionError("VLM offline")

        it_sess = iter([brain_sess, rm_sess, vision_sess])
        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            "Hey Zeno, what is in front of me?",
            "Hey Zeno, how are you?",
            "Hey Zeno, exit",
        ]

        with patch.object(requests, "Session", side_effect=lambda: next(it_sess)), patch(
            "resource_manager.OllamaResourceManager.read_system_memory",
            return_value=MemorySnapshot(available_gb=3.5, used_pct=77.0, source="psutil"),
        ), patch("main.VoiceListener", return_value=fake_listener), patch(
            "ultralytics.YOLO", return_value=fake_yolo
        ), patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", side_effect=open_cap
        ), contextlib.redirect_stdout(io.StringIO()):
            rc = main.main(["--mode", "voice"])

        self.assertEqual(rc, 0)
        self.assertEqual(len(caps), 1)
        caps[0].release.assert_called_once()
        self.assertEqual(len(fake_tts.spoken), 3)
        self.assertIn("couldn't check with the camera", fake_tts.spoken[0].lower())
        self.assertIn("lost connection to ollama", fake_tts.spoken[0].lower())
        self.assertEqual(fake_tts.spoken[1], "I am working normally.")
        self.assertEqual(fake_tts.spoken[2], "Goodbye.")
        brain_sess.close.assert_called_once()
        rm_sess.close.assert_called_once()
        vision_sess.close.assert_called_once()

    def test_conversation_history_consistency_across_failures_and_tool_errors(self) -> None:
        brain_sess = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3:4b"}]})
        mgr = OllamaResourceManager(session=rm_sess)
        zb = brain.ZenoBrain(session=brain_sess, check_on_init=False, resource_manager=mgr)

        # Turn 1 succeeds
        brain_sess.post.return_value = _mock_resp({"message": {"content": "Hello human."}})
        self.assertEqual(zb.ask("hi"), "Hello human.")
        self.assertEqual([m["role"] for m in zb._history], ["user", "assistant"])

        # Turn 2 fails on TimeoutError before any tool -> rolled back to Turn 1 only
        rm_sess.get.side_effect = [
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),  # /api/tags alive
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),  # /api/ps after unload check
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),  # /api/ps
        ]
        brain_sess.post.side_effect = TimeoutError("socket timeout")
        timeout_reply = zb.ask("slow request")
        self.assertIn("timed out", timeout_reply.lower())
        self.assertEqual(
            zb._history,
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello human."}],
        )

        # Turn 3: tool runs in round 1, then connection drops in round 2 -> closes turn with assistant fallback
        brain_sess.post.side_effect = [
            _mock_resp(
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "find_files", "arguments": {"query": "notes"}}}
                        ],
                    }
                }
            ),
            requests.exceptions.ConnectionError("mid-turn disconnect"),
        ]
        with patch.dict(zb._tool_map, {"find_files": lambda query: f"Matched {query}"}):
            mid_err = zb.ask("find notes")
        self.assertTrue(mid_err.startswith("I ran the tool, but Ollama is not running"))
        roles = [m["role"] for m in zb._history]
        self.assertEqual(roles, ["user", "assistant", "user", "assistant", "tool", "assistant"])
        zb.close()
        mgr.close()

    def test_keyboard_interrupt_system_exit_and_tts_fallback_preserved(self) -> None:
        broken_tts = _RecordingTTS(fail_on_speak=True)
        voice.set_tts_engine(broken_tts)

        # 1. TTS failure does not crash voice loop after failed brain call
        fake_listener_tts = MagicMock()
        fake_listener_tts.listen.side_effect = [
            "Hey Zeno, tell me a joke.",
            "Hey Zeno, exit",
        ]
        mock_brain_tts = MagicMock()
        mock_brain_tts.model_name = "qwen3:4b"
        mock_brain_tts.ask.side_effect = requests.exceptions.Timeout("boom")

        err_buf = io.StringIO()
        with patch("main.VoiceListener", return_value=fake_listener_tts), contextlib.redirect_stdout(
            io.StringIO()
        ), contextlib.redirect_stderr(err_buf):
            rc = main.run_voice_mode(mock_brain_tts, debug=True)
        self.assertEqual(rc, 0)
        self.assertIn("tts error", err_buf.getvalue().lower())

        # 2. KeyboardInterrupt inside brain.ask is NOT swallowed
        fake_listener_kb = MagicMock()
        fake_listener_kb.listen.side_effect = ["Hey Zeno, cancel now"]
        mock_brain_kb = MagicMock()
        mock_brain_kb.model_name = "qwen3:4b"
        mock_brain_kb.ask.side_effect = KeyboardInterrupt()
        with patch("main.VoiceListener", return_value=fake_listener_kb), contextlib.redirect_stdout(
            io.StringIO()
        ):
            with self.assertRaises(KeyboardInterrupt):
                main.run_voice_mode(mock_brain_kb)

        # 3. SystemExit inside brain.ask is NOT swallowed
        fake_listener_se = MagicMock()
        fake_listener_se.listen.side_effect = ["Hey Zeno, abort"]
        mock_brain_se = MagicMock()
        mock_brain_se.model_name = "qwen3:4b"
        mock_brain_se.ask.side_effect = SystemExit(2)
        with patch("main.VoiceListener", return_value=fake_listener_se), contextlib.redirect_stdout(
            io.StringIO()
        ):
            with self.assertRaises(SystemExit) as ctx_se:
                main.run_voice_mode(mock_brain_se)
        self.assertEqual(ctx_se.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
