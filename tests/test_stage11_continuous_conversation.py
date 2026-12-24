"""Unit and mocked end-to-end tests for Stage 11 Continuous Conversation Mode."""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import config
import main
import voice
from resource_manager import MemorySnapshot
from vision import camera as cam_mod

_REAL_SESSION_CLS = requests.Session


def _mock_resp(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


class _Clock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _RecordingTTS:
    def __init__(self, clock: _Clock | None = None, speak_duration: float = 0.0) -> None:
        self.spoken: list[str] = []
        self.stops = 0
        self.clock = clock
        self.speak_duration = speak_duration
        self.speaking = False

    def speak(self, text: str) -> None:
        if self.clock is not None and self.speak_duration:
            self.clock.advance(self.speak_duration)
        self.spoken.append(text)

    def stop(self) -> None:
        self.stops += 1
        self.speaking = False

    def is_speaking(self) -> bool:
        return self.speaking


class TestStage11Config(unittest.TestCase):
    def tearDown(self) -> None:
        importlib.reload(config)

    def test_continuous_conversation_env_defaults_and_validation(self) -> None:
        self.assertTrue(config.CONTINUOUS_CONVERSATION)
        self.assertEqual(config.CONVERSATION_TIMEOUT_SECONDS, 20.0)

        with patch.dict(
            os.environ,
            {
                "ZENO_CONTINUOUS_CONVERSATION": "false",
                "ZENO_CONVERSATION_TIMEOUT": "35",
            },
            clear=False,
        ), patch("dotenv.load_dotenv"):
            reloaded = importlib.reload(config)
            self.assertFalse(reloaded.CONTINUOUS_CONVERSATION)
            self.assertEqual(reloaded.CONVERSATION_TIMEOUT_SECONDS, 35.0)

        # Invalid env values safely fall back to defaults
        with patch.dict(
            os.environ,
            {
                "ZENO_CONTINUOUS_CONVERSATION": "maybe",
                "ZENO_CONVERSATION_TIMEOUT": "-10",
            },
            clear=False,
        ), patch("dotenv.load_dotenv"):
            reloaded_bad = importlib.reload(config)
            self.assertTrue(reloaded_bad.CONTINUOUS_CONVERSATION)
            self.assertEqual(reloaded_bad.CONVERSATION_TIMEOUT_SECONDS, 20.0)

        with patch.dict(
            os.environ,
            {"ZENO_CONVERSATION_TIMEOUT": "not_a_number"},
            clear=False,
        ), patch("dotenv.load_dotenv"):
            reloaded_nan = importlib.reload(config)
            self.assertEqual(reloaded_nan.CONVERSATION_TIMEOUT_SECONDS, 20.0)


class TestStage11ContinuousConversation(unittest.TestCase):
    def test_wake_activates_continuous_multi_turn_and_followups_without_wake(self) -> None:
        fake_tts = _RecordingTTS()
        voice.set_tts_engine(fake_tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.side_effect = [
            "Why did the developer go broke? Because he used up all his cache.",
            "Binary search cuts a sorted list in half each step.",
            "It works best on sorted arrays.",
        ]

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            "unrelated background talk",  # STANDBY -> ignored
            "Hey Zeno.",                  # STANDBY -> "Yes, I'm listening." -> ACTIVE
            "Tell me a joke.",            # ACTIVE -> cmd #1 without wake
            "Explain binary search.",     # ACTIVE -> cmd #2 without wake
            "When does it work best?",    # ACTIVE -> follow-up #3 without wake
            "exit",                       # ACTIVE -> clean exit without wake
        ]

        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            io.StringIO()
        ):
            rc = main.run_voice_mode(mock_brain)

        self.assertEqual(rc, 0)
        self.assertEqual(
            [c.args[0] for c in mock_brain.ask.call_args_list],
            ["Tell me a joke.", "Explain binary search.", "When does it work best?"],
        )
        self.assertEqual(fake_tts.spoken[0], "Yes, I'm listening.")
        self.assertEqual(fake_tts.spoken[-1], "Goodbye.")

    def test_silence_returns_to_standby_after_timeout_and_can_reactivate(self) -> None:
        clock = _Clock(initial=100.0)
        fake_tts = _RecordingTTS()
        voice.set_tts_engine(fake_tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.side_effect = ["First answer.", "Reactivated answer."]

        steps = [
            (0.0, "Hey Zeno, first question"),  # enters ACTIVE after reply at t=100
            (8.0, None),                        # t=108: silent (<20s), stays ACTIVE
            (13.0, None),                       # t=121: silent (21s>=20s) -> RETURN_TO_STANDBY -> STANDBY
            (1.0, "random chat after timeout"), # STANDBY -> ignored!
            (1.0, "Hey Zeno, second question"), # STANDBY -> wake reactivates ACTIVE
            (1.0, "Hey Zeno, exit"),
        ]
        idx = [0]

        def listen_step():
            delta, val = steps[idx[0]]
            idx[0] += 1
            clock.advance(delta)
            return val

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = listen_step

        out = io.StringIO()
        with patch("main.VoiceListener", return_value=fake_listener), patch(
            "main.time.monotonic", side_effect=clock
        ), contextlib.redirect_stdout(out):
            rc = main.run_voice_mode(mock_brain, debug=True, conversation_timeout=20.0)

        self.assertEqual(rc, 0)
        self.assertEqual(
            [c.args[0] for c in mock_brain.ask.call_args_list],
            ["first question", "second question"],
        )
        self.assertIn("RETURN_TO_STANDBY", out.getvalue())

    def test_timeout_resets_after_valid_command_and_excludes_processing_and_tts(self) -> None:
        clock = _Clock(initial=0.0)
        # TTS playback simulates 10 seconds
        fake_tts = _RecordingTTS(clock=clock, speak_duration=10.0)
        voice.set_tts_engine(fake_tts)

        def slow_brain(cmd: str) -> str:
            # Model processing takes 25 seconds (> 20s inactivity timeout!)
            clock.advance(25.0)
            return f"Processed: {cmd}"

        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.side_effect = slow_brain

        steps = [
            (0.0, "Hey Zeno"),             # t=0 (+10s speak = 10), enters ACTIVE at t=10
            (15.0, "tell me a joke"),      # t=25 (idle 15s < 20s) -> 25s proc + 10s TTS -> ACTIVE reset at t=60
            (12.0, None),                  # t=72 (idle 12s < 20s) -> STILL ACTIVE even though total time=72s
            (4.0, "another question"),     # t=76 (idle 16s < 20s) -> succeeds without wake phrase! (ends t=111)
            (21.0, None),                  # t=132 (idle 21s >= 20s) -> expires to STANDBY
            (1.0, "ignored in standby"),   # ignored
            (1.0, "Hey Zeno, exit"),
        ]
        idx = [0]

        def listen_step():
            delta, val = steps[idx[0]]
            idx[0] += 1
            clock.advance(delta)
            return val

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = listen_step

        with patch("main.VoiceListener", return_value=fake_listener), patch(
            "main.time.monotonic", side_effect=clock
        ), contextlib.redirect_stdout(io.StringIO()):
            rc = main.run_voice_mode(mock_brain, conversation_timeout=20.0)

        self.assertEqual(rc, 0)
        self.assertEqual(
            [c.args[0] for c in mock_brain.ask.call_args_list],
            ["tell me a joke", "another question"],
        )

    def test_disabled_mode_preserves_wake_per_command_behavior(self) -> None:
        fake_tts = _RecordingTTS()
        voice.set_tts_engine(fake_tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.side_effect = ["Reply one.", "Reply two."]

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            "Hey Zeno",                    # 1 follow-up turn allowed
            "first command",               # consumed -> returns to STANDBY
            "unprefixed follow up",        # STANDBY -> ignored when continuous=False
            "Hey Zeno, second command",    # requires wake again -> returns to STANDBY
            "exit",                        # in STANDBY without wake -> ignored
            "Hey Zeno, exit",              # wake + exit
        ]

        with patch("main.VoiceListener", return_value=fake_listener), patch.object(
            config, "CONTINUOUS_CONVERSATION", False
        ), contextlib.redirect_stdout(io.StringIO()):
            rc = main.run_voice_mode(mock_brain)

        self.assertEqual(rc, 0)
        self.assertEqual(
            [c.args[0] for c in mock_brain.ask.call_args_list],
            ["first command", "second command"],
        )

    def test_panic_and_explicit_sleep_commands_return_to_standby(self) -> None:
        fake_tts = _RecordingTTS()
        voice.set_tts_engine(fake_tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.return_value = "Answered."

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            "Hey Zeno, open question",     # -> ACTIVE
            "Hey Zeno stop",               # panic interrupts TTS -> STANDBY
            "should be ignored",           # in STANDBY -> ignored
            "Hey Zeno",                    # -> ACTIVE
            "stop",                        # bare stop in ACTIVE -> panic to STANDBY
            "also ignored",                # in STANDBY -> ignored
            "Yo Zeno",                     # -> ACTIVE
            "go to sleep",                 # explicit sleep -> RETURN_TO_STANDBY -> STANDBY
            "ignored after sleep",         # in STANDBY -> ignored
            "Hey Zeno, final question",    # reactivates cleanly
            "Hey Zeno, exit",
        ]

        out = io.StringIO()
        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            out
        ):
            rc = main.run_voice_mode(mock_brain, debug=True)

        self.assertEqual(rc, 0)
        self.assertEqual(
            [c.args[0] for c in mock_brain.ask.call_args_list],
            ["open question", "final question"],
        )
        self.assertGreaterEqual(fake_tts.stops, 3)
        self.assertIn("Going back to standby.", fake_tts.spoken)

    def test_self_tts_echo_ignored_in_active_mode(self) -> None:
        fake_tts = _RecordingTTS()
        voice.set_tts_engine(fake_tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.return_value = "Here is a joke."

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            "Hey Zeno",
            "Yes, I'm listening.",  # own TTS echo -> ignored, not sent to brain!
            "Tell me a joke.",
            "Here is a joke.",      # own TTS echo -> ignored!
            "exit",
        ]

        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            io.StringIO()
        ):
            rc = main.run_voice_mode(mock_brain)

        self.assertEqual(rc, 0)
        mock_brain.ask.assert_called_once_with("Tell me a joke.")

    def test_visual_ambiguous_tts_errors_transcription_errors_and_cleanup(self) -> None:
        clock = _Clock(initial=0.0)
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

        resident: list[str] = []
        brain_sess = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3:4b"}]})
        brain_sess.post.return_value = _mock_resp({"message": {"content": "I can hear you."}})

        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)

        def rm_get(url, **_kw):
            if url.endswith("/api/ps"):
                return _mock_resp({"models": [{"name": m, "size": 2500 * 1048576} for m in resident]})
            return _mock_resp({"models": [{"name": "qwen3:4b"}, {"name": "qwen3-vl:4b"}]})

        def rm_post(_url, json=None, **_kw):
            m = json["model"]
            if m in resident:
                resident.remove(m)
            return _mock_resp({"model": m, "done": True, "done_reason": "unload"})

        rm_sess.get.side_effect = rm_get
        rm_sess.post.side_effect = rm_post

        vision_sess = MagicMock(spec=_REAL_SESSION_CLS)
        vision_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3-vl:4b"}]})

        def vis_post(*_a, **_kw):
            if "qwen3-vl:4b" not in resident:
                resident.append("qwen3-vl:4b")
            return _mock_resp({"message": {"content": "There is a laptop on your desk."}})

        vision_sess.post.side_effect = vis_post

        it_sess = iter([brain_sess, rm_sess, vision_sess])

        steps = [
            (0.0, voice.TranscriptionError("whisper glitch in standby")), # stays STANDBY
            (1.0, "Hey Zeno, look at this."),                           # ambiguous -> no camera, enters ACTIVE
            (2.0, "What is in front of me?"),                           # ACTIVE visual without wake!
            (21.0, voice.TranscriptionError("glitch after timeout")),   # must NOT extend expired session -> STANDBY
            (1.0, "should be ignored now"),                             # verifies STT error returned session to STANDBY
            (1.0, "Hey Zeno, can you hear me?"),                        # reactivates cleanly
            (1.0, "exit"),                                              # exit from ACTIVE
        ]
        idx = [0]

        def listen_step():
            delta, val = steps[idx[0]]
            idx[0] += 1
            clock.advance(delta)
            if isinstance(val, Exception):
                raise val
            return val

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = listen_step

        with patch.object(requests, "Session", side_effect=lambda: next(it_sess)), patch(
            "resource_manager.OllamaResourceManager.read_system_memory",
            return_value=MemorySnapshot(available_gb=3.5, used_pct=77.0, source="psutil"),
        ), patch("main.VoiceListener", return_value=fake_listener), patch(
            "main.time.monotonic", side_effect=clock
        ), patch("ultralytics.YOLO", return_value=fake_yolo), patch.object(
            cam_mod, "cv2", fake_cv2
        ), patch.object(
            cam_mod, "_open_capture", side_effect=open_cap
        ), contextlib.redirect_stdout(io.StringIO()):
            rc = main.main(["--mode", "voice"])

        self.assertEqual(rc, 0)
        # Camera opened ONLY once (ambiguous "look at this." did not open camera)
        self.assertEqual(len(caps), 1)
        caps[0].release.assert_called_once()
        self.assertIn("There is a laptop on your desk.", fake_tts.spoken)
        self.assertIn("I can hear you.", fake_tts.spoken)
        self.assertEqual(fake_tts.spoken[-1], "Goodbye.")
        # All sessions closed cleanly on exit
        brain_sess.close.assert_called_once()
        rm_sess.close.assert_called_once()
        vision_sess.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
