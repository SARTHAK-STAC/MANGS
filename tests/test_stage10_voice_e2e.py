"""End-to-end mocked tests for Stage 10 MANGS voice + ZENO vision integration."""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests
import speech_recognition as sr

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import main
import voice
from resource_manager import MemorySnapshot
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
            raise RuntimeError("SAPI5 audio playback error")
        self.spoken.append(text)

    def stop(self) -> None:
        self.stops += 1

    def is_speaking(self) -> bool:
        return False


class TestStage10VoiceEndToEnd(unittest.TestCase):
    def test_voice_pipeline_normal_visual_ambiguous_switching_and_cleanup(self) -> None:
        # Build real VoiceListener -> LocalWhisperTranscriber path with mocked hardware/Whisper
        audio_samples = (np.ones(8000, dtype=np.int16) * 6000).tobytes()
        audio_clip = sr.AudioData(audio_samples, sample_rate=16000, sample_width=2)

        mic_ctx = MagicMock()
        mic_ctx.stream = MagicMock()
        fake_mic = MagicMock()
        fake_mic.__enter__.return_value = mic_ctx

        fake_rec = MagicMock()
        fake_rec.listen.return_value = audio_clip

        spoken_utterances = [
            "what is the weather today",  # non-wake -> ignored
            None,  # silence -> ignored
            "Hey Zeno, tell me a joke.",  # normal #1
            "Hey Zeno, what objects are on my desk?",  # visual #1
            "Hey Zeno, look at this.",  # ambiguous -> clarification, no camera
            "Hey Zeno, explain binary search.",  # normal #2 (switches back from vision)
            "Hey Zeno, is there a person visible?",  # visual #2 (switches to vision, reuses assistant)
            "Hey Zeno, exit",  # clean exit
        ]
        utt_idx = [0]

        fake_whisper = MagicMock()

        def transcribe_side_effect(*_a, **_kw):
            text = spoken_utterances[utt_idx[0]]
            utt_idx[0] += 1
            if text is None:
                return ([], MagicMock())
            return ([MagicMock(text=text)], MagicMock())

        fake_whisper.transcribe.side_effect = transcribe_side_effect

        fake_tts = _RecordingTTS()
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

        resident: list[str] = []
        brain_sess = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3:4b"}]})
        normal_replies = [
            "I couldn't find my keyboard.",
            "Binary search halves a sorted array repeatedly.",
        ]
        b_idx = [0]

        def brain_post(*_a, **_kw):
            if "qwen3:4b" not in resident:
                resident.append("qwen3:4b")
            ans = normal_replies[b_idx[0]]
            b_idx[0] += 1
            return _mock_resp({"message": {"content": ans}})

        brain_sess.post.side_effect = brain_post

        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        unloaded_models: list[str] = []

        def rm_get(url, **_kw):
            if url.endswith("/api/ps"):
                return _mock_resp({"models": [{"name": m, "size": 2500 * 1048576} for m in resident]})
            return _mock_resp({"models": [{"name": "qwen3:4b"}, {"name": "qwen3-vl:4b"}]})

        def rm_post(_url, json=None, **_kw):
            m = json["model"]
            unloaded_models.append(m)
            if m in resident:
                resident.remove(m)
            return _mock_resp({"model": m, "done": True, "done_reason": "unload"})

        rm_sess.get.side_effect = rm_get
        rm_sess.post.side_effect = rm_post

        vision_sess = MagicMock(spec=_REAL_SESSION_CLS)
        vision_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3-vl:4b"}]})
        vis_replies = [
            "A laptop and notebook are on your desk.",
            "Yes, there is a person visible.",
        ]
        v_idx = [0]

        def vis_post(*_a, **_kw):
            if "qwen3-vl:4b" not in resident:
                resident.append("qwen3-vl:4b")
            ans = vis_replies[v_idx[0]]
            v_idx[0] += 1
            return _mock_resp({"message": {"content": ans}})

        vision_sess.post.side_effect = vis_post

        sess_iter = iter([brain_sess, rm_sess, vision_sess])
        transcriber = voice.LocalWhisperTranscriber()

        out = io.StringIO()
        with patch("voice._create_microphone", return_value=fake_mic), patch(
            "voice.sr.Recognizer", return_value=fake_rec
        ), patch("voice.get_whisper_transcriber", return_value=transcriber), patch(
            "faster_whisper.WhisperModel", return_value=fake_whisper
        ), patch.object(
            requests, "Session", side_effect=lambda: next(sess_iter)
        ), patch(
            "resource_manager.OllamaResourceManager.read_system_memory",
            return_value=MemorySnapshot(available_gb=3.6, used_pct=76.0, source="psutil"),
        ), patch(
            "ultralytics.YOLO", return_value=fake_yolo
        ) as mock_yolo_cls, patch.object(
            cam_mod, "cv2", fake_cv2
        ), patch.object(
            cam_mod, "_open_capture", side_effect=open_cap
        ), contextlib.redirect_stdout(
            out
        ):
            rc = main.main(["--mode", "voice"])

        self.assertEqual(rc, 0)
        # Camera opened ONLY for the 2 confirmed visual questions and closed after each
        self.assertEqual(len(caps), 2)
        for cap in caps:
            cap.release.assert_called_once()
        # Same YOLO model & vision HTTP session reused across visual switches
        mock_yolo_cls.assert_called_once()
        self.assertEqual(fake_yolo.predict.call_count, 2)
        vision_sess.get.assert_called_once()
        # Model switching evicted inactive models instead of leaving both resident
        self.assertEqual(unloaded_models, ["qwen3:4b", "qwen3-vl:4b", "qwen3:4b"])
        # Spoken SAPI5 responses match normal, verbatim visual, clarification, and goodbye
        self.assertEqual(
            fake_tts.spoken,
            [
                "I couldn't find my keyboard.",
                "A laptop and notebook are on your desk.",
                voice.strip_wake("It sounds like you might want me to check with the camera, or refer to something else. If you want me to look using the webcam, please ask clearly, for example: 'What is in front of me?' or 'What objects are on my desk?'"),
                "Binary search halves a sorted array repeatedly.",
                "Yes, there is a person visible.",
                "Goodbye.",
            ],
        )
        # Clean shutdown closed Brain, ResourceManager, and Vision sessions
        brain_sess.close.assert_called_once()
        rm_sess.close.assert_called_once()
        vision_sess.close.assert_called_once()

    def test_voice_failures_mic_whisper_timeout_sapi5_and_cleanup(self) -> None:
        # 1. Startup microphone failure -> Brain still closed cleanly
        brain_sess_mic = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess_mic.get.return_value = _mock_resp({"models": [{"name": "qwen3:4b"}]})
        rm_sess_mic = MagicMock(spec=_REAL_SESSION_CLS)
        it_mic = iter([brain_sess_mic, rm_sess_mic])
        err_mic = io.StringIO()
        with patch.object(requests, "Session", side_effect=lambda: next(it_mic)), patch(
            "main.VoiceListener",
            side_effect=voice.MicrophoneUnavailableError("No mic available"),
        ), contextlib.redirect_stderr(err_mic):
            rc_mic = main.main(["--mode", "voice"])
        self.assertEqual(rc_mic, 1)
        self.assertIn("No mic available", err_mic.getvalue())
        brain_sess_mic.close.assert_called_once()
        rm_sess_mic.close.assert_called_once()

        # 2. Whisper error -> SAPI5 failure -> Timeout recovery exhausted -> Clean exit
        broken_tts = _RecordingTTS(fail_on_speak=True)
        voice.set_tts_engine(broken_tts)

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            voice.TranscriptionError("whisper broken"),
            "Hey Zeno, what is artificial intelligence?",
            "Hey Zeno, exit",
        ]

        brain_sess_to = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess_to.get.return_value = _mock_resp({"models": [{"name": "qwen3:4b"}]})
        brain_sess_to.post.side_effect = requests.exceptions.Timeout("Ollama timed out")

        rm_sess_to = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess_to.get.side_effect = [
            _mock_resp({"models": []}),
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),
            _mock_resp({"models": []}),
            _mock_resp({"models": []}),
        ]
        it_to = iter([brain_sess_to, rm_sess_to])

        out = io.StringIO()
        err = io.StringIO()
        with patch.object(requests, "Session", side_effect=lambda: next(it_to)), patch(
            "resource_manager.OllamaResourceManager.read_system_memory",
            return_value=MemorySnapshot(available_gb=3.4, used_pct=78.0, source="psutil"),
        ), patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            out
        ), contextlib.redirect_stderr(
            err
        ):
            rc_err = main.main(["--mode", "voice", "--debug"])

        self.assertEqual(rc_err, 0)
        self.assertIn("timed out", out.getvalue().lower())
        self.assertIn("tts error", err.getvalue().lower())
        brain_sess_to.close.assert_called_once()
        rm_sess_to.close.assert_called_once()

        # 3. Pyttsx3 worker COM init failure degrades gracefully without crashing
        with patch.object(voice, "pyttsx3") as mock_pyttsx3:
            mock_pyttsx3.init.side_effect = RuntimeError("SAPI5 COM init failed")
            engine = voice.Pyttsx3TTSEngine()
            engine.speak("Hello ZENO")
            engine.wait_until_done(timeout=2.0)
            self.assertFalse(engine.is_speaking())

    def test_text_mode_remains_functional_alongside_voice(self) -> None:
        brain_sess = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3:4b"}]})
        brain_sess.post.return_value = _mock_resp(
            {"message": {"content": "AI is software that performs tasks requiring intelligence."}}
        )
        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess.get.return_value = _mock_resp({"models": []})
        it_txt = iter([brain_sess, rm_sess])

        out = io.StringIO()
        with patch.object(requests, "Session", side_effect=lambda: next(it_txt)), patch(
            "builtins.input",
            side_effect=["What is artificial intelligence?", "Look at this.", "exit"],
        ), contextlib.redirect_stdout(out):
            rc = main.main(["--mode", "text"])

        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("AI is software that performs tasks requiring intelligence.", text)
        self.assertIn("If you want me to look using the webcam", text)
        self.assertIn("ZENO: Goodbye.", text)
        brain_sess.close.assert_called_once()
        rm_sess.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
