"""Tests for Stage 12 latency optimizations, env configuration, and timing instrumentation."""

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
import speech_recognition as sr

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import brain
import config
import main
import voice
from resource_manager import MemorySnapshot, OllamaResourceManager


def _mock_resp(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


class TestStage12ConfigAndSettings(unittest.TestCase):
    def tearDown(self) -> None:
        importlib.reload(config)

    def test_latency_env_overrides_and_safe_fallbacks(self) -> None:
        self.assertEqual(config.LISTEN_TIMEOUT_SECONDS, 4.0)
        self.assertEqual(config.PAUSE_THRESHOLD_SECONDS, 0.6)
        self.assertEqual(config.NON_SPEAKING_DURATION_SECONDS, 0.35)
        self.assertEqual(config.PHRASE_THRESHOLD_SECONDS, 0.25)
        self.assertEqual(config.MIN_SPEECH_DURATION_SECONDS, 0.15)
        self.assertEqual(config.STT_BEAM_SIZE, 1)
        self.assertEqual(config.OLLAMA_NUM_PREDICT, 768)
        self.assertEqual(config.MAX_HISTORY_MESSAGES, 12)
        self.assertEqual(config.TTS_RATE, 200)
        self.assertTrue(config.TTS_PREWARM)

        with patch.dict(
            os.environ,
            {
                "ZENO_LISTEN_TIMEOUT": "3.0",
                "ZENO_PAUSE_THRESHOLD": "0.5",
                "ZENO_NON_SPEAKING_DURATION": "0.9",  # clamped <= pause_threshold (0.5)
                "ZENO_STT_BEAM_SIZE": "2",
                "ZENO_OLLAMA_NUM_PREDICT": "256",
                "ZENO_MAX_HISTORY_MESSAGES": "8",
                "ZENO_TTS_RATE": "215",
                "ZENO_TTS_PREWARM": "false",
            },
            clear=False,
        ), patch("dotenv.load_dotenv"):
            reloaded = importlib.reload(config)
            self.assertEqual(reloaded.LISTEN_TIMEOUT_SECONDS, 3.0)
            self.assertEqual(reloaded.PAUSE_THRESHOLD_SECONDS, 0.5)
            self.assertEqual(reloaded.NON_SPEAKING_DURATION_SECONDS, 0.5)
            self.assertEqual(reloaded.STT_BEAM_SIZE, 2)
            self.assertEqual(reloaded.OLLAMA_NUM_PREDICT, 256)
            self.assertEqual(reloaded.MAX_HISTORY_MESSAGES, 8)
            self.assertEqual(reloaded.TTS_RATE, 215)
            self.assertFalse(reloaded.TTS_PREWARM)

        # Invalid numeric values fall back safely
        with patch.dict(
            os.environ,
            {
                "ZENO_PAUSE_THRESHOLD": "-1",
                "ZENO_STT_BEAM_SIZE": "abc",
                "ZENO_OLLAMA_NUM_PREDICT": "0",
            },
            clear=False,
        ), patch("dotenv.load_dotenv"):
            bad = importlib.reload(config)
            self.assertEqual(bad.PAUSE_THRESHOLD_SECONDS, 0.6)
            self.assertEqual(bad.STT_BEAM_SIZE, 1)
            self.assertEqual(bad.OLLAMA_NUM_PREDICT, 768)


class TestStage12Instrumentation(unittest.TestCase):
    def test_whisper_uses_beam_size_1_and_records_timings(self) -> None:
        fake_model = MagicMock()
        fake_model.transcribe.return_value = ([MagicMock(text="Hey Zeno")], MagicMock())
        samples = (np.ones(8000, dtype=np.int16) * 5000).tobytes()
        clip = sr.AudioData(samples, sample_rate=16000, sample_width=2)

        with patch("faster_whisper.WhisperModel", return_value=fake_model):
            tr = voice.LocalWhisperTranscriber()
            text = tr.transcribe_audio_data(clip)

        self.assertEqual(text, "Hey Zeno")
        self.assertEqual(fake_model.transcribe.call_args.kwargs["beam_size"], 1)
        self.assertIsNotNone(tr.last_timings["model_load_ms"])
        self.assertIsNotNone(tr.last_timings["transcribe_ms"])

    def test_voice_listener_vad_params_and_timing_checkpoints(self) -> None:
        mic_ctx = MagicMock()
        mic_ctx.stream = MagicMock()
        fake_mic = MagicMock()
        fake_mic.__enter__.return_value = mic_ctx
        fake_rec = MagicMock()
        samples = (np.ones(16000, dtype=np.int16) * 4000).tobytes()  # 1.0s audio
        clip = sr.AudioData(samples, sample_rate=16000, sample_width=2)
        fake_rec.listen.return_value = clip

        fake_tr = MagicMock()
        fake_tr.transcribe_audio_data.return_value = "Hey Zeno, tell me a joke."
        fake_tr.last_timings = {"model_load_ms": 12.5, "transcribe_ms": 45.0}

        with patch("voice._create_microphone", return_value=fake_mic) as mock_create, patch(
            "voice.sr.Recognizer", return_value=fake_rec
        ):
            listener = voice.VoiceListener(transcriber=fake_tr)
            heard = listener.listen()

        self.assertEqual(heard, "Hey Zeno, tell me a joke.")
        # Microphone created only once during init
        mock_create.assert_called_once()
        self.assertEqual(fake_rec.pause_threshold, config.PAUSE_THRESHOLD_SECONDS)
        self.assertEqual(fake_rec.non_speaking_duration, config.NON_SPEAKING_DURATION_SECONDS)
        self.assertEqual(fake_rec.phrase_threshold, config.PHRASE_THRESHOLD_SECONDS)

        lt = listener.last_timings
        for key in (
            "listen_wait_ms",
            "speech_detected_ms",
            "speech_end_ms",
            "audio_duration_ms",
            "whisper_ms",
            "whisper_load_ms",
            "total_listen_ms",
        ):
            self.assertIn(key, lt)
            self.assertIsInstance(lt[key], float)
        self.assertAlmostEqual(lt["audio_duration_ms"], 1000.0, delta=5.0)

    def test_brain_transient_nothink_clean_history_and_ollama_metrics(self) -> None:
        sess = MagicMock(spec=requests.Session)
        sess.get.return_value = _mock_resp({"models": [{"name": "qwen3:4b"}]})
        sess.post.return_value = _mock_resp(
            {
                "message": {"role": "assistant", "content": "2 plus 2 is 4."},
                "load_duration": 150_000_000,
                "prompt_eval_duration": 90_000_000,
                "eval_duration": 400_000_000,
                "prompt_eval_count": 120,
                "eval_count": 8,
            }
        )
        rm_sess = MagicMock(spec=requests.Session)
        rm_sess.get.return_value = _mock_resp({"models": []})
        mgr = OllamaResourceManager(session=rm_sess)
        with patch.object(
            mgr,
            "read_system_memory",
            return_value=MemorySnapshot(available_gb=5.0, used_pct=65.0, source="psutil"),
        ):
            zb = brain.ZenoBrain(session=sess, check_on_init=True, resource_manager=mgr)
            ans = zb.ask("What is 2 plus 2?")

        self.assertEqual(ans, "2 plus 2 is 4.")
        # Outgoing request carries /no_think, stored history stays pure user text
        sent_user = sess.post.call_args.kwargs["json"]["messages"][-1]["content"]
        self.assertTrue(sent_user.endswith("/no_think"))
        self.assertEqual(zb._history[0]["content"], "What is 2 plus 2?")

        bt = zb.last_timings
        self.assertAlmostEqual(bt["ollama_load_ms"], 150.0, delta=1.0)
        self.assertAlmostEqual(bt["first_token_ms"], 240.0, delta=1.0)
        self.assertAlmostEqual(bt["eval_ms"], 400.0, delta=1.0)
        self.assertEqual(bt["eval_tokens"], 8)
        self.assertIsNotNone(bt["check_ms"])
        self.assertIsNotNone(bt["prep_ms"])
        zb.close()
        mgr.close()

    def test_debug_timing_summary_output_in_voice_mode(self) -> None:
        class FakeTTS:
            def __init__(self) -> None:
                self.spoken: list[str] = []
                self.last_timings = {"dispatch_ms": 0.4, "playback_ms": 210.0}

            def prewarm(self) -> None:
                pass

            def speak(self, text: str) -> None:
                self.spoken.append(text)

            def stop(self) -> None:
                pass

            def is_speaking(self) -> bool:
                return False

        voice.set_tts_engine(FakeTTS())
        fake_listener = MagicMock()
        fake_listener.last_timings = {
            "listen_wait_ms": 50.0,
            "speech_detected_ms": 50.0,
            "speech_end_ms": 950.0,
            "whisper_ms": 380.0,
        }
        fake_listener.listen.side_effect = ["Hey Zeno, tell me a joke.", "exit"]

        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.return_value = "Here is a quick joke."
        mock_brain.last_timings = {
            "check_ms": 12.0,
            "prep_ms": 4.0,
            "unload_ms": 0.0,
            "ollama_load_ms": 0.0,
            "first_token_ms": 85.0,
            "generation_ms": 920.0,
        }

        out = io.StringIO()
        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            out
        ):
            rc = main.run_voice_mode(mock_brain, debug=True)

        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("[debug] timings:", text)
        self.assertIn("whisper=380.0ms", text)
        self.assertIn("first_token=85.0ms", text)
        self.assertIn("generation=920.0ms", text)
        self.assertIn("tts_start=", text)


if __name__ == "__main__":
    unittest.main()
