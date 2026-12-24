"""Automated migration verification tests for ZENO (Phases 1-2)."""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import brain
import config
import main
import requests
import tools
import voice


class TestImportsAndTools(unittest.TestCase):
    def test_tool_registration_preserved(self) -> None:
        names = [fn.__name__ for fn in tools.TOOLS]
        self.assertEqual(
            names,
            ["open_app", "open_website", "search_web", "system_status", "find_files"],
        )

    def test_ollama_tool_schemas_valid(self) -> None:
        zb = brain.ZenoBrain(check_on_init=False)
        try:
            self.assertEqual(len(zb._tool_schemas), 5)
            for schema, fn in zip(zb._tool_schemas, tools.TOOLS):
                self.assertEqual(schema["type"], "function")
                self.assertEqual(schema["function"]["name"], fn.__name__)
                self.assertIn("parameters", schema["function"])
                self.assertEqual(schema["function"]["parameters"]["type"], "object")
        finally:
            zb.close()


class TestConfigAndBackwardCompatibility(unittest.TestCase):
    def test_identity_and_ollama_defaults(self) -> None:
        self.assertEqual(config.NAME, "ZENO")
        self.assertEqual(config.WAKE_PHRASE, "Hey Zeno")
        self.assertEqual(config.LLM_PROVIDER, "ollama")
        self.assertEqual(config.OLLAMA_MODEL, "qwen3:4b")
        self.assertEqual(config.OLLAMA_HOST, "http://localhost:11434")
        self.assertEqual(
            config.FAST_REPLY_TOOLS,
            ("open_app", "open_website", "search_web", "system_status"),
        )

    def test_env_configuration_and_mic_fallback(self) -> None:
        with patch.dict(
            os.environ,
            {
                "ZENO_LLM_PROVIDER": "ollama",
                "ZENO_OLLAMA_MODEL": "qwen3:8b",
                "ZENO_OLLAMA_HOST": "http://127.0.0.1:11434/",
                "MANGS_MIC_INDEX": "3",
            },
            clear=False,
        ):
            os.environ.pop("ZENO_MIC_INDEX", None)
            with patch("dotenv.load_dotenv"):
                reloaded = importlib.reload(config)
                self.assertEqual(reloaded.LLM_PROVIDER, "ollama")
                self.assertEqual(reloaded.OLLAMA_MODEL, "qwen3:8b")
                self.assertEqual(reloaded.OLLAMA_HOST, "http://127.0.0.1:11434")
                self.assertEqual(reloaded.MIC_DEVICE_INDEX, 3)

        importlib.reload(config)


class TestWakePhraseMatching(unittest.TestCase):
    def test_primary_wake_phrase_and_stripping(self) -> None:
        self.assertTrue(voice.is_wake("Hey Zeno"))
        self.assertEqual(voice.strip_wake("Hey Zeno"), "")
        self.assertTrue(voice.is_wake("Hey Zeno, open notepad"))
        self.assertEqual(voice.strip_wake("Hey Zeno, open notepad"), "open notepad")
        self.assertTrue(voice.is_wake("Hey, Zeno! how's my battery?"))
        self.assertEqual(voice.strip_wake("Hey, Zeno! how's my battery?"), "how's my battery?")

    def test_conservative_variants_and_fuzzy_matches(self) -> None:
        for variant in ("hey xeno", "hey zino", "hey zeeno", "hey geno", "heyzeno"):
            self.assertTrue(voice.is_wake(f"{variant} open calculator"), variant)
            self.assertEqual(voice.strip_wake(f"{variant} open calculator"), "open calculator")

        # Fuzzy match on Zeno token + greeting
        fuzzy_res = voice.match_wake("Hey zero, search ESP32")
        self.assertTrue(fuzzy_res.matched)
        self.assertEqual(fuzzy_res.stripped, "search ESP32")

        hay_res = voice.match_wake("Hay Zeno, open chrome")
        self.assertTrue(hay_res.matched)
        self.assertEqual(hay_res.stripped, "open chrome")

    def test_rejects_common_words_and_false_positives(self) -> None:
        for phrase in (
            "",
            "hey",
            "zen",
            "zero",
            "hello",
            "hey there",
            "hey guys",
            "hey then",
            "hey siri open notes",
            "the zero hour",
            "what is my battery",
        ):
            self.assertFalse(voice.is_wake(phrase), f"Should not match: {phrase!r}")


class TestBrainIdentityAndPanic(unittest.TestCase):
    def test_system_prompt_and_alias(self) -> None:
        self.assertIs(brain.MangsBrain, brain.ZenoBrain)
        prompt = brain.build_system_prompt()
        self.assertIn("ZENO", prompt)
        self.assertIn("JARVIS-inspired", prompt)
        self.assertIn("Prompt-injection protection", prompt)

    def test_panic_phrases(self) -> None:
        self.assertTrue(main._is_panic("Hey Zeno stop"))
        self.assertTrue(main._is_panic("Zeno stop"))
        self.assertTrue(main._is_panic("Hey Xeno, stop!"))
        self.assertFalse(main._is_panic("Hey Zeno, open notepad"))


class TestModesStartup(unittest.TestCase):
    def test_text_mode_startup_and_prefix_stripping(self) -> None:
        mock_brain = MagicMock()
        mock_brain.model_name = "gemini-2.5-flash"
        mock_brain.ask.return_value = "Notepad is open."

        buf = io.StringIO()
        with patch(
            "builtins.input",
            side_effect=["Hey Zeno, open notepad", "Hey Zeno stop", "exit"],
        ), contextlib.redirect_stdout(buf):
            main.run_text_mode(mock_brain, debug=True)

        out = buf.getvalue()
        self.assertIn("ZENO ready in text mode", out)
        mock_brain.ask.assert_called_once_with("open notepad")
        self.assertIn("ZENO: Notepad is open.", out)
        self.assertIn("ZENO: Stopped. Returning to idle.", out)
        self.assertIn("ZENO: Goodbye.", out)

    def test_voice_mode_startup_followup_and_panic(self) -> None:
        class FakeTTS:
            def __init__(self) -> None:
                self.spoken: list[str] = []
                self.stops = 0

            def speak(self, text: str) -> None:
                self.spoken.append(text)

            def stop(self) -> None:
                self.stops += 1

            def is_speaking(self) -> bool:
                return False

        fake_tts = FakeTTS()
        voice.set_tts_engine(fake_tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "gemini-2.5-flash"
        mock_brain.ask.return_value = "CPU 12 percent."

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            "hey there",
            "Hey Zeno",
            "how's my battery and CPU?",
            "Hey Zeno stop",
            "Hey Zeno exit",
        ]

        buf = io.StringIO()
        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(buf):
            rc = main.run_voice_mode(mock_brain, debug=True, mic_index=1)

        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("ZENO listening in voice mode", out)
        mock_brain.ask.assert_called_once_with("how's my battery and CPU?")
        self.assertIn("Yes, I'm listening.", fake_tts.spoken)
        self.assertIn("CPU 12 percent.", fake_tts.spoken)
        self.assertGreaterEqual(fake_tts.stops, 2)

    def test_voice_mode_handles_mic_unavailable_gracefully(self) -> None:
        mock_brain = MagicMock()
        err = io.StringIO()
        with patch(
            "main.VoiceListener",
            side_effect=voice.MicrophoneUnavailableError("No mic found"),
        ), contextlib.redirect_stderr(err):
            rc = main.run_voice_mode(mock_brain)
        self.assertEqual(rc, 1)
        self.assertIn("Microphone error: No mic found", err.getvalue())

    def test_wake_test_startup_no_gemini(self) -> None:
        fake_listener = MagicMock()
        fake_listener.listen.side_effect = ["Hey Zeno", "hey there"] + [None] * 8

        buf = io.StringIO()
        with patch("main.VoiceListener", return_value=fake_listener), patch(
            "main.ZenoBrain", side_effect=AssertionError("Gemini must not be called")
        ), contextlib.redirect_stdout(buf):
            rc = main.main(["--mode", "wake-test", "--mic-index", "7"])

        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("ZENO wake-phrase calibration test", out)
        self.assertIn("Say 'Hey Zeno'", out)
        self.assertIn("ZENO Wake Test Summary", out)


class TestMicrophoneStreamSafety(unittest.TestCase):
    def test_safe_microphone_surfaces_open_error_and_closes_cleanly(self) -> None:
        with patch("voice._SafeMicrophone.get_pyaudio") as mock_get_pa:
            pa_mod = mock_get_pa.return_value
            pa_inst = pa_mod.PyAudio.return_value
            pa_inst.get_device_count.return_value = 10
            pa_inst.get_device_info_by_index.return_value = {"defaultSampleRate": 44100.0}
            pa_inst.open.side_effect = OSError(-9998, "Invalid number of channels")

            mic = voice._SafeMicrophone(device_index=7)
            with self.assertRaises(OSError):
                with mic:
                    pass
            self.assertIsNone(mic.stream)
            self.assertIsNone(mic.audio)
            self.assertGreaterEqual(pa_inst.terminate.call_count, 2)

    def test_safe_microphone_exit_handles_none_stream(self) -> None:
        with patch("voice._SafeMicrophone.get_pyaudio") as mock_get_pa:
            pa_mod = mock_get_pa.return_value
            pa_inst = pa_mod.PyAudio.return_value
            pa_inst.get_device_count.return_value = 1
            pa_inst.get_default_input_device_info.return_value = {"defaultSampleRate": 44100.0}

            mic = voice._SafeMicrophone(device_index=None)
            mic.stream = None
            mic.audio = pa_inst
            mic.__exit__(None, None, None)
            self.assertIsNone(mic.stream)
            self.assertIsNone(mic.audio)
            pa_inst.terminate.assert_called()

    def test_validate_input_device_rejects_output_only_device(self) -> None:
        with patch("pyaudio.PyAudio") as mock_pa_cls:
            pa = mock_pa_cls.return_value
            pa.get_device_count.return_value = 10
            pa.get_device_info_by_index.return_value = {
                "name": "Speakers (Realtek(R) Audio)",
                "maxInputChannels": 0,
            }
            with self.assertRaises(voice.MicrophoneUnavailableError) as ctx:
                voice._validate_input_device(7)
            self.assertIn("0 input channels", str(ctx.exception))
            pa.terminate.assert_called_once()

    def test_voice_listener_accepts_infinite_timeout(self) -> None:
        with patch("voice._create_microphone") as mock_create_mic, patch(
            "voice.sr.Recognizer"
        ) as mock_rec_cls:
            mic_ctx = MagicMock()
            mic_ctx.stream = MagicMock()
            mock_mic = MagicMock()
            mock_mic.__enter__.return_value = mic_ctx
            mock_create_mic.return_value = mock_mic
            rec = mock_rec_cls.return_value
            fake_audio = MagicMock()
            rec.listen.return_value = fake_audio

            fake_transcriber = MagicMock()
            fake_transcriber.transcribe_audio_data.return_value = "Hey Zeno, system status"

            listener = voice.VoiceListener(
                device_index=1,
                timeout=None,
                phrase_time_limit=None,
                transcriber=fake_transcriber,
            )
            heard = listener.listen()
            self.assertEqual(heard, "Hey Zeno, system status")
            rec.listen.assert_called_once_with(
                mic_ctx, timeout=None, phrase_time_limit=None
            )
            fake_transcriber.transcribe_audio_data.assert_called_once_with(fake_audio)


class TestLocalWhisperSTT(unittest.TestCase):
    def _make_audio_data(self, amplitude: int = 8000, rate: int = 44100, seconds: float = 0.5):
        import numpy as np
        import speech_recognition as sr

        samples = (np.ones(int(rate * seconds), dtype=np.int16) * amplitude).tobytes()
        return sr.AudioData(samples, sample_rate=rate, sample_width=2)

    def test_audio_conversion_normalizes_to_16khz_float32(self) -> None:
        import numpy as np

        audio = self._make_audio_data(amplitude=16384, rate=48000, seconds=0.5)
        arr = voice.audio_data_to_float32(audio)
        self.assertIsNotNone(arr)
        self.assertEqual(arr.dtype, np.float32)
        self.assertAlmostEqual(len(arr), 8000, delta=100)
        self.assertGreaterEqual(float(arr.min()), -1.0)
        self.assertLessEqual(float(arr.max()), 1.0)

    def test_empty_or_silent_audio_skips_model(self) -> None:
        import speech_recognition as sr

        empty_audio = sr.AudioData(b"", sample_rate=16000, sample_width=2)
        silent_audio = self._make_audio_data(amplitude=0, rate=16000, seconds=0.5)
        short_audio = self._make_audio_data(amplitude=5000, rate=16000, seconds=0.02)

        transcriber = voice.LocalWhisperTranscriber()
        with patch.object(transcriber, "get_model") as mock_get_model:
            self.assertIsNone(transcriber.transcribe_audio_data(empty_audio))
            self.assertIsNone(transcriber.transcribe_audio_data(silent_audio))
            self.assertIsNone(transcriber.transcribe_audio_data(short_audio))
            mock_get_model.assert_not_called()

    def test_model_loaded_lazily_only_once_and_reused(self) -> None:
        fake_seg1 = MagicMock(text=" Hey Zeno, ")
        fake_seg2 = MagicMock(text="open notepad ")
        fake_model = MagicMock()
        fake_model.transcribe.return_value = ([fake_seg1, fake_seg2], MagicMock())

        with patch("faster_whisper.WhisperModel", return_value=fake_model) as mock_cls:
            transcriber = voice.LocalWhisperTranscriber(
                model_name="small", device="cpu", compute_type="int8", language="en"
            )
            mock_cls.assert_not_called()

            audio = self._make_audio_data(amplitude=8000, rate=16000, seconds=0.5)
            text1 = transcriber.transcribe_audio_data(audio)
            text2 = transcriber.transcribe_audio_data(audio)

            self.assertEqual(text1, "Hey Zeno, open notepad")
            self.assertEqual(text2, "Hey Zeno, open notepad")
            mock_cls.assert_called_once_with("small", device="cpu", compute_type="int8")
            self.assertEqual(fake_model.transcribe.call_count, 2)

    def test_model_load_and_transcribe_errors_wrapped(self) -> None:
        audio = self._make_audio_data(amplitude=8000, rate=16000, seconds=0.5)

        with patch("faster_whisper.WhisperModel", side_effect=RuntimeError("download failed")):
            transcriber = voice.LocalWhisperTranscriber()
            with self.assertRaises(voice.TranscriptionError) as ctx:
                transcriber.transcribe_audio_data(audio)
            self.assertIn("Failed to load faster-whisper model", str(ctx.exception))

        bad_model = MagicMock()
        bad_model.transcribe.side_effect = ValueError("corrupt tensor")
        with patch("faster_whisper.WhisperModel", return_value=bad_model):
            transcriber2 = voice.LocalWhisperTranscriber()
            with self.assertRaises(voice.TranscriptionError) as ctx2:
                transcriber2.transcribe_audio_data(audio)
            self.assertIn("Local speech transcription failed", str(ctx2.exception))

    def test_missing_faster_whisper_raises_clear_error(self) -> None:
        transcriber = voice.LocalWhisperTranscriber()
        with patch.dict(sys.modules, {"faster_whisper": None}):
            with self.assertRaises(voice.TranscriptionError) as ctx:
                transcriber.get_model()
            self.assertIn("faster-whisper is not installed", str(ctx.exception))

    def test_voice_mode_handles_transcription_error_once_without_crashing(self) -> None:
        class FakeTTS:
            def __init__(self) -> None:
                self.spoken: list[str] = []
                self.stops = 0

            def speak(self, text: str) -> None:
                self.spoken.append(text)

            def stop(self) -> None:
                self.stops += 1

            def is_speaking(self) -> bool:
                return False

        fake_tts = FakeTTS()
        voice.set_tts_engine(fake_tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "gemini-2.5-flash"

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            voice.TranscriptionError("model missing"),
            voice.TranscriptionError("model missing"),
            "Zeno stop",
            "Hey Zeno exit",
        ]

        buf = io.StringIO()
        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(buf):
            rc = main.run_voice_mode(mock_brain, debug=True)

        self.assertEqual(rc, 0)
        self.assertEqual(
            sum("Local speech transcription hit an error" in s for s in fake_tts.spoken),
            1,
        )
        self.assertGreaterEqual(fake_tts.stops, 1)

    def test_mic_test_diagnostic_output(self) -> None:
        import mic_test

        fake_listener = MagicMock()
        fake_listener._mic.SAMPLE_RATE = 44100
        fake_listener.recognizer.energy_threshold = 180.0
        fake_listener.listen.return_value = "Hey Zeno, how's my battery?"

        buf = io.StringIO()
        with patch("mic_test.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(buf):
            rc = mic_test.main(["--mic-index", "1"])

        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("model=small", out)
        self.assertIn("device=cpu", out)
        self.assertIn("compute_type=int8", out)
        self.assertIn("Speak now", out)
        self.assertIn("Recognized sentence: Hey Zeno, how's my battery?", out)

    def test_recognize_google_not_in_active_files(self) -> None:
        for filename in ("voice.py", "main.py", "mic_test.py"):
            content = (MANGS_DIR / filename).read_text(encoding="utf-8")
            self.assertNotIn("recognize_google", content, f"{filename} still references recognize_google")


class TestOllamaBrain(unittest.TestCase):
    @staticmethod
    def _mock_response(payload: dict, status_code: int = 200) -> MagicMock:
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = payload
        resp.raise_for_status.return_value = None
        return resp

    def test_ollama_connection_and_model_availability(self) -> None:
        session = MagicMock(spec=requests.Session)
        session.get.return_value = self._mock_response(
            {"models": [{"name": "qwen3:4b"}]}
        )
        zb = brain.ZenoBrain(session=session, check_on_init=True)
        session.get.assert_called_once_with(
            "http://localhost:11434/api/tags",
            timeout=config.OLLAMA_CHECK_TIMEOUT_SECONDS,
        )
        self.assertEqual(zb.model_name, "qwen3:4b")

    def test_ollama_not_running_and_model_unavailable(self) -> None:
        session_down = MagicMock(spec=requests.Session)
        session_down.get.side_effect = requests.exceptions.ConnectionError("refused")
        with self.assertRaises(brain.OllamaUnavailableError) as ctx_down:
            brain.ZenoBrain(session=session_down, check_on_init=True)
        self.assertIn("Ollama is not running", str(ctx_down.exception))

        session_missing = MagicMock(spec=requests.Session)
        session_missing.get.return_value = self._mock_response(
            {"models": [{"name": "llama3:8b"}]}
        )
        with self.assertRaises(brain.OllamaUnavailableError) as ctx_missing:
            brain.ZenoBrain(model_name="qwen3:4b", session=session_missing, check_on_init=True)
        self.assertIn("ollama pull qwen3:4b", str(ctx_missing.exception))

    def test_successful_chat_thinking_suppressed_and_history_retained(self) -> None:
        session = MagicMock(spec=requests.Session)
        session.post.side_effect = [
            self._mock_response(
                {
                    "message": {
                        "role": "assistant",
                        "content": "<think>Internal reasoning here.</think>\nI am ZENO, online and ready.",
                        "thinking": "hidden field",
                    }
                }
            ),
            self._mock_response(
                {
                    "message": {
                        "role": "assistant",
                        "content": "You greeted me and asked who I am.",
                    }
                }
            ),
        ]

        zb = brain.ZenoBrain(session=session, check_on_init=False)
        reply1 = zb.ask("Who are you?")
        self.assertEqual(reply1, "I am ZENO, online and ready.")
        self.assertNotIn("<think>", reply1)
        self.assertNotIn("</think>", reply1)
        self.assertNotIn("Internal reasoning", reply1)

        # Verify pre-opened template case (only closing </think> tag in content)
        self.assertEqual(
            brain.strip_thinking("Internal thought process\n</think>\n\nClean ZENO reply."),
            "Clean ZENO reply.",
        )

        sent_payload = session.post.call_args_list[0].kwargs["json"]
        self.assertEqual(sent_payload["model"], "qwen3:4b")
        self.assertFalse(sent_payload["think"])
        self.assertFalse(sent_payload["stream"])
        self.assertEqual(sent_payload["keep_alive"], config.OLLAMA_KEEP_ALIVE)
        self.assertEqual(sent_payload["messages"][0]["role"], "system")

        reply2 = zb.ask("What did I just ask?")
        self.assertEqual(reply2, "You greeted me and asked who I am.")
        second_messages = session.post.call_args_list[1].kwargs["json"]["messages"]
        roles = [m["role"] for m in second_messages]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])

    def test_tool_calls_fast_reply_and_non_fast_reply_roundtrip(self) -> None:
        session = MagicMock(spec=requests.Session)
        # Turn 1: open_app (in FAST_REPLY_TOOLS) -> skips 2nd Ollama call
        # Turn 2: find_files (NOT in FAST_REPLY_TOOLS) -> sends tool result back to Ollama
        session.post.side_effect = [
            self._mock_response(
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "open_app", "arguments": {"app_name": "notepad"}}}
                        ],
                    }
                }
            ),
            self._mock_response(
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "find_files", "arguments": '{"query": "resume pdf"}'}}
                        ],
                    }
                }
            ),
            self._mock_response(
                {
                    "message": {
                        "role": "assistant",
                        "content": "<think>summarize</think>I found resume.pdf in Downloads.",
                    }
                }
            ),
        ]

        logged_outputs: list[tuple[str, dict, str]] = []
        zb = brain.ZenoBrain(
            session=session,
            check_on_init=False,
            on_tool_output=lambda n, a, r: logged_outputs.append((n, a, r)),
        )
        with patch.dict(
            zb._tool_map,
            {
                "open_app": lambda app_name: f"Opened {app_name}.",
                "find_files": lambda query: "Found matching files:\n1. C:\\Users\\me\\Downloads\\resume.pdf",
            },
        ):
            r1 = zb.ask("open notepad")
            r2 = zb.ask("find my resume pdf")

        self.assertEqual(r1, "Opened notepad.")
        self.assertEqual(r2, "I found resume.pdf in Downloads.")
        self.assertEqual(session.post.call_count, 3)
        self.assertEqual(logged_outputs[0][0], "open_app")
        self.assertEqual(logged_outputs[1][0], "find_files")

    def test_timeout_unknown_tool_and_loop_limit(self) -> None:
        session_timeout = MagicMock(spec=requests.Session)
        session_timeout.post.side_effect = requests.exceptions.Timeout("read timed out")
        zb_timeout = brain.ZenoBrain(session=session_timeout, check_on_init=False)
        res_timeout = zb_timeout.ask("hello")
        self.assertIn("timed out", res_timeout.lower())
        self.assertEqual(zb_timeout._history, [])

        # Loop cap (6 tool calls stops at max 5 rounds) and unregistered tool safety
        session_loop = MagicMock(spec=requests.Session)
        session_loop.post.return_value = self._mock_response(
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "evil_shell", "arguments": {"cmd": "rm -rf /"}}}
                    ],
                }
            }
        )
        zb_loop = brain.ZenoBrain(session=session_loop, check_on_init=False)
        res_loop = zb_loop.ask("do something")
        self.assertEqual(session_loop.post.call_count, 5)
        self.assertIn("step limit", res_loop.lower())
        tool_msgs = [m for m in zb_loop._history if m.get("role") == "tool"]
        self.assertTrue(all("Unknown or unregistered tool" in m["content"] for m in tool_msgs))

    def test_history_trim_preserves_user_boundary_and_no_gemini_used(self) -> None:
        session = MagicMock(spec=requests.Session)
        session.post.return_value = self._mock_response(
            {"message": {"role": "assistant", "content": "Okay."}}
        )
        zb = brain.ZenoBrain(session=session, check_on_init=False, max_history_messages=4)
        for i in range(6):
            zb.ask(f"turn {i}")
        self.assertLessEqual(len(zb._history), 4)
        self.assertEqual(zb._history[0]["role"], "user")

        with self.assertRaises(ValueError):
            brain.ZenoBrain(provider="gemini", check_on_init=False)

        for filename in ("brain.py", "main.py", "config.py", "voice.py"):
            content = (MANGS_DIR / filename).read_text(encoding="utf-8")
            self.assertNotIn("google.genai", content, f"{filename} still imports google.genai")


if __name__ == "__main__":
    unittest.main()
