"""Tests for voice-first startup, subtitle UI updates, TTS sync, and recovery."""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import config
import main
import subtitle_ui
import voice
from subtitle_ui import NullSubtitleUI, UIStatus


class _RecordingUI:
    """In-memory SubtitleController recording every state, subtitle, and error update."""

    def __init__(self) -> None:
        self.statuses: list[tuple[str, str]] = []
        self.user_subtitles: list[str] = []
        self.assistant_subtitles: list[tuple[str, str | None]] = []
        self.errors: list[str] = []
        self.cleared_errors: int = 0
        self.cleared_subtitles: int = 0
        self.close_requests: int = 0

    def set_status(self, status: UIStatus | str, detail: str = "") -> None:
        label = status.value if isinstance(status, UIStatus) else str(status)
        self.statuses.append((label, detail))

    def set_user_subtitle(self, text: str) -> None:
        self.user_subtitles.append(text)

    def set_assistant_subtitle(self, text: str, spoken_prefix: str | None = None) -> None:
        self.assistant_subtitles.append((text, spoken_prefix))

    def set_error(self, message: str) -> None:
        self.errors.append(message)

    def clear_error(self) -> None:
        self.cleared_errors += 1

    def clear_subtitles(self) -> None:
        self.cleared_subtitles += 1

    def request_close(self) -> None:
        self.close_requests += 1


class _FakeTTS:
    """Minimal TTS double with optional subtitle callback and error injection."""

    def __init__(self, *, fail_on_speak: bool = False, speaking_polls: int = 0) -> None:
        self.spoken: list[str] = []
        self.stops = 0
        self.fail_on_speak = fail_on_speak
        self._speaking_polls = speaking_polls
        self._callback = None

    def set_subtitle_callback(self, callback) -> None:
        self._callback = callback

    def speak(self, text: str) -> None:
        if self.fail_on_speak:
            raise RuntimeError("SAPI5 device busy")
        self.spoken.append(text)
        if self._callback is not None:
            self._callback("start", text, "")
            words = text.split()
            if words:
                first_word = words[0]
                self._callback("word", text, first_word)
            self._callback("end", text, text)

    def stop(self) -> None:
        self.stops += 1

    def is_speaking(self) -> bool:
        if self._speaking_polls > 0:
            self._speaking_polls -= 1
            return True
        return False


class TestVoiceFirstStartupAndConfig(unittest.TestCase):
    def tearDown(self) -> None:
        importlib.reload(config)

    def test_default_mode_is_voice_and_text_is_explicit(self) -> None:
        default_args = main.parse_args([])
        self.assertEqual(default_args.mode, "voice")
        self.assertFalse(default_args.no_ui)

        no_ui_args = main.parse_args(["--no-ui"])
        self.assertEqual(no_ui_args.mode, "voice")
        self.assertTrue(no_ui_args.no_ui)

        text_args = main.parse_args(["--mode", "text", "--debug"])
        self.assertEqual(text_args.mode, "text")
        self.assertTrue(text_args.debug)

    def test_main_without_args_launches_voice_mode_by_default(self) -> None:
        fake_brain = MagicMock()
        fake_brain.model_name = "qwen3:4b"
        with patch("main.ZenoBrain", return_value=fake_brain), patch(
            "main.run_voice_mode", return_value=0
        ) as mock_voice, patch("main.run_text_mode") as mock_text, contextlib.redirect_stdout(
            io.StringIO()
        ):
            rc = main.main([])

        self.assertEqual(rc, 0)
        mock_voice.assert_called_once()
        mock_text.assert_not_called()
        fake_brain.close.assert_called_once()

    def test_voice_first_env_overrides(self) -> None:
        with patch.dict(
            os.environ,
            {
                "ZENO_SUBTITLE_UI": "false",
                "ZENO_PAUSE_MIC_DURING_TTS": "false",
                "ZENO_MIC_RECONNECT_ATTEMPTS": "5",
                "ZENO_MIC_RECONNECT_DELAY": "0.5",
                "ZENO_TTS_MIC_GUARD_TAIL": "0.25",
            },
            clear=False,
        ), patch("dotenv.load_dotenv"):
            reloaded = importlib.reload(config)
            self.assertFalse(reloaded.SUBTITLE_UI_ENABLED)
            self.assertFalse(reloaded.PAUSE_MIC_DURING_TTS)
            self.assertEqual(reloaded.MIC_RECONNECT_ATTEMPTS, 5)
            self.assertEqual(reloaded.MIC_RECONNECT_DELAY_SECONDS, 0.5)
            self.assertEqual(reloaded.TTS_MIC_GUARD_TAIL_SECONDS, 0.25)

    def test_should_launch_subtitle_ui_respects_flags_and_tty(self) -> None:
        fake_tty = MagicMock()
        fake_tty.isatty.return_value = True
        fake_pipe = MagicMock()
        fake_pipe.isatty.return_value = False

        with patch.object(config, "SUBTITLE_UI_ENABLED", True):
            with patch.object(sys, "stdout", fake_tty):
                self.assertTrue(main._should_launch_subtitle_ui(main.parse_args([])))
                self.assertFalse(main._should_launch_subtitle_ui(main.parse_args(["--no-ui"])))
                self.assertFalse(main._should_launch_subtitle_ui(main.parse_args(["--mode", "text"])))
            with patch.object(sys, "stdout", fake_pipe):
                self.assertFalse(main._should_launch_subtitle_ui(main.parse_args([])))
            with patch.object(sys, "stdout", None):
                self.assertTrue(main._should_launch_subtitle_ui(main.parse_args([])))

        with patch.object(config, "SUBTITLE_UI_ENABLED", False), patch.object(sys, "stdout", fake_tty):
            self.assertFalse(main._should_launch_subtitle_ui(main.parse_args([])))


class TestVoiceFirstPipelineAndSubtitles(unittest.TestCase):
    def test_full_pipeline_statuses_subtitles_followup_and_return_to_listening(self) -> None:
        ui = _RecordingUI()
        tts = _FakeTTS()
        voice.set_tts_engine(tts)

        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.side_effect = [
            "It is sunny today.",
            "Tomorrow looks clear too.",
        ]

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = [
            "Hey Zeno, what is the weather?",
            "What about tomorrow?",  # continuous follow-up without wake phrase
            "exit",
        ]

        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            io.StringIO()
        ):
            rc = main.run_voice_mode(mock_brain, ui=ui)

        self.assertEqual(rc, 0)
        status_names = [s for s, _ in ui.statuses]
        self.assertEqual(status_names[0], UIStatus.INITIALIZING.value)
        self.assertIn(UIStatus.LISTENING.value, status_names)
        self.assertIn(UIStatus.HEARING.value, status_names)
        self.assertIn(UIStatus.THINKING.value, status_names)
        self.assertIn(UIStatus.SPEAKING.value, status_names)

        # Verify automatic return to Listening after first response
        first_speak_idx = status_names.index(UIStatus.SPEAKING.value)
        self.assertIn(UIStatus.LISTENING.value, status_names[first_speak_idx + 1 :])

        # Verify user and assistant subtitles updated, including TTS word-level prefix sync
        self.assertIn("what is the weather?", ui.user_subtitles)
        self.assertIn("What about tomorrow?", ui.user_subtitles)
        self.assertIn(("It is sunny today.", "It"), ui.assistant_subtitles)
        self.assertIn(("It is sunny today.", "It is sunny today."), ui.assistant_subtitles)
        self.assertIn(("Tomorrow looks clear too.", "Tomorrow"), ui.assistant_subtitles)
        self.assertEqual(tts.spoken, ["It is sunny today.", "Tomorrow looks clear too.", "Goodbye."])
        # Callback cleaned up on exit
        self.assertIsNone(tts._callback)

    def test_wake_only_activates_and_updates_subtitles(self) -> None:
        ui = _RecordingUI()
        tts = _FakeTTS()
        voice.set_tts_engine(tts)

        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        fake_listener = MagicMock()
        fake_listener.listen.side_effect = ["Hey Zeno", "exit"]

        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            io.StringIO()
        ):
            rc = main.run_voice_mode(mock_brain, ui=ui)

        self.assertEqual(rc, 0)
        self.assertIn("Hey Zeno", ui.user_subtitles)
        self.assertIn(("Yes, I'm listening.", None), ui.assistant_subtitles)
        self.assertEqual(tts.spoken, ["Yes, I'm listening.", "Goodbye."])

    def test_mic_guard_waits_for_tts_playback_to_avoid_self_echo(self) -> None:
        ui = _RecordingUI()
        # 1st poll enters guard (3->2), 2nd poll sleeps (2->1), 3rd poll sleeps (1->0), 4th exits.
        tts = _FakeTTS(speaking_polls=3)
        voice.set_tts_engine(tts)

        with patch.object(config, "PAUSE_MIC_DURING_TTS", True), patch.object(
            config, "TTS_MIC_GUARD_TAIL_SECONDS", 0.0
        ), patch("main.time.sleep") as mock_sleep:
            waited = main._wait_for_tts_playback(ui=ui)

        self.assertTrue(waited)
        self.assertEqual(mock_sleep.call_count, 2)
        self.assertEqual(ui.statuses[0][0], UIStatus.SPEAKING.value)

        # Disabled flag bypasses wait immediately
        tts_skip = _FakeTTS(speaking_polls=3)
        voice.set_tts_engine(tts_skip)
        with patch.object(config, "PAUSE_MIC_DURING_TTS", False):
            self.assertFalse(main._wait_for_tts_playback(ui=ui))

    def test_mid_session_mic_disconnect_recovers_and_reports_errors(self) -> None:
        ui = _RecordingUI()
        tts = _FakeTTS()
        voice.set_tts_engine(tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.return_value = "Back online."

        first_listener = MagicMock()
        first_listener.listen.side_effect = voice.MicrophoneUnavailableError("USB mic unplugged")
        recovered_listener = MagicMock()
        recovered_listener.listen.side_effect = ["Hey Zeno, status check", "exit"]

        with patch(
            "main.VoiceListener",
            side_effect=[
                first_listener,
                voice.MicrophoneUnavailableError("still missing"),
                recovered_listener,
            ],
        ), patch.object(config, "MIC_RECONNECT_ATTEMPTS", 2), patch.object(
            config, "MIC_RECONNECT_DELAY_SECONDS", 0.01
        ), patch("main.time.sleep"), contextlib.redirect_stdout(
            io.StringIO()
        ), contextlib.redirect_stderr(
            io.StringIO()
        ):
            rc = main.run_voice_mode(mock_brain, ui=ui)

        self.assertEqual(rc, 0)
        self.assertTrue(any("USB mic unplugged" in e for e in ui.errors))
        self.assertIn((UIStatus.ERROR.value, "Microphone disconnected"), ui.statuses)
        mock_brain.ask.assert_called_once_with("status check")
        self.assertEqual(tts.spoken, ["Back online.", "Goodbye."])

    def test_mid_session_mic_disconnect_exits_cleanly_after_retries_exhausted(self) -> None:
        ui = _RecordingUI()
        tts = _FakeTTS()
        voice.set_tts_engine(tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"

        broken_listener = MagicMock()
        broken_listener.listen.side_effect = voice.MicrophoneUnavailableError("device lost")

        with patch(
            "main.VoiceListener",
            side_effect=[
                broken_listener,
                voice.MicrophoneUnavailableError("still gone 1"),
                voice.MicrophoneUnavailableError("still gone 2"),
            ],
        ), patch.object(config, "MIC_RECONNECT_ATTEMPTS", 2), patch.object(
            config, "MIC_RECONNECT_DELAY_SECONDS", 0.01
        ), patch("main.time.sleep"), contextlib.redirect_stderr(io.StringIO()):
            rc = main.run_voice_mode(mock_brain, ui=ui)

        self.assertEqual(rc, 1)
        self.assertTrue(any("device lost" in e for e in ui.errors))

    def test_tts_failure_surfaces_ui_error_and_returns_to_listening(self) -> None:
        ui = _RecordingUI()
        broken_tts = _FakeTTS(fail_on_speak=True)
        voice.set_tts_engine(broken_tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.return_value = "Here is your answer."

        fake_listener = MagicMock()
        fake_listener.listen.side_effect = ["Hey Zeno, hello", "exit"]

        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            io.StringIO()
        ):
            rc = main.run_voice_mode(mock_brain, ui=ui)

        self.assertEqual(rc, 0)
        self.assertIn(("Here is your answer.", None), ui.assistant_subtitles)
        self.assertTrue(any("Speech output unavailable" in e for e in ui.errors))
        self.assertIn(UIStatus.LISTENING.value, [s for s, _ in ui.statuses])

    def test_stop_event_exits_voice_loop_cleanly(self) -> None:
        ui = _RecordingUI()
        tts = _FakeTTS()
        voice.set_tts_engine(tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        fake_listener = MagicMock()

        stop_event = threading.Event()
        stop_event.set()

        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            io.StringIO()
        ):
            rc = main.run_voice_mode(mock_brain, ui=ui, stop_event=stop_event)

        self.assertEqual(rc, 0)
        fake_listener.listen.assert_not_called()
        self.assertEqual(tts.stops, 1)

    def test_pyttsx3_word_callback_sync_and_error_isolation(self) -> None:
        events: list[tuple[str, str, str]] = []
        captured_cb = {}

        fake_engine = MagicMock()

        def fake_connect(topic, cb):
            captured_cb[topic] = cb
            return "tok-1"

        busy_seq = iter([True, False])

        def fake_iterate():
            if "started-word" in captured_cb:
                captured_cb["started-word"]("started-word", location=0, length=5)
                captured_cb["started-word"]("started-word", location=6, length=4)

        fake_engine.connect.side_effect = fake_connect
        fake_engine.isBusy.side_effect = lambda: next(busy_seq, False)
        fake_engine.iterate.side_effect = fake_iterate

        with patch.object(voice, "pyttsx3") as mock_pyttsx3:
            mock_pyttsx3.init.return_value = fake_engine
            engine = voice.Pyttsx3TTSEngine()
            engine.set_subtitle_callback(lambda ev, full, pre: events.append((ev, full, pre)))
            engine.speak("Hello Zeno")
            engine.wait_until_done(timeout=2.0)

        self.assertEqual(events[0], ("start", "Hello Zeno", ""))
        self.assertIn(("word", "Hello Zeno", "Hello"), events)
        self.assertIn(("word", "Hello Zeno", "Hello Zeno"), events)
        self.assertEqual(events[-1], ("end", "Hello Zeno", "Hello Zeno"))
        fake_engine.disconnect.assert_called_once_with("tok-1")

    def test_subtitle_ui_factory_falls_back_gracefully(self) -> None:
        self.assertIsInstance(subtitle_ui.create_subtitle_ui(enabled=False), NullSubtitleUI)
        with patch.object(subtitle_ui, "is_tkinter_available", return_value=False):
            self.assertIsInstance(subtitle_ui.create_subtitle_ui(enabled=True), NullSubtitleUI)
            rc = subtitle_ui.run_with_subtitle_ui(lambda ui, ev: 7, enabled=True)
            self.assertEqual(rc, 7)


if __name__ == "__main__":
    unittest.main()
