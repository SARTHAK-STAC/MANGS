"""Unit tests for MANGS 15 default wake phrases, overrides, and false-positive rejection."""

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

import config
import main
import voice


EXPECTED_DEFAULT_PHRASES = (
    "Zeno",
    "Yo Zeno",
    "What's up Zeno",
    "Hello Zeno",
    "Zeno sunn",
    "Hey Zeno",
    "Okay Zeno",
    "Hi Zeno",
    "Listen Zeno",
    "Wake up Zeno",
    "Oye Zeno",
    "Are you there Zeno?",
    "Zeno, listen",
    "Zeno ji",
    "Is that all?",
)


class _RecordingTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stops = 0

    def speak(self, text: str) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        self.stops += 1

    def is_speaking(self) -> bool:
        return False


class TestCustomWakePhrases(unittest.TestCase):
    def tearDown(self) -> None:
        if config.WAKE_PHRASES != config.DEFAULT_WAKE_PHRASES:
            importlib.reload(config)

    def test_fifteen_default_wake_phrases_and_env_override(self) -> None:
        self.assertEqual(config.DEFAULT_WAKE_PHRASES, EXPECTED_DEFAULT_PHRASES)
        self.assertEqual(len(config.DEFAULT_WAKE_PHRASES), 15)
        self.assertEqual(config.WAKE_PHRASES, config.DEFAULT_WAKE_PHRASES)

        with patch.dict(os.environ, {"ZENO_WAKE_PHRASES": "Okay Zeno, Hi Zeno"}, clear=False):
            with patch("dotenv.load_dotenv"):
                reloaded = importlib.reload(config)
                self.assertEqual(reloaded.WAKE_PHRASES, ("Okay Zeno", "Hi Zeno"))
                self.assertTrue(voice.is_wake("Okay Zeno, open notepad"))
                self.assertTrue(voice.is_wake("OK Zeno, open chrome"))
                self.assertTrue(voice.is_wake("Hi Zeno!"))
                # Unconfigured defaults and their aliases do not fire while override is active
                self.assertFalse(voice.is_wake("Oye Zeno, open notepad"))
                self.assertFalse(voice.is_wake("Zeno, open notepad"))
                self.assertFalse(voice.is_wake("Oh, hey, Xenon."))
                self.assertFalse(voice.is_wake("Hello, Zanon."))
                self.assertFalse(voice.is_wake("Does that know?"))
                self.assertFalse(voice.is_wake("Is that all?"))

        with patch.dict(os.environ, {"ZENO_WAKE_PHRASES": "Zeno; Zeno, listen"}, clear=False):
            with patch("dotenv.load_dotenv"):
                reloaded = importlib.reload(config)
                self.assertEqual(reloaded.WAKE_PHRASES, ("Zeno", "Zeno, listen"))
                self.assertTrue(voice.is_wake("Zeno, listen, open calculator"))
                self.assertEqual(voice.strip_wake("Zeno, listen, open calculator"), "open calculator")

        importlib.reload(config)

    def test_all_fifteen_phrases_bare_and_with_commands_case_punctuation_variants(self) -> None:
        # 1-14 bare phrases + assistant-addressed bare form for #15 ("Is that all, Zeno?")
        bare_cases = (
            ("Zeno", "Zeno"),
            ("yo zeno!", "yo zeno"),
            ("What's up, Zeno?", "What's up, Zeno"),
            ("HELLO, ZENO.", "HELLO, ZENO"),
            ("Zeno sunn", "Zeno sunn"),
            ("Hey, Zeno!", "Hey, Zeno"),
            ("Okay Zeno.", "Okay Zeno"),
            ("Hi Zeno!", "Hi Zeno"),
            ("Listen, Zeno.", "Listen, Zeno"),
            ("Wake up Zeno!", "Wake up Zeno"),
            ("Oye Zeno!", "Oye Zeno"),
            ("Are you there Zeno?", "Are you there Zeno"),
            ("Zeno, listen", "Zeno, listen"),
            ("Zeno ji!", "Zeno ji"),
            ("Is that all?", "Is that all"),
            ("Is that all, Zeno?", "Is that all, Zeno"),
            ("Oh, hey, Xenon.", "Oh, hey, Xenon"),
            ("Hey, Zanon.", "Hey, Zanon"),
            ("Hello, Zanon.", "Hello, Zanon"),
            ("Does that know?", "Does that know"),
        )
        for utterance, expected_phrase in bare_cases:
            res = voice.match_wake(utterance)
            self.assertTrue(res.matched, f"Expected bare match for {utterance!r}: {res}")
            self.assertEqual(res.matched_phrase, expected_phrase, utterance)
            self.assertEqual(res.stripped, "", utterance)

        # Phrase + command across all 15 + Whisper / Hindi-English variations + longest-first overlap
        command_cases = (
            ("Zeno, open notepad", "Zeno", "open notepad"),
            ("YO, ZENO! what is on my desk?", "YO, ZENO", "what is on my desk?"),
            ("Whats up Zeno open chrome", "Whats up Zeno", "open chrome"),
            ("What is up, Zeno? Check battery", "What is up, Zeno", "Check battery"),
            ("Hello Zeno, how's my battery?", "Hello Zeno", "how's my battery?"),
            ("Zeno sunn, open calculator", "Zeno sunn", "open calculator"),
            ("Zeno sun, what is in front of me?", "Zeno sun", "what is in front of me?"),
            ("Zeno suno, open notepad", "Zeno suno", "open notepad"),
            ("Zeno सुन open notepad", "Zeno सुन", "open notepad"),
            ("Hey Zeno, explain binary search", "Hey Zeno", "explain binary search"),
            ("heyzeno open terminal", "heyzeno", "open terminal"),
            ("OK Zeno, list my files", "OK Zeno", "list my files"),
            ("O.K., Zeno, check CPU", "O.K., Zeno", "check CPU"),
            ("High Zeno, describe what you see", "High Zeno", "describe what you see"),
            ("Listen Zeno, read the screen", "Listen Zeno", "read the screen"),
            ("Wake up, Zeno! Tell me a joke.", "Wake up, Zeno", "Tell me a joke."),
            ("Oye Zeno, open browser", "Oye Zeno", "open browser"),
            ("Oi Zeno check time", "Oi Zeno", "check time"),
            ("Are you there, Zeno? What is in front of me?", "Are you there, Zeno", "What is in front of me?"),
            ("R U there Zeno open notepad", "R U there Zeno", "open notepad"),
            # Longest-first overlap: "Zeno, listen" must beat shorter "Zeno"
            ("Zeno, listen, tell me a joke", "Zeno, listen", "tell me a joke"),
            ("Zeno ji, check system status", "Zeno ji", "check system status"),
            ("Zeno jee open notepad", "Zeno jee", "open notepad"),
            ("Zeno g, what time is it?", "Zeno g", "what time is it?"),
            # #15 clearly addressing the assistant
            ("Is that all, Zeno? Open notepad.", "Is that all, Zeno", "Open notepad."),
            ("Is that all? Open notepad.", "Is that all", "Open notepad."),
            ("Is that all, please check my battery", "Is that all", "please check my battery"),
            # Observed physical microphone Whisper misrecognitions + commands
            ("Oh, hey, Xenon, tell me a joke.", "Oh, hey, Xenon", "tell me a joke."),
            ("Hey, Zanon, what is in front of me?", "Hey, Zanon", "what is in front of me?"),
            ("Hello, Zanon, check my battery", "Hello, Zanon", "check my battery"),
            ("Does that know, open notepad", "Does that know", "open notepad"),
            ("Does that know? What is in front of me?", "Does that know", "What is in front of me?"),
            ("Xenon, explain binary search", "Xenon", "explain binary search"),
            ("Zanon, open chrome", "Zanon", "open chrome"),
        )
        for utterance, expected_phrase, expected_cmd in command_cases:
            res = voice.match_wake(utterance)
            self.assertTrue(res.matched, f"Expected match for {utterance!r}: {res}")
            self.assertEqual(res.matched_phrase, expected_phrase, utterance)
            self.assertEqual(res.stripped, expected_cmd, utterance)

    def test_bare_wake_phrases_reply_listening_and_wait_for_followup(self) -> None:
        fake_tts = _RecordingTTS()
        voice.set_tts_engine(fake_tts)
        mock_brain = MagicMock()
        mock_brain.model_name = "qwen3:4b"
        mock_brain.ask.return_value = "Here is a joke."

        utterances = [
            "Zeno",
            "Okay Zeno!",
            "Hi Zeno",
            "Oye Zeno?",
            "Are you there Zeno?",
            "Zeno ji",
            "Is that all?",
            "Tell me a joke.",
            "Oh, hey, Xenon.",
            "Does that know?",
            "Hey, Zanon.",
            "Hello, Zanon.",
            "Explain recursion.",
            "exit",
        ]
        fake_listener = MagicMock()
        fake_listener.listen.side_effect = utterances

        with patch("main.VoiceListener", return_value=fake_listener), contextlib.redirect_stdout(
            io.StringIO()
        ):
            rc = main.run_voice_mode(mock_brain)

        self.assertEqual(rc, 0)
        self.assertEqual(
            [c.args[0] for c in mock_brain.ask.call_args_list],
            ["Tell me a joke.", "Explain recursion."],
        )
        listening_count = sum(1 for s in fake_tts.spoken if s == "Yes, I'm listening.")
        self.assertEqual(listening_count, 11)
        self.assertEqual(fake_tts.spoken[-1], "Goodbye.")

    def test_false_positives_and_special_is_that_all_rejection(self) -> None:
        ordinary_is_that_all_utterances = (
            "Is that all right?",
            "Is that all right with you?",
            "Is that alright?",
            "Is that a no?",
            "Is that a no?'",
            "So is that all?",
            "Tell me, is that all?",
            "Wait, is that all?",
            "Is that all you got?",
            "Is that all you can do?",
            "Is that all you wanted?",
            "Is that all there is?",
            "Is that all for today?",
            "Is that all for now?",
            "Is that all of it?",
            "Is that all of them?",
            "Is that all it takes?",
            "Is that all it does?",
            "Is that all I need?",
            "Is that all open yet?",
            "Is that all? Really?",
            "Is that all? No thanks.",
            "Is that all, okay bye.",
        )
        for text in ordinary_is_that_all_utterances:
            res = voice.match_wake(text)
            self.assertFalse(res.matched, f"'Is that all?' false positive on {text!r}: {res}")

        ordinary_alias_sentences = (
            "Does that know anything?",
            "Does that know the answer?",
            "Does that know how to swim?",
            "Does that know where the keys are?",
            "I wonder does that know anything.",
            "Xenon is a noble gas.",
            "Xenon headlights are bright.",
            "Xenon bulbs cost too much.",
            "Tell me about Xenon.",
            "Zanon was an Italian sculptor.",
            "Zanon went to the market.",
            "I spoke with Zanon yesterday.",
            "Zanon's book is on the desk.",
            "Hey canon",
        )
        for text in ordinary_alias_sentences:
            res = voice.match_wake(text)
            self.assertFalse(res.matched, f"Alias false positive matched {text!r}: {res}")

        general_false_positives = (
            # Standalone Zeno mentions & near misses
            "Tell me about Zeno of Elea",
            "Who is Zeno?",
            "Zeno's paradox is famous in philosophy.",
            "Zeno’s architecture uses local Ollama.",
            "Zeno of Elea lived in ancient Greece.",
            "Zeno was a Greek philosopher.",
            "Zeno is a city in Georgia.",
            "Zeno is an AI assistant built locally.",
            "Zero",
            "Zero percent battery left",
            "Zen meditation helps focus",
            "Zenos",
            # Greetings without Zeno, or greeting + non-name words like sun/listen/g
            "Yo",
            "Yo guys",
            "What's up",
            "Hello there",
            "Okay",
            "Okay then",
            "Okay listen",
            "Hey sun",
            "Yo G",
            "Hi there",
            "High five",
            "Listen carefully",
            "Wake up early",
            "Oye yaar",
            "Are you there?",
            "Are you there yet?",
            "Ji",
        )
        for text in general_false_positives:
            res = voice.match_wake(text)
            self.assertFalse(res.matched, f"False positive matched {text!r}: {res}")

    def test_panic_commands_still_work_across_wake_phrases(self) -> None:
        self.assertTrue(main._is_panic("Hey Zeno stop"))
        self.assertTrue(main._is_panic("Zeno stop"))
        self.assertTrue(main._is_panic("Okay Zeno, stop!"))
        self.assertTrue(main._is_panic("Oye Zeno stop"))
        self.assertTrue(main._is_panic("Are you there Zeno? Stop!"))
        self.assertTrue(main._is_panic("Zeno ji, stop"))
        self.assertTrue(main._is_panic("Is that all, Zeno, stop"))
        self.assertTrue(main._is_panic("Oh, hey, Xenon, stop"))
        self.assertTrue(main._is_panic("Hey, Zanon, stop!"))
        self.assertTrue(main._is_panic("Does that know, stop"))
        self.assertFalse(main._is_panic("Okay Zeno open notepad"))


if __name__ == "__main__":
    unittest.main()
