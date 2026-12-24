"""Voice input/output, wake phrase matching, and non-blocking TTS for ZENO."""

from __future__ import annotations

import difflib
import queue
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

import config

try:
    import numpy as np
except ImportError:  # pragma: no cover - handled gracefully at runtime
    np = None  # type: ignore[assignment]

try:
    import speech_recognition as sr
except ImportError:  # pragma: no cover - handled gracefully at runtime
    sr = None  # type: ignore[assignment]

try:
    import pyttsx3
except ImportError:  # pragma: no cover - handled gracefully at runtime
    pyttsx3 = None  # type: ignore[assignment]

_PUNCT_STRIP = ".,!?;:'\"()-_"
_WHISPER_SAMPLE_RATE = 16000
_WHISPER_SAMPLE_WIDTH = 2
_MIN_AUDIO_SAMPLES = int(
    _WHISPER_SAMPLE_RATE * max(0.05, getattr(config, "MIN_SPEECH_DURATION_SECONDS", 0.15))
)
_SILENCE_PEAK_THRESHOLD = 1e-4


class MicrophoneUnavailableError(RuntimeError):
    """Raised when no usable microphone is found or microphone access is denied."""


class TranscriptionError(RuntimeError):
    """Raised when local faster-whisper initialization or transcription fails."""


# Backward-compatible alias for any callers catching the old error name
NetworkRecognitionError = TranscriptionError


@dataclass(frozen=True)
class WakeMatch:
    """Result of evaluating an utterance against the configured ZENO wake phrases."""

    matched: bool
    reason: str
    score: float
    stripped: str
    matched_phrase: str = ""


_GREETING_TOKENS: frozenset[str] = frozenset(
    {"hey", "hay", "yo", "hello", "hullo", "okay", "ok", "hi", "oye", "oi", "oy"}
)
_THIRD_PERSON_NEXT_TOKENS: frozenset[str] = frozenset(
    {
        "of",
        "was",
        "were",
        "had",
        "has",
        "became",
        "lived",
        "died",
        "invented",
        "proposed",
        "argued",
        "wrote",
        "said",
        "paradox",
        "paradoxes",
        "effect",
        "philosophy",
    }
)
_DECLARATIVE_ARTICLES: frozenset[str] = frozenset({"a", "an", "the"})
_APOSTROPHE_TRANS = str.maketrans({"’": "'", "‘": "'"})
_TOKEN_ALIASES: dict[str, str] = {"o.k": "ok", "okey": "okay", "okhay": "okay"}
_IS_THAT_ALL_COMMAND_STARTERS: frozenset[str] = frozenset(
    {
        "please",
        "open",
        "close",
        "launch",
        "start",
        "run",
        "check",
        "tell",
        "explain",
        "describe",
        "show",
        "read",
        "find",
        "search",
        "look",
        "what",
        "what's",
        "whats",
        "who",
        "where",
        "when",
        "why",
        "how",
        "stop",
        "exit",
        "quit",
        "goodbye",
        "list",
        "take",
        "set",
        "play",
        "pause",
        "turn",
        "mute",
        "unmute",
        "increase",
        "decrease",
        "lock",
        "restart",
        "shutdown",
        "sleep",
        "help",
    }
)
_IS_THAT_ALL_POLITE_MODAL_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {("can", "you"), ("could", "you"), ("would", "you"), ("will", "you")}
)
_QUESTION_STARTERS: frozenset[str] = frozenset(
    {"what", "what's", "whats", "who", "where", "when", "why", "how"}
)
_IMPERATIVE_COMMAND_STARTERS: frozenset[str] = (
    _IS_THAT_ALL_COMMAND_STARTERS - _QUESTION_STARTERS
)
_CONVERSATIONAL_GUARDED_SINGLE_ALIASES: frozenset[str] = frozenset({"xenon", "zanon"})
_CONVERSATIONAL_GUARDED_MULTI_PHRASES: frozenset[str] = frozenset(
    {"is that all", "does that know"}
)
_NON_FUZZY_ALIAS_TARGETS: frozenset[str] = frozenset({"xenon", "zanon"})


def _normalize_phrase_tokens(phrase: str) -> tuple[str, ...]:
    """Normalize a wake phrase into lowercase punctuation-stripped tokens."""
    normalized: list[str] = []
    for raw_tok in phrase.translate(_APOSTROPHE_TRANS).split():
        clean_tok = raw_tok.strip(_PUNCT_STRIP).lower()
        clean_tok = _TOKEN_ALIASES.get(clean_tok, clean_tok)
        if clean_tok:
            normalized.append(clean_tok)
    return tuple(normalized)


def _token_forms(tokens: tuple[str, ...]) -> tuple[str, ...]:
    """Return normalized token sequence variants handling apostrophe elisions."""
    exact = " ".join(tokens)
    no_apostrophe = " ".join(t.replace("'", "") for t in tokens)
    if no_apostrophe != exact:
        return (exact, no_apostrophe)
    return (exact,)


def _extract_leading_tokens(
    text: str,
    count: int = 6,
) -> tuple[list[tuple[str, str, int]], str]:
    """Extract leading `(raw, normalized, end_pos)` tokens up to `count`."""
    stripped = text.strip()
    if not stripped:
        return [], ""

    items: list[tuple[str, str, int]] = []
    pos = 0
    for _ in range(count):
        match = re.match(r"^\s*(\S+)", stripped[pos:])
        if not match:
            break
        raw_tok = match.group(1).translate(_APOSTROPHE_TRANS)
        clean_tok = raw_tok.strip(_PUNCT_STRIP).lower()
        clean_tok = _TOKEN_ALIASES.get(clean_tok, clean_tok)
        pos += match.end()
        if clean_tok:
            items.append((raw_tok, clean_tok, pos))

    return items, stripped


def _remainder_after(stripped_text: str, end_pos: int) -> str:
    """Return remaining command text after `end_pos` with boundary punctuation trimmed."""
    return stripped_text[end_pos:].lstrip(" ,:;-.!?")


def _matched_slice(stripped_text: str, end_pos: int) -> str:
    """Return the matched wake substring from `stripped_text` trimmed of outer punctuation."""
    return stripped_text[:end_pos].strip(" ,:;-.!?")


def _is_hey_variant(token: str) -> bool:
    """Return True if token is 'hey' or a close phonetic Whisper variant like 'hay'."""
    if token in {"hey", "hay"}:
        return True
    return difflib.SequenceMatcher(None, token, "hey").ratio() >= 0.75


def _is_greeting_token(token: str) -> bool:
    """Return True if token is a configured greeting or a very close STT variant of 'hey'."""
    return token in _GREETING_TOKENS or _is_hey_variant(token)


def _is_accidental_standalone_mention(
    items: list[tuple[str, str, int]],
    stripped_text: str,
) -> bool:
    """Reject obvious third-person or possessive mentions for standalone 'Zeno'."""
    if not items:
        return False

    raw_first = items[0][0].lower()
    if raw_first.endswith("'s"):
        return True

    if len(items) < 2:
        return False

    second = items[1][1]
    if second in _THIRD_PERSON_NEXT_TOKENS:
        return True

    if second == "is" and len(items) >= 3 and items[2][1] in _DECLARATIVE_ARTICLES:
        # Allow genuine questions like "Zeno is the door open?", reject statements like
        # "Zeno is an ancient philosopher".
        if "?" not in stripped_text:
            return True

    return False


def _is_isolated_or_assistant_command(
    items: list[tuple[str, str, int]],
    stripped_text: str,
    phrase_len: int,
    *,
    require_punct_for_command: bool,
) -> bool:
    """Allow guarded phrases ('is that all', 'does that know', 'xenon', 'zanon') only when
    used as a complete isolated wake phrase or clearly followed by an assistant command.
    """
    end_pos = items[phrase_len - 1][2]
    remainder_clean = stripped_text[end_pos:].strip(_PUNCT_STRIP + " ")
    if len(items) == phrase_len and not remainder_clean:
        return True

    if len(items) <= phrase_len:
        return False

    after_punct = stripped_text[end_pos:].lstrip(" ")
    has_punct_after = bool(after_punct and after_punct[0] in ",:;-.!?")
    raw_prev_tail = stripped_text[:end_pos].rstrip()
    ends_with_punct = bool(raw_prev_tail and raw_prev_tail[-1] in ",:;-.!?")
    has_punct_boundary = has_punct_after or ends_with_punct

    next_tok = items[phrase_len][1]
    if require_punct_for_command and not has_punct_boundary:
        return False

    if next_tok in _IMPERATIVE_COMMAND_STARTERS:
        return True
    if len(items) >= phrase_len + 3 and (
        next_tok,
        items[phrase_len + 1][1],
        items[phrase_len + 2][1],
    ) == ("go", "to", "sleep"):
        return True
    if has_punct_boundary and next_tok in _QUESTION_STARTERS:
        return True
    if (
        has_punct_boundary
        and len(items) >= phrase_len + 2
        and (next_tok, items[phrase_len + 1][1]) in _IS_THAT_ALL_POLITE_MODAL_PAIRS
    ):
        return True
    return False


def _build_wake_pool(
    phrases: tuple[str, ...] | None,
    variants: tuple[str, ...] | None,
) -> tuple[str, ...]:
    """Assemble deduplicated normalized wake phrases and variants."""
    if phrases is None and variants is None:
        default_phrases = getattr(config, "DEFAULT_WAKE_PHRASES", ())
        active_phrases = getattr(config, "WAKE_PHRASES", ())
        variant_groups = getattr(config, "WAKE_PHRASE_VARIANTS", {})

        if active_phrases == default_phrases:
            raw_pool: tuple[str, ...] = (
                config.WAKE_PHRASE,
                *active_phrases,
                *getattr(config, "WAKE_VARIANTS", ()),
            )
        else:
            scoped_variants: list[str] = []
            for entry in active_phrases:
                scoped_variants.append(entry)
                canonical = " ".join(_normalize_phrase_tokens(entry))
                scoped_variants.extend(variant_groups.get(canonical, ()))
            raw_pool = tuple(scoped_variants)
    else:
        raw_pool = (
            *(phrases or ()),
            *(variants or ()),
        )

    expanded: list[str] = []
    for entry in raw_pool:
        tokens = _normalize_phrase_tokens(entry)
        if not tokens:
            continue
        for form in _token_forms(tokens):
            expanded.append(form)
    return tuple(dict.fromkeys(expanded))


def match_wake(
    text: str,
    variants: tuple[str, ...] | None = None,
    cutoff: float = config.WAKE_FUZZY_CUTOFF,
    phrases: tuple[str, ...] | None = None,
) -> WakeMatch:
    """Check whether text starts with a configured wake phrase or close STT variant."""
    items, stripped_text = _extract_leading_tokens(text, count=6)
    if not items:
        return WakeMatch(matched=False, reason="empty", score=0.0, stripped="", matched_phrase="")

    normalized_pool = _build_wake_pool(phrases=phrases, variants=variants)
    multi_word_phrases = sorted(
        (p for p in normalized_pool if " " in p),
        key=lambda p: len(p.split()),
        reverse=True,
    )
    single_word_phrases = tuple(p for p in normalized_pool if " " not in p)
    two_word_phrases = tuple(p for p in multi_word_phrases if len(p.split()) == 2)
    merged_two_word = {p.replace(" ", "") for p in two_word_phrases}

    first_raw_clean = items[0][1]
    first_no_apos = first_raw_clean.replace("'", "")

    # 1. Exact multi-word phrase match (longest first so longer overlapping phrases win).
    for phrase in multi_word_phrases:
        phrase_tokens = phrase.split()
        n = len(phrase_tokens)
        if len(items) < n:
            continue
        candidate_exact = " ".join(tok[1] for tok in items[:n])
        candidate_no_apos = " ".join(tok[1].replace("'", "") for tok in items[:n])
        if candidate_exact == phrase or candidate_no_apos == phrase:
            end_pos = items[n - 1][2]
            if phrase in _CONVERSATIONAL_GUARDED_MULTI_PHRASES:
                if not _is_isolated_or_assistant_command(
                    items,
                    stripped_text,
                    phrase_len=n,
                    require_punct_for_command=(phrase == "is that all"),
                ):
                    return WakeMatch(
                        matched=False,
                        reason=f"rejected_ordinary_phrase:{phrase}",
                        score=0.0,
                        stripped=stripped_text,
                        matched_phrase="",
                    )
            return WakeMatch(
                matched=True,
                reason=f"phrase:{phrase}",
                score=1.0,
                stripped=_remainder_after(stripped_text, end_pos),
                matched_phrase=_matched_slice(stripped_text, end_pos),
            )

    # 2. Merged two-word STT output like "heyzeno" or "yozeno".
    if first_raw_clean in merged_two_word or first_no_apos in merged_two_word:
        end_pos = items[0][2]
        return WakeMatch(
            matched=True,
            reason=f"merged:{first_no_apos}",
            score=1.0,
            stripped=_remainder_after(stripped_text, end_pos),
            matched_phrase=_matched_slice(stripped_text, end_pos),
        )

    # 3. Conservative greeting + fuzzy name match (e.g. "Hay Zeno", "Hey xeno", "Hey zero").
    # Only extract second tokens from greeting-prefixed two-word phrases so "zeno sunn",
    # "zeno listen", and "zeno ji" never inject non-name words like "sun" or "ji" as targets,
    # and skip exact alias tokens like "xenon"/"zanon" from broadening fuzzy matching.
    best_score = 0.0
    greeting_phrases = tuple(
        p for p in two_word_phrases if _is_greeting_token(p.split(maxsplit=1)[0])
    )
    active_greetings = {p.split(maxsplit=1)[0] for p in greeting_phrases}
    first_tok = items[0][1]
    first_matches_greeting = first_tok in active_greetings or (
        "hey" in active_greetings and _is_hey_variant(first_tok)
    )
    if len(items) >= 2 and greeting_phrases and first_matches_greeting:
        name_targets = tuple(
            dict.fromkeys(
                t
                for p in greeting_phrases
                for t in (p.split(maxsplit=1)[1],)
                if t not in _NON_FUZZY_ALIAS_TARGETS
            )
        )
        best_target = ""
        for target in name_targets:
            score = difflib.SequenceMatcher(None, items[1][1], target).ratio()
            if score > best_score:
                best_score = score
                best_target = target

        if best_score >= cutoff:
            end_pos = items[1][2]
            return WakeMatch(
                matched=True,
                reason=f"fuzzy:{best_score:.2f}({items[0][1]} {best_target})",
                score=best_score,
                stripped=_remainder_after(stripped_text, end_pos),
                matched_phrase=_matched_slice(stripped_text, end_pos),
            )

    # 4. Exact single-word wake phrase (e.g. standalone "Zeno" or guarded alias "Xenon"/"Zanon").
    if first_raw_clean in single_word_phrases or first_no_apos in single_word_phrases:
        if first_raw_clean in _CONVERSATIONAL_GUARDED_SINGLE_ALIASES:
            if not _is_isolated_or_assistant_command(
                items,
                stripped_text,
                phrase_len=1,
                require_punct_for_command=True,
            ):
                return WakeMatch(
                    matched=False,
                    reason=f"rejected_ordinary_alias:{first_raw_clean}",
                    score=0.0,
                    stripped=stripped_text,
                    matched_phrase="",
                )
        elif _is_accidental_standalone_mention(items, stripped_text):
            return WakeMatch(
                matched=False,
                reason="rejected_standalone_mention",
                score=0.0,
                stripped=stripped_text,
                matched_phrase="",
            )
        end_pos = items[0][2]
        return WakeMatch(
            matched=True,
            reason=f"phrase:{first_raw_clean}",
            score=1.0,
            stripped=_remainder_after(stripped_text, end_pos),
            matched_phrase=_matched_slice(stripped_text, end_pos),
        )

    return WakeMatch(
        matched=False,
        reason=f"no_match(best={best_score:.2f})",
        score=best_score,
        stripped=stripped_text,
        matched_phrase="",
    )


def is_wake(
    text: str,
    variants: tuple[str, ...] | None = None,
    cutoff: float = config.WAKE_FUZZY_CUTOFF,
    phrases: tuple[str, ...] | None = None,
) -> bool:
    """Return True if the utterance begins with a configured wake phrase or close match."""
    return match_wake(text, variants=variants, cutoff=cutoff, phrases=phrases).matched


def strip_wake(
    text: str,
    variants: tuple[str, ...] | None = None,
    cutoff: float = config.WAKE_FUZZY_CUTOFF,
    phrases: tuple[str, ...] | None = None,
) -> str:
    """Strip the leading wake phrase and punctuation, returning the remaining command."""
    result = match_wake(text, variants=variants, cutoff=cutoff, phrases=phrases)
    return result.stripped if result.matched else text.strip()


class TTSEngine(Protocol):
    """Protocol for swappable text-to-speech backends."""

    def speak(self, text: str) -> None:
        """Start speaking text without blocking the caller."""

    def stop(self) -> None:
        """Immediately interrupt any ongoing speech."""

    def is_speaking(self) -> bool:
        """Return True while speech output is active."""


class Pyttsx3TTSEngine:
    """Non-blocking, interruptible TTS engine backed by a persistent pyttsx3 worker."""

    def __init__(self, rate: int | None = None) -> None:
        self.rate = config.TTS_RATE if rate is None else int(rate)
        self._lock = threading.Lock()
        self._generation = 0
        self._speaking = False
        self._queue: queue.Queue[tuple[int, str]] = queue.Queue()
        self._done_event = threading.Event()
        self._done_event.set()
        self._worker: threading.Thread | None = None
        self._subtitle_callback: Any | None = None
        self.last_timings: dict[str, float | None] = {
            "dispatch_ms": None,
            "playback_ms": None,
        }

    def set_subtitle_callback(self, callback: Any | None) -> None:
        """Register an optional callback(event, full_text, spoken_prefix) for subtitle sync."""
        with self._lock:
            self._subtitle_callback = callback

    def _emit_subtitle(self, event: str, full_text: str, spoken_prefix: str) -> None:
        """Invoke subtitle sync callback safely without impacting audio playback."""
        with self._lock:
            callback = self._subtitle_callback
        if callback is None:
            return
        try:
            callback(event, full_text, spoken_prefix)
        except Exception:
            pass

    def prewarm(self) -> None:
        """Start the persistent SAPI5 worker thread early to eliminate first-speech COM delay."""
        if pyttsx3 is not None:
            self._ensure_worker()

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._worker_loop, daemon=True)
                self._worker.start()

    def is_speaking(self) -> bool:
        """Return True if speech playback is currently active."""
        with self._lock:
            return self._speaking

    def stop(self) -> None:
        """Interrupt active or queued speech immediately without blocking."""
        with self._lock:
            self._generation += 1
            self._speaking = False
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def wait_until_done(self, timeout: float | None = None) -> None:
        """Wait for current speech to finish (useful in blocking contexts or tests)."""
        self._done_event.wait(timeout=timeout)

    def speak(self, text: str) -> None:
        """Speak text asynchronously so callers can interrupt via stop()."""
        cleaned = text.strip()
        if not cleaned or pyttsx3 is None:
            return

        t0 = time.perf_counter()
        self.stop()
        self._ensure_worker()
        with self._lock:
            gen_id = self._generation
            self._speaking = True
        self._done_event.clear()
        self._queue.put((gen_id, cleaned))
        self.last_timings = {
            "dispatch_ms": (time.perf_counter() - t0) * 1000.0,
            "playback_ms": None,
        }

    def _worker_loop(self) -> None:
        """Own one pyttsx3 engine instance and run non-blocking event loops per utterance."""
        com_initialized = False
        engine = None
        if config.OS_NAME == "windows":
            try:
                import pythoncom

                pythoncom.CoInitialize()
                com_initialized = True
            except Exception:
                pass

        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
        except Exception:
            with self._lock:
                self._speaking = False
            self._done_event.set()
            if com_initialized:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass
            return

        try:
            while True:
                gen_id, text = self._queue.get()
                with self._lock:
                    current_gen = self._generation
                if gen_id != current_gen:
                    self._done_event.set()
                    continue

                loop_started = False
                play_t0 = time.perf_counter()
                last_prefix = ""
                word_token = None
                try:
                    if hasattr(engine, "connect"):
                        def _on_word(_name=None, location=0, length=0, **_kw):
                            nonlocal last_prefix
                            with self._lock:
                                if gen_id != self._generation:
                                    return
                            try:
                                end_idx = max(0, int(location) + max(0, int(length)))
                            except (TypeError, ValueError):
                                return
                            if end_idx > 0:
                                last_prefix = text[: min(len(text), end_idx)]
                                self._emit_subtitle("word", text, last_prefix)

                        try:
                            word_token = engine.connect("started-word", _on_word)
                        except Exception:
                            word_token = None

                    self._emit_subtitle("start", text, "")
                    engine.say(text)
                    engine.startLoop(False)
                    loop_started = True

                    while engine.isBusy():
                        with self._lock:
                            if gen_id != self._generation:
                                break
                        engine.iterate()
                        time.sleep(0.015)

                    with self._lock:
                        interrupted = gen_id != self._generation
                    if interrupted:
                        engine.stop()
                        self._emit_subtitle("stop", text, last_prefix)
                    else:
                        self._emit_subtitle("end", text, text)
                except Exception:
                    self._emit_subtitle("stop", text, last_prefix)
                finally:
                    if word_token is not None and hasattr(engine, "disconnect"):
                        try:
                            engine.disconnect(word_token)
                        except Exception:
                            pass
                    if loop_started:
                        try:
                            engine.endLoop()
                        except Exception:
                            pass
                    play_ms = (time.perf_counter() - play_t0) * 1000.0
                    with self._lock:
                        if gen_id == self._generation:
                            self._speaking = False
                            self.last_timings["playback_ms"] = play_ms
                    self._done_event.set()
        finally:
            if com_initialized:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass


class PrintTTSEngine:
    """Silent fallback TTS engine used when pyttsx3 is unavailable or in tests."""

    def __init__(self) -> None:
        self._speaking = False

    def speak(self, text: str) -> None:
        self._speaking = False

    def stop(self) -> None:
        self._speaking = False

    def is_speaking(self) -> bool:
        return self._speaking


_default_tts_lock = threading.Lock()
_default_tts: TTSEngine | None = None


def set_tts_engine(engine: TTSEngine) -> None:
    """Swap the active global TTS engine."""
    global _default_tts
    with _default_tts_lock:
        if _default_tts is not None:
            _default_tts.stop()
        _default_tts = engine


def get_tts_engine() -> TTSEngine:
    """Return the active TTS engine, lazily creating Pyttsx3TTSEngine."""
    global _default_tts
    with _default_tts_lock:
        if _default_tts is None:
            _default_tts = Pyttsx3TTSEngine() if pyttsx3 is not None else PrintTTSEngine()
        return _default_tts


def speak(text: str, blocking: bool = False) -> None:
    """Speak text using the active TTS engine (non-blocking by default)."""
    engine = get_tts_engine()
    engine.speak(text)
    if blocking and hasattr(engine, "wait_until_done"):
        engine.wait_until_done()


def stop_speaking() -> None:
    """Stop any currently playing TTS output immediately."""
    get_tts_engine().stop()


def list_microphones() -> list[str]:
    """Return the names of available audio devices detected by SpeechRecognition."""
    if sr is None:
        return []
    try:
        return list(sr.Microphone.list_microphone_names())
    except Exception:
        return []


def list_input_microphones() -> list[tuple[int, str]]:
    """Return (device_index, name) pairs for audio devices with input channels."""
    try:
        import pyaudio

        pa = pyaudio.PyAudio()
        try:
            devices: list[tuple[int, str]] = []
            for idx in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(idx)
                if int(info.get("maxInputChannels", 0)) > 0:
                    devices.append((idx, str(info.get("name", f"Device {idx}"))))
            return devices
        finally:
            pa.terminate()
    except Exception:
        return list(enumerate(list_microphones()))


if sr is not None:

    class _SafeMicrophone(sr.Microphone):
        """sr.Microphone subclass that surfaces stream-open errors, guards cleanup,
        and publishes real incoming PCM amplitude to audio_level.GLOBAL_AUDIO_LEVEL.
        """

        class _MeteredStream:
            """Thin wrapper around MicrophoneStream that taps real PCM chunks."""

            def __init__(self, inner) -> None:
                self._inner = inner

            def read(self, size):
                data = self._inner.read(size)
                try:
                    import audio_level

                    audio_level.GLOBAL_AUDIO_LEVEL.push_mic_pcm(data)
                except Exception:
                    pass
                return data

            def close(self) -> None:
                self._inner.close()

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

        def __enter__(self):
            assert self.stream is None, "This audio source is already inside a context manager"
            self.audio = self.pyaudio_module.PyAudio()
            try:
                raw_stream = self.audio.open(
                    input_device_index=self.device_index,
                    channels=1,
                    format=self.format,
                    rate=self.SAMPLE_RATE,
                    frames_per_buffer=self.CHUNK,
                    input=True,
                )
                self.stream = self._MeteredStream(self.MicrophoneStream(raw_stream))
            except Exception:
                self.stream = None
                try:
                    self.audio.terminate()
                finally:
                    self.audio = None
                raise
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            try:
                if self.stream is not None:
                    self.stream.close()
            finally:
                self.stream = None
                if self.audio is not None:
                    try:
                        self.audio.terminate()
                    finally:
                        self.audio = None

else:
    _SafeMicrophone = None  # type: ignore[assignment,misc]


def _validate_input_device(device_index: int | None) -> None:
    """Verify the target PyAudio device exists and supports audio input."""
    try:
        import pyaudio
    except ImportError as exc:
        raise MicrophoneUnavailableError(
            "PyAudio is unavailable or not installed."
        ) from exc

    pa = pyaudio.PyAudio()
    try:
        count = pa.get_device_count()
        if device_index is None:
            info = pa.get_default_input_device_info()
            if int(info.get("maxInputChannels", 0)) <= 0:
                raise MicrophoneUnavailableError(
                    "Default audio input device has no input channels."
                )
            return

        if device_index < 0 or device_index >= count:
            raise MicrophoneUnavailableError(
                f"Microphone index {device_index} is out of range (0..{count - 1}). "
                "Run '--list-mics' to inspect available input devices."
            )

        info = pa.get_device_info_by_index(device_index)
        channels = int(info.get("maxInputChannels", 0))
        if channels <= 0:
            name = info.get("name", f"Device {device_index}")
            raise MicrophoneUnavailableError(
                f"Audio device [{device_index}] ({name!r}) has 0 input channels and cannot record audio. "
                "Device indices can shift when audio devices connect or disconnect. "
                "Run '--list-mics' to check current indices or omit --mic-index to use the default mic."
            )
    except MicrophoneUnavailableError:
        raise
    except (OSError, ValueError) as exc:
        raise MicrophoneUnavailableError(f"No usable microphone found ({exc}).") from exc
    finally:
        pa.terminate()


def _create_microphone(device_index: int | None):
    """Create a microphone source, using _SafeMicrophone when sr.Microphone is unmocked."""
    mic_cls = getattr(sr, "Microphone", None)
    if (
        _SafeMicrophone is not None
        and isinstance(mic_cls, type)
        and issubclass(_SafeMicrophone, mic_cls)
    ):
        _validate_input_device(device_index)
        return _SafeMicrophone(device_index=device_index)
    return sr.Microphone(device_index=device_index)


def audio_data_to_float32(audio: "sr.AudioData") -> "np.ndarray | None":
    """Convert SpeechRecognition AudioData to normalized 16 kHz mono float32 audio.

    Returns None when the audio is empty, too short, non-finite, or pure silence.
    """
    if np is None:
        raise TranscriptionError(
            "numpy is not installed. Run: pip install faster-whisper numpy"
        )
    if audio is None:
        return None

    try:
        raw_bytes = audio.get_raw_data(
            convert_rate=_WHISPER_SAMPLE_RATE,
            convert_width=_WHISPER_SAMPLE_WIDTH,
        )
    except Exception as exc:
        raise TranscriptionError(f"Invalid microphone audio data: {exc}") from exc

    if not raw_bytes or len(raw_bytes) < _WHISPER_SAMPLE_WIDTH or len(raw_bytes) % 2 != 0:
        return None

    pcm = np.frombuffer(raw_bytes, dtype=np.int16)
    min_samples = int(
        _WHISPER_SAMPLE_RATE
        * max(0.05, float(getattr(config, "MIN_SPEECH_DURATION_SECONDS", 0.15)))
    )
    if pcm.size < min_samples:
        return None

    audio_f32 = pcm.astype(np.float32) / 32768.0
    if not np.isfinite(audio_f32).all():
        return None

    peak = float(np.max(np.abs(audio_f32)))
    if peak < _SILENCE_PEAK_THRESHOLD:
        return None

    return np.clip(audio_f32, -1.0, 1.0)


class LocalWhisperTranscriber:
    """Lazily loads and reuses a local faster-whisper model for speech-to-text."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        language: str | None = None,
        beam_size: int | None = None,
        cpu_threads: int | None = None,
    ) -> None:
        self.model_name = config.STT_MODEL if model_name is None else model_name
        self.device = config.STT_DEVICE if device is None else device
        self.compute_type = config.STT_COMPUTE_TYPE if compute_type is None else compute_type
        self.language = config.STT_LANGUAGE if language is None else language
        resolved_beam = getattr(config, "STT_BEAM_SIZE", 1) if beam_size is None else int(beam_size)
        self.beam_size = max(1, resolved_beam)
        resolved_threads = getattr(config, "STT_CPU_THREADS", 0) if cpu_threads is None else int(cpu_threads)
        self.cpu_threads = max(0, resolved_threads)
        self._lock = threading.Lock()
        self._model = None
        self.last_timings: dict[str, float | None] = {
            "model_load_ms": None,
            "transcribe_ms": None,
        }

    def get_model(self):
        """Load the WhisperModel on first use and reuse it for subsequent calls."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise TranscriptionError(
                    "faster-whisper is not installed. Run: pip install faster-whisper numpy"
                ) from exc

            t0 = time.perf_counter()
            try:
                kwargs: dict[str, object] = {
                    "device": self.device,
                    "compute_type": self.compute_type,
                }
                if self.cpu_threads > 0:
                    kwargs["cpu_threads"] = self.cpu_threads
                self._model = WhisperModel(self.model_name, **kwargs)
            except Exception as exc:
                raise TranscriptionError(
                    f"Failed to load faster-whisper model '{self.model_name}' "
                    f"(device={self.device}, compute_type={self.compute_type}): {exc}. "
                    "If this is the first run, ensure internet access is available to download the model."
                ) from exc
            self.last_timings["model_load_ms"] = (time.perf_counter() - t0) * 1000.0

            return self._model

    def transcribe_audio_data(self, audio: "sr.AudioData") -> str | None:
        """Transcribe SpeechRecognition AudioData locally; returns None on silence/empty audio."""
        audio_array = audio_data_to_float32(audio)
        if audio_array is None:
            self.last_timings["transcribe_ms"] = 0.0
            return None

        model = self.get_model()
        t0 = time.perf_counter()
        try:
            segments, _info = model.transcribe(
                audio_array,
                language=self.language or None,
                beam_size=self.beam_size,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            parts = [seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()]
        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(f"Local speech transcription failed: {exc}") from exc
        self.last_timings["transcribe_ms"] = (time.perf_counter() - t0) * 1000.0

        text = " ".join(parts).strip()
        return text or None


_transcriber_lock = threading.Lock()
_transcribers: dict[tuple[str, str, str, str, int, int], LocalWhisperTranscriber] = {}


def get_whisper_transcriber(
    model_name: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
    language: str | None = None,
    beam_size: int | None = None,
    cpu_threads: int | None = None,
) -> LocalWhisperTranscriber:
    """Return a cached LocalWhisperTranscriber so the Whisper model loads only once."""
    resolved_model = config.STT_MODEL if model_name is None else model_name
    resolved_device = config.STT_DEVICE if device is None else device
    resolved_compute = config.STT_COMPUTE_TYPE if compute_type is None else compute_type
    resolved_lang = config.STT_LANGUAGE if language is None else language
    resolved_beam = max(
        1,
        getattr(config, "STT_BEAM_SIZE", 1) if beam_size is None else int(beam_size),
    )
    resolved_threads = max(
        0,
        getattr(config, "STT_CPU_THREADS", 0) if cpu_threads is None else int(cpu_threads),
    )
    key = (
        resolved_model,
        resolved_device,
        resolved_compute,
        resolved_lang,
        resolved_beam,
        resolved_threads,
    )
    with _transcriber_lock:
        transcriber = _transcribers.get(key)
        if transcriber is None:
            transcriber = LocalWhisperTranscriber(
                model_name=resolved_model,
                device=resolved_device,
                compute_type=resolved_compute,
                language=resolved_lang,
                beam_size=resolved_beam,
                cpu_threads=resolved_threads,
            )
            _transcribers[key] = transcriber
        return transcriber


_UNSET: object = object()


def _safe_audio_duration_ms(audio: Any) -> float | None:
    """Return recorded audio duration in ms when real AudioData byte metadata is present."""
    raw = getattr(audio, "frame_data", None)
    rate = getattr(audio, "sample_rate", None)
    width = getattr(audio, "sample_width", None)
    if (
        isinstance(raw, (bytes, bytearray))
        and isinstance(rate, int)
        and isinstance(width, int)
        and rate > 0
        and width > 0
    ):
        return (len(raw) / float(rate * width)) * 1000.0
    return None


class VoiceListener:
    """Microphone listener that calibrates ambient noise once and transcribes via faster-whisper."""

    def __init__(
        self,
        device_index: int | None = config.MIC_DEVICE_INDEX,
        timeout: Any = _UNSET,
        phrase_time_limit: Any = _UNSET,
        calibration_seconds: float | None = None,
        transcriber: LocalWhisperTranscriber | None = None,
        pause_threshold: float | None = None,
        non_speaking_duration: float | None = None,
        phrase_threshold: float | None = None,
    ) -> None:
        if sr is None:
            raise MicrophoneUnavailableError(
                "SpeechRecognition is not installed. Run pip install SpeechRecognition PyAudio."
            )

        self.device_index = device_index
        # Preserve explicit None when caller disables timeout / phrase_time_limit.
        self.timeout: float | None = (
            config.LISTEN_TIMEOUT_SECONDS if timeout is _UNSET else timeout
        )
        self.phrase_time_limit: float | None = (
            config.PHRASE_TIME_LIMIT_SECONDS
            if phrase_time_limit is _UNSET
            else phrase_time_limit
        )
        self.calibration_seconds: float = (
            config.AMBIENT_CALIBRATION_SECONDS
            if calibration_seconds is None
            else float(calibration_seconds)
        )
        self.transcriber = transcriber or get_whisper_transcriber()
        self.recognizer = sr.Recognizer()
        resolved_pause = (
            getattr(config, "PAUSE_THRESHOLD_SECONDS", 0.6)
            if pause_threshold is None
            else float(pause_threshold)
        )
        resolved_non_speaking = min(
            resolved_pause,
            getattr(config, "NON_SPEAKING_DURATION_SECONDS", 0.35)
            if non_speaking_duration is None
            else float(non_speaking_duration),
        )
        resolved_phrase = (
            getattr(config, "PHRASE_THRESHOLD_SECONDS", 0.25)
            if phrase_threshold is None
            else float(phrase_threshold)
        )
        self.recognizer.pause_threshold = resolved_pause
        self.recognizer.non_speaking_duration = resolved_non_speaking
        self.recognizer.phrase_threshold = resolved_phrase
        self.last_timings: dict[str, float | None] = {}
        self._calibrated = False
        self._mic: sr.Microphone | None = None
        self._ensure_mic_calibrated()

    def _ensure_mic_calibrated(self) -> None:
        """Verify microphone access and calibrate ambient noise once."""
        if self._calibrated:
            return
        try:
            t0 = time.perf_counter()
            self._mic = _create_microphone(self.device_index)
            with self._mic as source:
                if getattr(source, "stream", None) is None:
                    raise MicrophoneUnavailableError(
                        f"Microphone stream failed to open for device_index={self.device_index}."
                    )
                self.recognizer.adjust_for_ambient_noise(
                    source, duration=self.calibration_seconds
                )
                try:
                    import audio_level

                    audio_level.GLOBAL_AUDIO_LEVEL.set_mic_threshold(
                        float(self.recognizer.energy_threshold)
                    )
                except Exception:
                    pass
            self._calibrated = True
            self.last_timings = {"calibration_ms": (time.perf_counter() - t0) * 1000.0}
        except MicrophoneUnavailableError:
            raise
        except PermissionError as exc:
            raise MicrophoneUnavailableError(
                "Microphone permission denied. Check your OS privacy settings."
            ) from exc
        except (OSError, AttributeError, AssertionError, ValueError) as exc:
            msg = str(exc).lower()
            if "permission" in msg or "denied" in msg:
                raise MicrophoneUnavailableError(
                    f"Microphone permission denied: {exc}"
                ) from exc
            if "pyaudio" in msg:
                raise MicrophoneUnavailableError(
                    "PyAudio is unavailable or could not initialize audio input."
                ) from exc
            raise MicrophoneUnavailableError(
                f"No usable microphone found ({exc})."
            ) from exc

    def listen(self) -> str | None:
        """Listen for one spoken phrase and transcribe it locally with faster-whisper."""
        assert self._mic is not None
        t_start = time.perf_counter()
        mic_open_ms = 0.0
        capture_ms = 0.0
        audio_duration_ms: float | None = None
        speech_detected_ms: float | None = None
        speech_end_ms: float | None = None
        whisper_ms: float | None = None
        whisper_load_ms: float | None = None

        try:
            with self._mic as source:
                t_mic_open = time.perf_counter()
                mic_open_ms = (t_mic_open - t_start) * 1000.0
                if getattr(source, "stream", None) is None:
                    raise MicrophoneUnavailableError(
                        f"Microphone stream failed to open for device_index={self.device_index}."
                    )
                t_cap0 = time.perf_counter()
                audio = self.recognizer.listen(
                    source,
                    timeout=self.timeout,
                    phrase_time_limit=self.phrase_time_limit,
                )
                capture_ms = (time.perf_counter() - t_cap0) * 1000.0
        except MicrophoneUnavailableError:
            raise
        except sr.WaitTimeoutError:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            self.last_timings = {
                "listen_wait_ms": total_ms,
                "mic_open_ms": mic_open_ms,
                "speech_detected_ms": None,
                "speech_end_ms": None,
                "audio_duration_ms": None,
                "whisper_ms": None,
                "whisper_load_ms": None,
                "total_listen_ms": total_ms,
            }
            return None
        except PermissionError as exc:
            raise MicrophoneUnavailableError(
                "Microphone permission denied while listening."
            ) from exc
        except OSError as exc:
            raise MicrophoneUnavailableError(
                f"Microphone disconnected or unavailable: {exc}"
            ) from exc

        audio_duration_ms = _safe_audio_duration_ms(audio)
        speech_end_ms = mic_open_ms + capture_ms
        if audio_duration_ms is not None:
            non_speak_val = getattr(self.recognizer, "non_speaking_duration", 0.35)
            non_speak_ms = (
                float(non_speak_val) * 1000.0
                if isinstance(non_speak_val, (int, float))
                else 350.0
            )
            speech_detected_ms = max(
                mic_open_ms,
                speech_end_ms - max(0.0, audio_duration_ms - non_speak_ms),
            )

        t_w0 = time.perf_counter()
        try:
            text = self.transcriber.transcribe_audio_data(audio)
        finally:
            whisper_ms = (time.perf_counter() - t_w0) * 1000.0
            t_stats = getattr(self.transcriber, "last_timings", None)
            if isinstance(t_stats, dict):
                raw_load = t_stats.get("model_load_ms")
                if isinstance(raw_load, (int, float)):
                    whisper_load_ms = float(raw_load)

            total_ms = (time.perf_counter() - t_start) * 1000.0
            self.last_timings = {
                "listen_wait_ms": speech_detected_ms if speech_detected_ms is not None else mic_open_ms,
                "mic_open_ms": mic_open_ms,
                "speech_detected_ms": speech_detected_ms,
                "speech_end_ms": speech_end_ms,
                "audio_duration_ms": audio_duration_ms,
                "whisper_ms": whisper_ms,
                "whisper_load_ms": whisper_load_ms,
                "total_listen_ms": total_ms,
            }
        return text


_default_listener: VoiceListener | None = None


def listen(
    timeout: float | None = config.LISTEN_TIMEOUT_SECONDS,
    phrase_time_limit: float | None = config.PHRASE_TIME_LIMIT_SECONDS,
) -> str | None:
    """Listen for a single phrase using a lazily calibrated default VoiceListener."""
    global _default_listener
    if _default_listener is None:
        _default_listener = VoiceListener(timeout=timeout, phrase_time_limit=phrase_time_limit)
    return _default_listener.listen()
