"""Entry point for ZENO voice-first assistant (voice, text, and wake-test modes)."""

from __future__ import annotations

import argparse
import difflib
import re
import sys
import threading
import time
from collections import Counter
from enum import Enum
from pathlib import Path

import requests

# Ensure package directory is importable regardless of current working directory
_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

import config
from brain import OllamaUnavailableError, ZenoBrain
from subtitle_ui import NullSubtitleUI, SubtitleController, UIStatus, run_with_subtitle_ui
from voice import (
    MicrophoneUnavailableError,
    TranscriptionError,
    VoiceListener,
    get_tts_engine,
    list_input_microphones,
    match_wake,
    speak,
    stop_speaking,
)


class ConversationState(str, Enum):
    """Explicit lifecycle states for the MANGS continuous conversation voice loop."""

    STANDBY = "STANDBY"
    ACTIVE = "ACTIVE"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    RETURN_TO_STANDBY = "RETURN_TO_STANDBY"


_SLEEP_COMMANDS: frozenset[str] = frozenset(
    {
        "go to sleep",
        "sleep now",
        "standby",
        "return to standby",
        "go back to standby",
        "end conversation",
        "stop listening",
    }
)
_EXIT_COMMANDS: frozenset[str] = frozenset({"exit", "quit", "goodbye"})


def _strip_wake_prefix(text: str) -> str:
    """Remove an optional leading 'Hey Zeno' or 'Zeno' prefix from typed input."""
    wake = match_wake(text)
    if wake.matched:
        return wake.stripped or text.strip()

    stripped = text.strip()
    lowered = stripped.lower()
    for prefix in (config.WAKE_PHRASE.lower(), config.NAME.lower()):
        if lowered.startswith(prefix):
            after = stripped[len(prefix):]
            if not after or after[0] in " ,:;-.!?":
                remainder = after.lstrip(" ,:;-")
                return remainder or stripped
    return stripped


def _is_panic(text: str) -> bool:
    """Return True if the input is a panic stop command ('Hey Zeno stop' / 'Zeno stop')."""
    normalized = " ".join(text.lower().strip().rstrip(".!?").split())
    if normalized in config.PANIC_PHRASES:
        return True
    wake = match_wake(text)
    if wake.matched:
        cmd = " ".join(wake.stripped.lower().rstrip(".!?").split())
        if cmd == "stop":
            return True
    return False


def print_input_mics() -> int:
    """Print available input microphones with their device indices."""
    devices = list_input_microphones()
    if not devices:
        print("No input microphone devices were found.")
        return 1

    print("Available input microphones:")
    for idx, name in devices:
        marker = " (configured)" if config.MIC_DEVICE_INDEX == idx else ""
        print(f"  [{idx}] {name}{marker}")
    print(
        "\nUse --mic-index N or set ZENO_MIC_INDEX=N "
        "(or MANGS_MIC_INDEX=N) in .env to select one."
    )
    return 0


def run_wake_test(mic_index: int | None = config.MIC_DEVICE_INDEX, attempts: int = 10) -> int:
    """Prompt the user to say 'Hey Zeno' N times and summarize wake recognition results."""
    try:
        listener = VoiceListener(device_index=mic_index)
    except MicrophoneUnavailableError as exc:
        print(f"Microphone error: {exc}", file=sys.stderr)
        return 1

    print(
        f"{config.NAME} wake-phrase calibration test ({attempts} attempts, "
        f"mic_index={mic_index}, cutoff={config.WAKE_FUZZY_CUTOFF}, "
        f"stt={config.STT_MODEL}/{config.STT_DEVICE}/{config.STT_COMPUTE_TYPE})."
    )
    print(f"Primary wake phrase: {config.WAKE_PHRASE!r}")
    print(f"Configured variants: {', '.join(config.WAKE_VARIANTS)}")
    print(f"Say '{config.WAKE_PHRASE}' clearly when prompted (no LLM calls are made).\n")

    heard_counts: Counter[str] = Counter()
    matched_count = 0

    for i in range(1, attempts + 1):
        print(f"[{i}/{attempts}] Say '{config.WAKE_PHRASE}'...")
        try:
            heard = listener.listen()
        except KeyboardInterrupt:
            print("\nWake test stopped early by user.")
            break
        except MicrophoneUnavailableError as exc:
            print(f"Microphone error: {exc}", file=sys.stderr)
            return 1
        except TranscriptionError as exc:
            print(f"  heard: <stt error: {exc}> | matched: False | reason: transcription_error")
            continue

        if heard is None:
            print("  heard: <nothing/unintelligible> | matched: False | reason: timeout_or_unknown")
            continue

        heard_counts[heard.lower()] += 1
        wake = match_wake(heard)
        if wake.matched:
            matched_count += 1
        print(
            f"  heard: {heard!r} | matched: {wake.matched} | "
            f"reason: {wake.reason} | score: {wake.score:.2f}"
        )

    print(f"\n--- {config.NAME} Wake Test Summary ---")
    print(f"Matched {matched_count}/{attempts} attempts.")
    if not heard_counts:
        print("No transcriptions were recognized.")
    else:
        print("Unique transcriptions heard:")
        for phrase, count in heard_counts.most_common():
            wake = match_wake(phrase)
            status = "matched" if wake.matched else "MISSED"
            print(f"  {phrase!r} (x{count}) -> {status} ({wake.reason})")
        print("Add any missed variants to WAKE_VARIANTS in config.py.")
    return 0


def run_text_mode(brain: ZenoBrain, debug: bool = False) -> None:
    """Run an interactive terminal REPL without requiring a microphone."""
    print(f"{config.NAME} ready in text mode (OS: {config.OS_NAME}, model: {brain.model_name}).")
    print(
        f"Type a command (e.g. '{config.WAKE_PHRASE}, how's my battery and CPU?'), "
        "or 'exit' to quit.\n"
    )

    while True:
        try:
            raw = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{config.NAME}: Goodbye.")
            break

        if not raw:
            continue

        if raw.lower() in {"exit", "quit", "bye"}:
            print(f"{config.NAME}: Goodbye.")
            break

        if _is_panic(raw):
            print(f"{config.NAME}: Stopped. Returning to idle.")
            continue

        command = _strip_wake_prefix(raw)
        if debug:
            print(f"[debug] parsed command: {command!r}")

        reply = _ask_brain_safely(brain, command, debug=debug)
        print(f"{config.NAME}: {reply}\n")


def _format_brain_error(exc: Exception) -> str:
    """Return an honest, speech-friendly fallback when brain.ask raises unexpectedly."""
    if isinstance(exc, (requests.exceptions.Timeout, TimeoutError)) or "timed out" in str(exc).lower():
        return "The AI model took too long and timed out. Please try again."
    if isinstance(exc, (requests.exceptions.ConnectionError, OllamaUnavailableError)):
        return "I could not connect to the local AI service. Please make sure Ollama is running and try again."
    if isinstance(exc, requests.RequestException):
        return "The local AI service hit a network error. Please try again."
    return "Something went wrong while processing that request. Please try again."


def _ask_brain_safely(brain: ZenoBrain, command: str, *, debug: bool = False) -> str:
    """Invoke brain.ask while converting recoverable exceptions into honest replies."""
    try:
        return brain.ask(command)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        if debug:
            print(f"[debug] brain error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return _format_brain_error(exc)


def _safe_speak(
    text: str,
    *,
    blocking: bool = False,
    debug: bool = False,
    ui: SubtitleController | None = None,
) -> bool:
    """Speak text via TTS without allowing SAPI5/audio driver errors to crash voice mode.

    Returns True when speech dispatch succeeded, False on recoverable TTS failure.
    """
    try:
        speak(text, blocking=blocking)
        return True
    except Exception as exc:
        if ui is not None:
            ui.set_error(f"Speech output unavailable: {exc}")
        if debug:
            print(f"[debug] tts error: {exc}", file=sys.stderr)
        return False


def _normalize_control_phrase(text: str) -> str:
    """Normalize text for exact control-command matching (exit, quit, sleep)."""
    return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())


def _is_sleep_command(text: str) -> bool:
    """Return True if the command explicitly asks MANGS to return to standby."""
    return _normalize_control_phrase(text) in _SLEEP_COMMANDS


def _is_exit_command(text: str) -> bool:
    """Return True if the command asks MANGS to terminate the application."""
    return _normalize_control_phrase(text) in _EXIT_COMMANDS


def _is_tts_speaking() -> bool:
    """Safely check whether the active TTS engine is currently playing audio."""
    try:
        return bool(get_tts_engine().is_speaking())
    except Exception:
        return False


def _prewarm_tts() -> None:
    """Initialize the persistent SAPI5 worker thread early when supported."""
    if not getattr(config, "TTS_PREWARM", True):
        return
    try:
        engine = get_tts_engine()
        prewarm = getattr(engine, "prewarm", None)
        if callable(prewarm):
            prewarm()
    except Exception:
        pass


def _fmt_ms(val: object) -> str:
    """Format millisecond numeric values safely for readable debug timing logs."""
    return f"{float(val):.1f}ms" if isinstance(val, (int, float)) and not isinstance(val, bool) else "n/a"


def _print_debug_timings(
    *,
    listener: object,
    wake_ms: float | None,
    brain: object,
    brain_wall_ms: float,
    tts_dispatch_ms: float | None,
) -> None:
    """Print readable timing checkpoints for a completed voice turn."""
    l_stats = getattr(listener, "last_timings", None)
    l_dict = l_stats if isinstance(l_stats, dict) else {}
    b_stats = getattr(brain, "last_timings", None)
    b_dict = b_stats if isinstance(b_stats, dict) else {}

    tts_play_ms = None
    try:
        t_stats = getattr(get_tts_engine(), "last_timings", None)
        if isinstance(t_stats, dict):
            tts_play_ms = t_stats.get("playback_ms")
    except Exception:
        pass

    parts = [
        f"listen_wait={_fmt_ms(l_dict.get('listen_wait_ms'))}",
        f"speech_detected={_fmt_ms(l_dict.get('speech_detected_ms'))}",
        f"speech_end={_fmt_ms(l_dict.get('speech_end_ms'))}",
        f"whisper={_fmt_ms(l_dict.get('whisper_ms'))}",
        f"wake={_fmt_ms(wake_ms)}",
        f"avail_check={_fmt_ms(b_dict.get('check_ms') if b_dict.get('check_ms') is not None else getattr(brain, 'last_check_ms', None))}",
        f"model_prep={_fmt_ms(b_dict.get('prep_ms'))}",
        f"model_unload={_fmt_ms(b_dict.get('unload_ms'))}",
        f"ollama_load={_fmt_ms(b_dict.get('ollama_load_ms'))}",
        f"first_token={_fmt_ms(b_dict.get('first_token_ms'))}",
        f"generation={_fmt_ms(b_dict.get('generation_ms', brain_wall_ms))}",
        f"tts_start={_fmt_ms(tts_dispatch_ms)}",
        f"tts_prev_play={_fmt_ms(tts_play_ms)}",
    ]
    if b_dict.get("yolo_ms") is not None or b_dict.get("vlm_ms") is not None:
        parts.append(f"yolo={_fmt_ms(b_dict.get('yolo_ms'))}")
        parts.append(f"vlm={_fmt_ms(b_dict.get('vlm_ms'))}")
    print(f"[debug] timings: {' | '.join(parts)}")


def _is_tts_echo(heard: str, last_spoken: str | None) -> bool:
    """Return True if a recognized utterance appears to be MANGS hearing its own TTS."""
    if not last_spoken:
        return False
    norm_heard = _normalize_control_phrase(heard)
    norm_spoken = _normalize_control_phrase(last_spoken)
    if not norm_heard or not norm_spoken:
        return False

    heard_words = norm_heard.split()
    if len(heard_words) < 2:
        return False

    if norm_heard == norm_spoken:
        return True
    if (
        len(norm_heard) >= 0.65 * len(norm_spoken)
        and difflib.SequenceMatcher(None, norm_heard, norm_spoken).ratio() >= 0.85
    ):
        return True
    return False


def _wait_for_tts_playback(
    *,
    stop_event: threading.Event | None = None,
    ui: SubtitleController | None = None,
) -> bool:
    """Wait until active TTS finishes (plus a short acoustic tail) to avoid self-capture.

    Returns True if we waited for active playback, False if TTS was already idle.
    """
    if not getattr(config, "PAUSE_MIC_DURING_TTS", True):
        return False
    if not _is_tts_speaking():
        return False

    if ui is not None:
        ui.set_status(UIStatus.SPEAKING)
    max_wait = max(0.5, float(getattr(config, "TTS_MIC_GUARD_MAX_SECONDS", 60.0)))
    deadline = time.monotonic() + max_wait
    while _is_tts_speaking():
        if stop_event is not None and stop_event.is_set():
            stop_speaking()
            return True
        if time.monotonic() >= deadline:
            break
        time.sleep(0.03)

    tail = max(0.0, float(getattr(config, "TTS_MIC_GUARD_TAIL_SECONDS", 0.15)))
    if tail > 0 and (stop_event is None or not stop_event.is_set()):
        time.sleep(tail)
    return True


def _attempt_mic_reconnect(
    *,
    mic_index: int | None,
    ui: SubtitleController,
    stop_event: threading.Event | None,
    debug: bool,
) -> VoiceListener | None:
    """Try bounded reconnection attempts after a mid-session microphone disconnect."""
    attempts = max(0, int(getattr(config, "MIC_RECONNECT_ATTEMPTS", 3)))
    delay = max(0.1, float(getattr(config, "MIC_RECONNECT_DELAY_SECONDS", 1.5)))
    for attempt in range(1, attempts + 1):
        if stop_event is not None and stop_event.is_set():
            return None
        ui.set_status(UIStatus.ERROR, f"Reconnecting microphone ({attempt}/{attempts})…")
        if debug:
            print(f"[debug] microphone reconnect attempt {attempt}/{attempts}")
        if stop_event is not None:
            if stop_event.wait(delay):
                return None
        else:
            time.sleep(delay)
        try:
            reconnected = VoiceListener(device_index=mic_index)
            ui.clear_error()
            return reconnected
        except MicrophoneUnavailableError as exc:
            ui.set_error(f"Microphone unavailable: {exc}")
    return None


def _should_launch_subtitle_ui(args: argparse.Namespace) -> bool:
    """Return True when the Tkinter subtitle window should open automatically."""
    if args.mode != "voice" or getattr(args, "no_ui", False):
        return False
    if not getattr(config, "SUBTITLE_UI_ENABLED", True):
        return False
    return sys.stdout is None or sys.stdout.isatty()


def run_voice_mode(
    brain: ZenoBrain,
    debug: bool = False,
    mic_index: int | None = config.MIC_DEVICE_INDEX,
    *,
    continuous: bool | None = None,
    conversation_timeout: float | None = None,
    ui: SubtitleController | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    """Run the voice-controlled loop with continuous conversation state management."""
    active_ui: SubtitleController = ui if ui is not None else NullSubtitleUI()
    active_ui.set_status(UIStatus.INITIALIZING, "Initializing microphone…")

    try:
        listener = VoiceListener(device_index=mic_index)
    except MicrophoneUnavailableError as exc:
        active_ui.set_status(UIStatus.ERROR, "Microphone unavailable")
        active_ui.set_error(str(exc))
        print(f"Microphone error: {exc}", file=sys.stderr)
        print("Tip: run 'python main.py --mode text' to test without a microphone.", file=sys.stderr)
        return 1

    use_continuous = (
        config.CONTINUOUS_CONVERSATION if continuous is None else bool(continuous)
    )
    timeout_sec = (
        config.CONVERSATION_TIMEOUT_SECONDS
        if conversation_timeout is None
        else float(conversation_timeout)
    )
    if timeout_sec <= 0:
        timeout_sec = 20.0

    print(
        f"{config.NAME} listening in voice mode "
        f"(OS: {config.OS_NAME}, model: {brain.model_name}, mic_index={mic_index}, "
        f"stt: {config.STT_MODEL}/{config.STT_DEVICE}/{config.STT_COMPUTE_TYPE}, "
        f"continuous={use_continuous}, timeout={timeout_sec:g}s)."
    )
    print(
        f"Say '{config.WAKE_PHRASE}, <command>' to start, "
        "'Hey Zeno stop' to interrupt, or Ctrl+C to exit.\n"
    )
    active_ui.set_status(UIStatus.INITIALIZING, "Preparing voice engine…")
    _prewarm_tts()
    active_ui.clear_error()

    # Wire optional SAPI5 word-level subtitle synchronization without touching engines
    # that do not implement set_subtitle_callback.
    subtitle_hook_engine = None
    try:
        engine = get_tts_engine()
        if hasattr(engine, "set_subtitle_callback"):
            def _on_tts_subtitle(event: str, full_text: str, spoken_prefix: str) -> None:
                if event == "start":
                    active_ui.set_status(UIStatus.SPEAKING)
                    active_ui.set_assistant_subtitle(full_text, "")
                elif event == "word":
                    active_ui.set_assistant_subtitle(full_text, spoken_prefix)
                elif event == "end":
                    active_ui.set_assistant_subtitle(full_text, full_text)
                elif event == "stop":
                    active_ui.set_assistant_subtitle(full_text, spoken_prefix or None)

            engine.set_subtitle_callback(_on_tts_subtitle)
            subtitle_hook_engine = engine
    except Exception:
        subtitle_hook_engine = None

    state = ConversationState.STANDBY
    last_activity_at: float | None = None
    echo_candidate: str | None = None
    reported_stt_error = False

    def _transition_to_standby(reason: str) -> None:
        nonlocal state, last_activity_at, echo_candidate
        state = ConversationState.RETURN_TO_STANDBY
        if debug:
            print(f"[debug] state={state.value} ({reason}) -> STANDBY")
        state = ConversationState.STANDBY
        last_activity_at = None
        echo_candidate = None

    def _enter_active_or_standby(spoken_text: str | None) -> None:
        nonlocal state, last_activity_at, echo_candidate
        echo_candidate = spoken_text
        if use_continuous:
            state = ConversationState.ACTIVE
            # Timer starts AFTER processing and speaking complete so only idle user
            # wait time counts toward the inactivity timeout.
            last_activity_at = time.monotonic()
        else:
            _transition_to_standby("single_turn_complete")

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                stop_speaking()
                return 0

            waited_for_tts = _wait_for_tts_playback(stop_event=stop_event, ui=active_ui)
            if stop_event is not None and stop_event.is_set():
                stop_speaking()
                return 0
            if waited_for_tts and state == ConversationState.ACTIVE:
                last_activity_at = time.monotonic()

            tts_active_before_listen = _is_tts_speaking()
            listen_detail = (
                "Follow-up mode"
                if state == ConversationState.ACTIVE
                else f"Say \"{config.WAKE_PHRASE}\""
            )
            active_ui.set_status(UIStatus.LISTENING, listen_detail)

            try:
                heard = listener.listen()
            except KeyboardInterrupt:
                stop_speaking()
                print(f"\n{config.NAME}: Goodbye.")
                return 0
            except MicrophoneUnavailableError as exc:
                stop_speaking()
                active_ui.set_status(UIStatus.ERROR, "Microphone disconnected")
                active_ui.set_error(f"Microphone error: {exc}")
                print(f"Microphone error: {exc}", file=sys.stderr)
                reconnected = _attempt_mic_reconnect(
                    mic_index=mic_index,
                    ui=active_ui,
                    stop_event=stop_event,
                    debug=debug,
                )
                if reconnected is None:
                    return 1
                listener = reconnected
                continue
            except TranscriptionError as exc:
                active_ui.set_status(UIStatus.ERROR, "Speech recognition issue")
                active_ui.set_error(f"Speech recognition error: {exc}")
                if not reported_stt_error:
                    msg = (
                        "Local speech transcription hit an error. "
                        "Check console diagnostics for details."
                    )
                    print(f"{config.NAME}: {msg} ({exc})")
                    active_ui.set_assistant_subtitle(msg)
                    _safe_speak(msg, debug=debug, ui=active_ui)
                    reported_stt_error = True
                if debug:
                    print(f"[debug] stt error: {exc}")
                # Transcription failures must never activate a standby session or reset/extend
                # the active inactivity timer.
                if state == ConversationState.ACTIVE and (
                    not use_continuous
                    or (
                        last_activity_at is not None
                        and (time.monotonic() - last_activity_at) >= timeout_sec
                    )
                ):
                    _transition_to_standby("stt_error_after_timeout")
                continue

            # Exclude asynchronous TTS playback duration from user inactivity when playback
            # finishes between listen() cycles.
            if (
                state == ConversationState.ACTIVE
                and tts_active_before_listen
                and not _is_tts_speaking()
            ):
                last_activity_at = time.monotonic()

            if heard is None or not heard.strip():
                echo_candidate = None
                if state == ConversationState.ACTIVE and (
                    not use_continuous
                    or (
                        last_activity_at is not None
                        and (time.monotonic() - last_activity_at) >= timeout_sec
                    )
                ):
                    _transition_to_standby(f"inactive>={timeout_sec:g}s")
                continue

            reported_stt_error = False
            active_ui.clear_error()

            if debug:
                print(f"[debug] state={state.value} heard={heard!r}")

            # Panic check always interrupts ongoing speech immediately in both STANDBY and ACTIVE
            if _is_panic(heard) or (
                state == ConversationState.ACTIVE
                and _normalize_control_phrase(heard) == "stop"
            ):
                stop_speaking()
                _transition_to_standby("panic_stop")
                active_ui.set_user_subtitle(heard)
                active_ui.set_assistant_subtitle("Stopped.")
                print(f"{config.NAME}: Stopped.")
                continue

            # Ignore likely self-TTS echo immediately after speech playback before consuming command
            current_echo = echo_candidate
            echo_candidate = None
            if state == ConversationState.ACTIVE and _is_tts_echo(heard, current_echo):
                if debug:
                    print(f"[debug] ignored self-TTS echo: {heard!r}")
                continue

            t_wake0 = time.perf_counter()
            wake = match_wake(heard)
            wake_ms = (time.perf_counter() - t_wake0) * 1000.0
            if state == ConversationState.STANDBY:
                if debug:
                    print(
                        f"[debug] wake decision: matched={wake.matched} "
                        f"({wake.reason}) | wake_ms={wake_ms:.1f}ms | stripped={wake.stripped!r}"
                    )
                if not wake.matched:
                    continue

                active_ui.set_status(UIStatus.HEARING)
                active_ui.set_user_subtitle(heard)

                if not wake.stripped:
                    state = ConversationState.SPEAKING
                    ack = "Yes, I'm listening."
                    active_ui.set_status(UIStatus.SPEAKING)
                    active_ui.set_assistant_subtitle(ack)
                    print(f"{config.NAME}: {ack}")
                    t_tts0 = time.perf_counter()
                    _safe_speak(ack, debug=debug, ui=active_ui)
                    tts_dispatch_ms = (time.perf_counter() - t_tts0) * 1000.0
                    if debug:
                        _print_debug_timings(
                            listener=listener,
                            wake_ms=wake_ms,
                            brain=brain,
                            brain_wall_ms=0.0,
                            tts_dispatch_ms=tts_dispatch_ms,
                        )
                    echo_candidate = ack
                    state = ConversationState.ACTIVE
                    last_activity_at = time.monotonic()
                    continue

                command = wake.stripped
            else:
                active_ui.set_status(UIStatus.HEARING)
                active_ui.set_user_subtitle(heard)

                if wake.matched and not wake.stripped:
                    state = ConversationState.SPEAKING
                    ack = "Yes, I'm listening."
                    active_ui.set_status(UIStatus.SPEAKING)
                    active_ui.set_assistant_subtitle(ack)
                    print(f"{config.NAME}: {ack}")
                    t_tts0 = time.perf_counter()
                    _safe_speak(ack, debug=debug, ui=active_ui)
                    tts_dispatch_ms = (time.perf_counter() - t_tts0) * 1000.0
                    if debug:
                        _print_debug_timings(
                            listener=listener,
                            wake_ms=wake_ms,
                            brain=brain,
                            brain_wall_ms=0.0,
                            tts_dispatch_ms=tts_dispatch_ms,
                        )
                    _enter_active_or_standby(ack)
                    continue

                command = wake.stripped if wake.matched else heard.strip()

            if _is_sleep_command(command):
                state = ConversationState.RETURN_TO_STANDBY
                sleep_msg = "Going back to standby."
                active_ui.set_status(UIStatus.SPEAKING)
                active_ui.set_assistant_subtitle(sleep_msg)
                print(f"{config.NAME}: {sleep_msg}")
                _safe_speak(sleep_msg, debug=debug, ui=active_ui)
                _transition_to_standby("explicit_sleep_command")
                continue

            if _is_exit_command(command):
                stop_speaking()
                bye_msg = "Goodbye."
                active_ui.set_status(UIStatus.SPEAKING)
                active_ui.set_assistant_subtitle(bye_msg)
                print(f"{config.NAME}: {bye_msg}")
                _safe_speak(bye_msg, blocking=True, debug=debug, ui=active_ui)
                return 0

            active_ui.set_user_subtitle(command)
            print(f"You: {command}")
            state = ConversationState.PROCESSING
            active_ui.set_status(UIStatus.THINKING)
            t_brain0 = time.perf_counter()
            reply = _ask_brain_safely(brain, command, debug=debug)
            brain_wall_ms = (time.perf_counter() - t_brain0) * 1000.0
            state = ConversationState.SPEAKING
            active_ui.set_status(UIStatus.SPEAKING)
            active_ui.set_assistant_subtitle(reply)
            print(f"{config.NAME}: {reply}\n")
            t_tts0 = time.perf_counter()
            _safe_speak(reply, debug=debug, ui=active_ui)
            tts_dispatch_ms = (time.perf_counter() - t_tts0) * 1000.0
            if debug:
                _print_debug_timings(
                    listener=listener,
                    wake_ms=wake_ms,
                    brain=brain,
                    brain_wall_ms=brain_wall_ms,
                    tts_dispatch_ms=tts_dispatch_ms,
                )
            _enter_active_or_standby(reply)
    finally:
        if subtitle_hook_engine is not None:
            try:
                subtitle_hook_engine.set_subtitle_callback(None)
            except Exception:
                pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="ZENO — voice-first laptop assistant.")
    parser.add_argument(
        "--mode",
        choices=["voice", "text", "wake-test"],
        default="voice",
        help="Mode: 'voice' (default, mic + subtitles + TTS), 'text' (dev/debug REPL), or 'wake-test'.",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Disable the subtitle overlay window in voice mode.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Launch the sand particle interface in compact windowed mode instead of fullscreen.",
    )
    parser.add_argument(
        "--list-mics",
        action="store_true",
        help="List available input microphone devices with their indices and exit.",
    )
    parser.add_argument(
        "--mic-index",
        type=int,
        default=config.MIC_DEVICE_INDEX,
        help="Input microphone device index (overrides ZENO_MIC_INDEX / MANGS_MIC_INDEX in .env).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print diagnostic output (including raw recognized speech in voice mode).",
    )
    return parser.parse_args(argv)


def _print_tool_output(tool_name: str, args: dict[str, object], output: str) -> None:
    """Print the tool call arguments and full output to the console."""
    arg_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
    print(f"[tool] {tool_name}({arg_str})")
    print(f"[output] {output}")


def _run_voice_session(
    args: argparse.Namespace,
    *,
    ui: SubtitleController | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    """Initialize ZenoBrain and run voice mode cleanly with guaranteed teardown."""
    if ui is not None:
        ui.set_status(UIStatus.INITIALIZING, "Connecting to local AI…")
    try:
        brain = ZenoBrain(on_tool_output=_print_tool_output)
    except (ValueError, OllamaUnavailableError) as exc:
        if ui is not None:
            ui.set_status(UIStatus.ERROR, "Startup error")
            ui.set_error(str(exc))
        print(f"Startup error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        if ui is not None:
            ui.set_status(UIStatus.ERROR, "Startup error")
            ui.set_error(f"Failed to initialize {config.NAME}: {exc}")
        print(f"Failed to initialize {config.NAME}: {exc}", file=sys.stderr)
        return 1

    try:
        return run_voice_mode(
            brain,
            debug=args.debug,
            mic_index=args.mic_index,
            ui=ui,
            stop_event=stop_event,
        )
    finally:
        brain.close()


def main(argv: list[str] | None = None) -> int:
    """Initialize ZENO and start the selected interaction loop."""
    args = parse_args(argv)

    if args.list_mics:
        return print_input_mics()

    if args.mode == "wake-test":
        return run_wake_test(mic_index=args.mic_index)

    if args.mode == "voice":
        if _should_launch_subtitle_ui(args):
            return run_with_subtitle_ui(
                lambda ui, stop_event: _run_voice_session(
                    args, ui=ui, stop_event=stop_event
                ),
                title=config.NAME,
                enabled=True,
                fullscreen=(config.UI_FULLSCREEN and not args.compact),
                particle_count=config.PARTICLE_COUNT,
                target_fps=config.UI_TARGET_FPS,
            )
        return _run_voice_session(args)

    try:
        brain = ZenoBrain(on_tool_output=_print_tool_output)
    except (ValueError, OllamaUnavailableError) as exc:
        print(f"Startup error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Failed to initialize {config.NAME}: {exc}", file=sys.stderr)
        return 1

    try:
        run_text_mode(brain, debug=args.debug)
        return 0
    finally:
        brain.close()


if __name__ == "__main__":
    raise SystemExit(main())
