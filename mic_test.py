"""Standalone microphone and local faster-whisper diagnostic test for ZENO."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

import config
from voice import (
    LocalWhisperTranscriber,
    MicrophoneUnavailableError,
    TranscriptionError,
    VoiceListener,
    list_input_microphones,
    match_wake,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for the standalone microphone test."""
    parser = argparse.ArgumentParser(
        description="Standalone ZENO microphone capture and faster-whisper transcription test."
    )
    parser.add_argument(
        "--list-mics",
        action="store_true",
        help="List available input devices with their indices and exit.",
    )
    parser.add_argument(
        "--mic-index",
        type=int,
        default=config.MIC_DEVICE_INDEX,
        help="Input microphone device index (default: ZENO_MIC_INDEX / system default).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Seconds to wait for speech to start (default: wait indefinitely).",
    )
    parser.add_argument(
        "--phrase-limit",
        type=float,
        default=15.0,
        help="Maximum seconds to capture a single spoken sentence (default: 15).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Open the microphone, capture one spoken sentence, and transcribe with faster-whisper."""
    args = parse_args(argv)

    if args.list_mics:
        devices = list_input_microphones()
        if not devices:
            print("No input microphone devices found.")
            return 1
        print("Available input microphones:")
        for idx, name in devices:
            print(f"  [{idx}] {name}")
        return 0

    transcriber = LocalWhisperTranscriber(
        model_name=config.STT_MODEL,
        device=config.STT_DEVICE,
        compute_type=config.STT_COMPUTE_TYPE,
        language=config.STT_LANGUAGE,
    )
    print(
        f"STT config: model={transcriber.model_name}, "
        f"device={transcriber.device}, compute_type={transcriber.compute_type}, "
        f"language={transcriber.language}"
    )
    print(f"Opening microphone (mic_index={args.mic_index}) and calibrating ambient noise...")

    try:
        listener = VoiceListener(
            device_index=args.mic_index,
            timeout=args.timeout,
            phrase_time_limit=args.phrase_limit,
            transcriber=transcriber,
        )
    except MicrophoneUnavailableError as exc:
        print(f"Microphone error: {exc}", file=sys.stderr)
        return 1

    # Adjust pause threshold slightly so a natural multi-word sentence isn't cut short early.
    listener.recognizer.pause_threshold = 1.0

    print(
        f"Microphone ready (sample_rate={listener._mic.SAMPLE_RATE} Hz, "
        f"energy_threshold={listener.recognizer.energy_threshold:.1f})."
    )
    print("Speak now (waiting for a full sentence; press Ctrl+C to cancel)...")

    try:
        heard = listener.listen()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 0
    except MicrophoneUnavailableError as exc:
        print(f"Microphone error while listening: {exc}", file=sys.stderr)
        return 1
    except TranscriptionError as exc:
        print(f"Transcription error: {exc}", file=sys.stderr)
        return 1

    if heard is None:
        print("No speech detected or transcription was empty.")
        return 0

    wake = match_wake(heard)
    print(f"Recognized sentence: {heard}")
    print(f"Wake matched: {wake.matched} ({wake.reason}, score={wake.score:.2f})")
    print(f"Stripped command: {wake.stripped!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
