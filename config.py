"""Configuration settings for the ZENO voice-controlled assistant."""

from __future__ import annotations

import math
import os
import platform
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
LOGS_DIR = BASE_DIR / "logs"
ACTIONS_LOG_PATH = LOGS_DIR / "actions.log"

load_dotenv(dotenv_path=ENV_PATH)

NAME: str = "ZENO"
WAKE_PHRASE: str = "Hey Zeno"

def _parse_bool_env(name: str, default: bool) -> bool:
    """Read a boolean environment variable safely with fallback to default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_positive_float_env(name: str, default: float) -> float:
    """Read a finite positive float environment variable with fallback to default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return value if math.isfinite(value) and value > 0 else default


def _parse_positive_int_env(name: str, default: int) -> int:
    """Read a strictly positive integer environment variable with fallback to default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return value if value > 0 else default


def _parse_non_negative_int_env(name: str, default: int) -> int:
    """Read a non-negative integer environment variable with fallback to default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return value if value >= 0 else default


# Local LLM settings (Ollama)
LLM_PROVIDER: str = os.getenv("ZENO_LLM_PROVIDER", "ollama").strip().lower() or "ollama"
OLLAMA_MODEL: str = os.getenv("ZENO_OLLAMA_MODEL", "qwen3:4b").strip() or "qwen3:4b"
OLLAMA_HOST: str = (
    os.getenv("ZENO_OLLAMA_HOST", "http://localhost:11434").strip()
    or "http://localhost:11434"
).rstrip("/")
OLLAMA_TIMEOUT_SECONDS: float = _parse_positive_float_env("ZENO_OLLAMA_TIMEOUT_SECONDS", 60.0)
OLLAMA_CHECK_TIMEOUT_SECONDS: float = 3.0
OLLAMA_KEEP_ALIVE: str = os.getenv("ZENO_OLLAMA_KEEP_ALIVE", "10m").strip() or "10m"
OLLAMA_TEMPERATURE: float = 0.3
OLLAMA_NUM_PREDICT: int = _parse_positive_int_env("ZENO_OLLAMA_NUM_PREDICT", 768)
MAX_HISTORY_MESSAGES: int = _parse_positive_int_env("ZENO_MAX_HISTORY_MESSAGES", 12)

# Backward-compatible model alias used in status banners
MODEL_NAME: str = OLLAMA_MODEL

# Runtime OS detection: "windows", "darwin", or "linux"
OS_NAME: str = platform.system().lower()

# Wake phrase matching settings
DEFAULT_WAKE_PHRASES: tuple[str, ...] = (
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

WAKE_PHRASE_VARIANTS: dict[str, tuple[str, ...]] = {
    "zeno": ("zeno", "xenon", "zanon", "does that know"),
    "yo zeno": ("yo zeno", "yo xeno", "yo zino", "yo zeeno", "yo geno", "yo xenon", "yo zanon"),
    "what's up zeno": (
        "what's up zeno",
        "whats up zeno",
        "what up zeno",
        "what is up zeno",
        "wassup zeno",
        "what's up xeno",
        "whats up xeno",
        "what's up xenon",
        "whats up xenon",
        "what's up zanon",
        "whats up zanon",
    ),
    "hello zeno": (
        "hello zeno",
        "hello xeno",
        "hello zino",
        "hullo zeno",
        "halo zeno",
        "hello xenon",
        "hello zanon",
    ),
    "zeno sunn": (
        "zeno sunn",
        "zeno sun",
        "zeno suno",
        "zeno sunna",
        "zeno soon",
        "zeno son",
        "xeno sunn",
        "xeno sun",
        "zino sunn",
        "zino sun",
        "xenon sunn",
        "xenon sun",
        "zanon sunn",
        "zanon sun",
        "zeno सुन",
        "zeno सुनो",
    ),
    "hey zeno": (
        "hey zeno",
        "hay zeno",
        "hey xeno",
        "hey zino",
        "hey zeeno",
        "hey geno",
        "hey xenon",
        "hey zanon",
        "oh hey zeno",
        "oh hey xeno",
        "oh hey zino",
        "oh hey xenon",
        "oh hey zanon",
    ),
    "okay zeno": (
        "okay zeno",
        "ok zeno",
        "okay xeno",
        "ok xeno",
        "okay zino",
        "ok zino",
        "okay xenon",
        "ok xenon",
        "okay zanon",
        "ok zanon",
    ),
    "hi zeno": ("hi zeno", "high zeno", "hi xeno", "hi zino", "hi xenon", "hi zanon"),
    "listen zeno": ("listen zeno", "listen xeno", "listen zino", "listen xenon", "listen zanon"),
    "wake up zeno": (
        "wake up zeno",
        "wake up xeno",
        "wake up zino",
        "wake up xenon",
        "wake up zanon",
    ),
    "oye zeno": (
        "oye zeno",
        "oi zeno",
        "oy zeno",
        "oye xeno",
        "oye zino",
        "oye xenon",
        "oye zanon",
    ),
    "are you there zeno": (
        "are you there zeno",
        "are you there xeno",
        "are you there zino",
        "are you there xenon",
        "are you there zanon",
        "r u there zeno",
    ),
    "zeno listen": ("zeno listen", "xeno listen", "zino listen", "xenon listen", "zanon listen"),
    "zeno ji": (
        "zeno ji",
        "zeno jee",
        "zeno g",
        "zeno जी",
        "xeno ji",
        "zino ji",
        "xenon ji",
        "zanon ji",
    ),
    "is that all": (
        "is that all zeno",
        "is that all xeno",
        "is that all zino",
        "is that all xenon",
        "is that all zanon",
        "is that all",
    ),
}


def _parse_wake_phrases_env() -> tuple[str, ...]:
    """Read custom wake phrases from ZENO_WAKE_PHRASES or return DEFAULT_WAKE_PHRASES."""
    raw = os.getenv("ZENO_WAKE_PHRASES", "").strip()
    if not raw:
        return DEFAULT_WAKE_PHRASES
    sep = ";" if ";" in raw else ","
    parsed = tuple(part.strip() for part in raw.split(sep) if part.strip())
    return parsed or DEFAULT_WAKE_PHRASES


WAKE_PHRASES: tuple[str, ...] = _parse_wake_phrases_env()
WAKE_VARIANTS: tuple[str, ...] = tuple(
    dict.fromkeys(
        variant
        for variants in WAKE_PHRASE_VARIANTS.values()
        for variant in variants
    )
)
WAKE_FUZZY_CUTOFF: float = 0.75
PANIC_PHRASES: tuple[str, ...] = ("hey zeno stop", "zeno stop")

# Voice I/O settings (supports ZENO_MIC_INDEX with MANGS_MIC_INDEX fallback)
_raw_mic_index = (
    os.getenv("ZENO_MIC_INDEX") or os.getenv("MANGS_MIC_INDEX") or ""
).strip()
MIC_DEVICE_INDEX: int | None = int(_raw_mic_index) if _raw_mic_index.isdigit() else None
MIC_RECONNECT_ATTEMPTS: int = _parse_non_negative_int_env("ZENO_MIC_RECONNECT_ATTEMPTS", 3)
MIC_RECONNECT_DELAY_SECONDS: float = _parse_positive_float_env("ZENO_MIC_RECONNECT_DELAY", 1.5)
PAUSE_MIC_DURING_TTS: bool = _parse_bool_env("ZENO_PAUSE_MIC_DURING_TTS", True)
TTS_MIC_GUARD_TAIL_SECONDS: float = _parse_positive_float_env("ZENO_TTS_MIC_GUARD_TAIL", 0.15)
TTS_MIC_GUARD_MAX_SECONDS: float = _parse_positive_float_env("ZENO_TTS_MIC_GUARD_MAX", 60.0)
SUBTITLE_UI_ENABLED: bool = _parse_bool_env("ZENO_SUBTITLE_UI", True)
UI_FULLSCREEN: bool = _parse_bool_env("ZENO_UI_FULLSCREEN", True)
UI_TARGET_FPS: int = _parse_positive_int_env("ZENO_UI_TARGET_FPS", 33)
PARTICLE_COUNT: int = _parse_positive_int_env("ZENO_PARTICLE_COUNT", 2600)
LISTEN_TIMEOUT_SECONDS: float = _parse_positive_float_env("ZENO_LISTEN_TIMEOUT", 4.0)
PHRASE_TIME_LIMIT_SECONDS: float = _parse_positive_float_env("ZENO_PHRASE_TIME_LIMIT", 10.0)
AMBIENT_CALIBRATION_SECONDS: float = _parse_positive_float_env("ZENO_AMBIENT_CALIBRATION", 0.5)
PAUSE_THRESHOLD_SECONDS: float = _parse_positive_float_env("ZENO_PAUSE_THRESHOLD", 0.6)
NON_SPEAKING_DURATION_SECONDS: float = min(
    PAUSE_THRESHOLD_SECONDS,
    _parse_positive_float_env("ZENO_NON_SPEAKING_DURATION", 0.35),
)
PHRASE_THRESHOLD_SECONDS: float = _parse_positive_float_env("ZENO_PHRASE_THRESHOLD", 0.25)
MIN_SPEECH_DURATION_SECONDS: float = _parse_positive_float_env("ZENO_MIN_SPEECH_DURATION", 0.15)
TTS_RATE: int = _parse_positive_int_env("ZENO_TTS_RATE", 200)
TTS_PREWARM: bool = _parse_bool_env("ZENO_TTS_PREWARM", True)

# Continuous conversation settings (Stage 11)
CONTINUOUS_CONVERSATION: bool = _parse_bool_env("ZENO_CONTINUOUS_CONVERSATION", True)
CONVERSATION_TIMEOUT_SECONDS: float = _parse_positive_float_env(
    "ZENO_CONVERSATION_TIMEOUT", 20.0
)

# Local speech-to-text settings (faster-whisper)
STT_MODEL: str = os.getenv("ZENO_STT_MODEL", "small").strip() or "small"
STT_DEVICE: str = os.getenv("ZENO_STT_DEVICE", "cpu").strip() or "cpu"
STT_COMPUTE_TYPE: str = os.getenv("ZENO_STT_COMPUTE_TYPE", "int8").strip() or "int8"
STT_LANGUAGE: str = os.getenv("ZENO_STT_LANGUAGE", "en").strip() or "en"
STT_BEAM_SIZE: int = _parse_positive_int_env("ZENO_STT_BEAM_SIZE", 1)
STT_CPU_THREADS: int = _parse_non_negative_int_env("ZENO_STT_CPU_THREADS", 0)

# Safety & execution limits
COMMAND_TIMEOUT_SECONDS: int = 30
COMMAND_MAX_OUTPUT_CHARS: int = 1500

# Optional fast-reply optimization: tools listed here speak their output directly
# without making a second LLM summarization call.
FAST_REPLY_TOOLS: tuple[str, ...] = (
    "open_app",
    "open_website",
    "search_web",
    "system_status",
)


def _build_default_search_dirs() -> tuple[Path, ...]:
    """Build deduplicated default user directories, including OneDrive folders on Windows."""
    candidates: list[Path] = []
    roots = [Path.home()]
    onedrive = os.environ.get("OneDrive") or str(Path.home() / "OneDrive")
    if onedrive:
        roots.append(Path(onedrive))

    for root in roots:
        for folder in ("Desktop", "Documents", "Downloads"):
            candidates.append(root / folder)

    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return tuple(unique)


DEFAULT_SEARCH_DIRS: tuple[Path, ...] = _build_default_search_dirs()
