"""Thread-safe real-time microphone and speaker audio amplitude taps for ZENO UI."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import config

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional fallback
    np = None  # type: ignore[assignment]


def pcm_int16_to_level(raw_bytes: bytes) -> float:
    """Map raw 16-bit PCM mono audio bytes to a perceptual normalized level in [0.0, 1.0]."""
    if not raw_bytes or len(raw_bytes) < 2 or len(raw_bytes) % 2 != 0:
        return 0.0

    if np is not None:
        samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(samples * samples))) / 32768.0
    else:  # pragma: no cover - fallback when numpy missing
        import array

        arr = array.array("h")
        arr.frombytes(raw_bytes)
        if not arr:
            return 0.0
        rms = math.sqrt(sum(s * s for s in arr) / len(arr)) / 32768.0

    if rms <= 1e-6:
        return 0.0
    # Speech typically sits between roughly -58 dBFS (quiet room) and -12 dBFS (loud voice).
    dbfs = 20.0 * math.log10(rms)
    norm = (dbfs + 58.0) / 46.0
    return max(0.0, min(1.0, norm))


def speaker_peak_to_level(peak: float) -> float:
    """Shape raw WASAPI render peak [0.0, 1.0] into a smooth visual level."""
    p = max(0.0, min(1.0, float(peak)))
    if p <= 1e-4:
        return 0.0
    return max(0.0, min(1.0, p ** 0.62))


class AudioLevelBridge:
    """Thread-safe container sharing real microphone & TTS playback amplitudes with the UI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mic_level: float = 0.0
        self._mic_updated_at: float = 0.0
        self._mic_energy_rms: float = 0.0
        self._mic_threshold: float = 0.0
        self._tts_level: float = 0.0
        self._tts_updated_at: float = 0.0

    def set_mic_threshold(self, threshold: float) -> None:
        with self._lock:
            self._mic_threshold = max(0.0, float(threshold))

    def push_mic_pcm(self, raw_bytes: bytes) -> float:
        """Compute and publish real microphone level from a raw 16-bit PCM chunk."""
        level = pcm_int16_to_level(raw_bytes)
        raw_rms = 0.0
        if np is not None and raw_bytes and len(raw_bytes) >= 2 and len(raw_bytes) % 2 == 0:
            samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
            if samples.size:
                raw_rms = float(np.sqrt(np.mean(samples * samples)))
        now = time.monotonic()
        with self._lock:
            self._mic_level = level
            self._mic_energy_rms = raw_rms
            self._mic_updated_at = now
        return level

    def set_mic_level(self, level: float) -> None:
        clamped = max(0.0, min(1.0, float(level)))
        now = time.monotonic()
        with self._lock:
            self._mic_level = clamped
            self._mic_updated_at = now

    def set_tts_level(self, level: float) -> None:
        clamped = max(0.0, min(1.0, float(level)))
        now = time.monotonic()
        with self._lock:
            self._tts_level = clamped
            self._tts_updated_at = now

    def get_mic_level(self, *, max_age: float = 0.35) -> float:
        """Return latest real mic level, gently decaying to 0 when stream is idle."""
        now = time.monotonic()
        with self._lock:
            age = now - self._mic_updated_at
            if self._mic_updated_at <= 0.0 or age > max_age:
                return 0.0
            fade = max(0.0, 1.0 - max(0.0, age - 0.12) / max(0.05, max_age - 0.12))
            return self._mic_level * fade

    def is_speech_active(self, *, max_age: float = 0.28) -> bool:
        """Return True when real incoming mic energy exceeds the calibrated threshold."""
        now = time.monotonic()
        with self._lock:
            if self._mic_updated_at <= 0.0 or (now - self._mic_updated_at) > max_age:
                return False
            if self._mic_threshold > 0.0:
                return self._mic_energy_rms > max(self._mic_threshold * 1.15, 35.0)
            return self._mic_level > 0.32

    def get_tts_level(self, *, max_age: float = 0.25) -> float:
        """Return latest real speaker/TTS amplitude, returning 0 when stale."""
        now = time.monotonic()
        with self._lock:
            if self._tts_updated_at <= 0.0 or (now - self._tts_updated_at) > max_age:
                return 0.0
            return self._tts_level

    def reset(self) -> None:
        with self._lock:
            self._mic_level = 0.0
            self._mic_energy_rms = 0.0
            self._mic_updated_at = 0.0
            self._tts_level = 0.0
            self._tts_updated_at = 0.0


class SpeakerPeakMeter:
    """Reads real-time default render endpoint peak level via Windows WASAPI.

    Safe to call from a single owning thread (e.g., the UI thread). Degrades cleanly
    to returning ``None`` on non-Windows systems or if COM/WASAPI is unavailable.
    """

    def __init__(self) -> None:
        self._initialized = False
        self._available = False
        self._meter: Any = None
        self._com_owned = False

    def _ensure_init(self) -> bool:
        if self._initialized:
            return self._available
        self._initialized = True
        if config.OS_NAME != "windows":
            return False
        try:
            import ctypes
            from ctypes import wintypes

            import comtypes
            from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

            try:
                comtypes.CoInitialize()
                self._com_owned = True
            except Exception:
                self._com_owned = False

            clsid_enumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
            iid_meter = GUID("{C02216F6-8C67-4B5B-9D00-D008E73E0064}")

            class _IAudioMeterInformation(IUnknown):
                _iid_ = iid_meter
                _methods_ = [
                    COMMETHOD(
                        [],
                        HRESULT,
                        "GetPeakValue",
                        (["out"], ctypes.POINTER(ctypes.c_float), "pfPeak"),
                    ),
                ]

            class _IMMDevice(IUnknown):
                _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
                _methods_ = [
                    COMMETHOD(
                        [],
                        HRESULT,
                        "Activate",
                        (["in"], ctypes.POINTER(GUID), "iid"),
                        (["in"], wintypes.DWORD, "dwClsCtx"),
                        (["in"], ctypes.c_void_p, "pActivationParams"),
                        (["out"], ctypes.POINTER(ctypes.POINTER(IUnknown)), "ppInterface"),
                    ),
                ]

            class _IMMDeviceEnumerator(IUnknown):
                _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
                _methods_ = [
                    COMMETHOD(
                        [],
                        HRESULT,
                        "EnumAudioEndpoints",
                        (["in"], wintypes.DWORD, "dataFlow"),
                        (["in"], wintypes.DWORD, "dwStateMask"),
                        (["out"], ctypes.POINTER(ctypes.c_void_p), "ppDevices"),
                    ),
                    COMMETHOD(
                        [],
                        HRESULT,
                        "GetDefaultAudioEndpoint",
                        (["in"], wintypes.DWORD, "dataFlow"),
                        (["in"], wintypes.DWORD, "role"),
                        (["out"], ctypes.POINTER(ctypes.POINTER(_IMMDevice)), "ppEndpoint"),
                    ),
                ]

            enumerator = comtypes.CoCreateInstance(clsid_enumerator, _IMMDeviceEnumerator)
            device = enumerator.GetDefaultAudioEndpoint(0, 1)  # eRender, eMultimedia
            unk = device.Activate(ctypes.byref(iid_meter), 23, None)
            self._meter = unk.QueryInterface(_IAudioMeterInformation)
            self._available = True
        except Exception:
            self._meter = None
            self._available = False
        return self._available

    def get_level(self) -> float | None:
        """Return perceptual speaker output amplitude [0.0, 1.0], or None if unavailable."""
        if not self._ensure_init() or self._meter is None:
            return None
        try:
            return speaker_peak_to_level(float(self._meter.GetPeakValue()))
        except Exception:
            self._available = False
            self._meter = None
            return None

    def close(self) -> None:
        self._meter = None
        self._available = False
        if self._com_owned:
            try:
                import comtypes

                comtypes.CoUninitialize()
            except Exception:
                pass
            self._com_owned = False


GLOBAL_AUDIO_LEVEL = AudioLevelBridge()
