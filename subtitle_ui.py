"""Minimal pure-black animated sand-particle voice assistant interface for ZENO."""

from __future__ import annotations

import queue
import threading
import time
from enum import Enum
from typing import Any, Callable, Protocol

from audio_level import GLOBAL_AUDIO_LEVEL, SpeakerPeakMeter


class UIStatus(str, Enum):
    """User-facing assistant status labels displayed in the particle interface."""

    INITIALIZING = "Initializing"
    IDLE = "Idle"
    LISTENING = "Listening"
    HEARING = "Hearing you"
    THINKING = "Thinking"
    SPEAKING = "Speaking"
    ERROR = "Error"


class SubtitleController(Protocol):
    """Thread-safe interface between the voice loop and any subtitle renderer."""

    def set_status(self, status: UIStatus | str, detail: str = "") -> None:
        """Update the displayed status label and optional subtle detail."""

    def set_user_subtitle(self, text: str) -> None:
        """Display the user's recognized spoken words."""

    def set_assistant_subtitle(self, text: str, spoken_prefix: str | None = None) -> None:
        """Display ZENO's response text and optional spoken prefix for sync."""

    def set_error(self, message: str) -> None:
        """Show a clear non-blocking microphone or processing error state."""

    def clear_error(self) -> None:
        """Dismiss any active error message."""

    def clear_subtitles(self) -> None:
        """Fade out and clear both user and assistant subtitles."""

    def request_close(self) -> None:
        """Request the UI to close cleanly from a worker thread."""


class NullSubtitleUI:
    """No-op subtitle controller used when GUI is disabled or unavailable."""

    def set_status(self, status: UIStatus | str, detail: str = "") -> None:
        pass

    def set_user_subtitle(self, text: str) -> None:
        pass

    def set_assistant_subtitle(self, text: str, spoken_prefix: str | None = None) -> None:
        pass

    def set_error(self, message: str) -> None:
        pass

    def clear_error(self) -> None:
        pass

    def clear_subtitles(self) -> None:
        pass

    def request_close(self) -> None:
        pass


# Strictly pure black, white, silver, and shades of grey — no hues.
_BG = "#000000"
_BRAND_COLOR = "#7E7E7E"
_STATUS_COLOR = "#8C8C8C"
_ERROR_COLOR = "#B8B8B8"


def _gray_hex(level: float) -> str:
    v = max(0, min(255, int(round(level))))
    return f"#{v:02x}{v:02x}{v:02x}"


def _format_status_label(status: str) -> str:
    lowered = status.strip().lower()
    if "hear" in lowered:
        return "HEARING"
    if "listen" in lowered:
        return "LISTENING"
    if "think" in lowered:
        return "THINKING"
    if "speak" in lowered:
        return "SPEAKING"
    if "init" in lowered:
        return "INITIALIZING"
    if "error" in lowered:
        return "ERROR"
    if "idle" in lowered:
        return "IDLE"
    return status.strip().upper() or "IDLE"


def is_tkinter_available() -> bool:
    """Return True if tkinter, Pillow, and NumPy can be imported for the particle UI."""
    try:
        import numpy  # noqa: F401
        import tkinter  # noqa: F401
        from PIL import ImageTk  # noqa: F401

        return True
    except Exception:
        return False


class TkSubtitleUI:
    """Pure-black fullscreen desktop UI featuring a live sand-particle cloud and subtitles.

    Worker threads only enqueue state updates; the Tk main thread renders both the
    vectorized NumPy sand simulation and fading subtitles without blocking AI, STT, or TTS.
    """

    def __init__(
        self,
        *,
        title: str = "ZENO",
        on_close: Callable[[], None] | None = None,
        fullscreen: bool = True,
        particle_count: int = 2600,
        target_fps: int = 33,
    ) -> None:
        import tkinter as tk
        from PIL import ImageTk

        from sand_particles import SandParticleCloud

        self._tk = tk
        self._ImageTk = ImageTk
        self._on_close = on_close
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._closed = False
        self._fullscreen = bool(fullscreen)
        self._frame_ms = max(16, int(round(1000.0 / max(15, min(60, int(target_fps))))))
        self._title = title

        # Assistant logical state + live visual state
        self._status: str = UIStatus.INITIALIZING.value
        self._detail: str = ""
        self._error_text: str = ""
        self._last_frame_t: float = time.perf_counter()

        # Subtitle cross-fade state (0.0 -> invisible, 1.0 -> full brightness)
        self._user_target: str = ""
        self._user_display: str = ""
        self._user_alpha: float = 0.0
        self._user_fading_out: bool = False

        self._assistant_target: str = ""
        self._assistant_display: str = ""
        self._assistant_spoken_prefix: str | None = None
        self._assistant_alpha: float = 0.0
        self._assistant_fading_out: bool = False

        # Audio metering (real hardware inputs only — zero random synthesis)
        self._speaker_meter = SpeakerPeakMeter()
        self._live_audio_level: float = 0.0
        self._hearing_hold_until: float = 0.0

        # Window setup: pure black seamless canvas
        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg=_BG)
        self.root.protocol("WM_DELETE_WINDOW", self._handle_window_close)

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        compact_w = min(920, max(640, int(screen_w * 0.62)))
        compact_h = min(640, max(480, int(screen_h * 0.68)))
        pos_x = max(0, (screen_w - compact_w) // 2)
        pos_y = max(0, (screen_h - compact_h) // 2)
        self.root.geometry(f"{compact_w}x{compact_h}+{pos_x}+{pos_y}")
        self.root.minsize(520, 400)
        if self._fullscreen:
            self.root.attributes("-fullscreen", True)

        # Keyboard & mouse shortcuts for compact / fullscreen toggle
        self.root.bind("<F11>", self._toggle_fullscreen)
        self.root.bind("<Escape>", self._exit_fullscreen_or_ignore)
        self.root.bind("<Double-Button-1>", self._toggle_fullscreen)

        # Single full-window pure-black Canvas hosting everything smoothly
        self._canvas = tk.Canvas(
            self.root,
            bg=_BG,
            highlightthickness=0,
            bd=0,
        )
        self._canvas.pack(fill="both", expand=True)
        self._canvas.bind("<Configure>", self._on_resize)

        # Initialize particle simulation sized nicely to initial window
        init_w = screen_w if self._fullscreen else compact_w
        init_h = screen_h if self._fullscreen else compact_h
        self._win_w = max(520, int(init_w))
        self._win_h = max(400, int(init_h))
        buf_w, buf_h = self._particle_buffer_size(self._win_w, self._win_h)
        self._cloud = SandParticleCloud(count=particle_count, width=buf_w, height=buf_h)
        self._photo = None

        # Canvas items: centered particle image, minimal brand, status, subtitles, error
        self._particle_item = self._canvas.create_image(
            self._win_w // 2,
            int(self._win_h * 0.44),
            anchor="center",
        )
        self._brand_item = self._canvas.create_text(
            32,
            26,
            text="  ".join(title.upper()),
            fill=_BRAND_COLOR,
            font=("Segoe UI", 10),
            anchor="nw",
        )
        self._status_item = self._canvas.create_text(
            self._win_w // 2,
            int(self._win_h * 0.72),
            text=_format_status_label(self._status),
            fill=_STATUS_COLOR,
            font=("Segoe UI", 9),
            anchor="center",
        )
        self._user_item = self._canvas.create_text(
            self._win_w // 2,
            int(self._win_h * 0.785),
            text="",
            fill=_BG,
            font=("Segoe UI", 11),
            width=int(self._win_w * 0.68),
            justify="center",
            anchor="n",
        )
        self._assistant_item = self._canvas.create_text(
            self._win_w // 2,
            int(self._win_h * 0.845),
            text="",
            fill=_BG,
            font=("Segoe UI", 14),
            width=int(self._win_w * 0.72),
            justify="center",
            anchor="n",
        )
        self._error_item = self._canvas.create_text(
            self._win_w // 2,
            self._win_h - 26,
            text="",
            fill=_ERROR_COLOR,
            font=("Segoe UI", 9),
            width=int(self._win_w * 0.76),
            justify="center",
            anchor="s",
        )

        # Compact hint tucked delicately in top-right corner
        self._hint_item = self._canvas.create_text(
            self._win_w - 30,
            26,
            text="F11",
            fill="#343434",
            font=("Segoe UI", 8),
            anchor="ne",
        )

        self._layout_items()
        self.root.after(self._frame_ms, self._tick)

    # --- Thread-safe public API ---

    def set_status(self, status: UIStatus | str, detail: str = "") -> None:
        label = status.value if isinstance(status, UIStatus) else str(status)
        self._events.put(("status", (label, detail)))

    def set_user_subtitle(self, text: str) -> None:
        self._events.put(("user", text.strip()))

    def set_assistant_subtitle(self, text: str, spoken_prefix: str | None = None) -> None:
        self._events.put(("assistant", (text.strip(), spoken_prefix)))

    def set_error(self, message: str) -> None:
        self._events.put(("error", message.strip()))

    def clear_error(self) -> None:
        self._events.put(("error", ""))

    def clear_subtitles(self) -> None:
        self._events.put(("clear", None))

    def request_close(self) -> None:
        self._events.put(("close", None))

    def run(self) -> None:
        """Start the Tkinter event loop on the main thread."""
        try:
            self.root.mainloop()
        finally:
            self._closed = True
            self._speaker_meter.close()

    # --- Layout & window management ---

    def _particle_buffer_size(self, win_w: int, win_h: int) -> tuple[int, int]:
        # Scale proportionally while capping raster size so Intel iGPUs stay effortlessly smooth.
        w = max(320, min(780, int(win_w * 0.62)))
        h = max(220, min(520, int(win_h * 0.56)))
        # Keep dimensions divisible by 4 for the fast glow downsample pass.
        w -= w % 4
        h -= h % 4
        return max(320, w), max(220, h)

    def _layout_items(self) -> None:
        w, h = self._win_w, self._win_h
        cx = w // 2
        self._canvas.coords(self._particle_item, cx, int(h * 0.42))
        self._canvas.coords(self._brand_item, 28, 22)
        self._canvas.coords(self._hint_item, w - 26, 22)
        self._canvas.coords(self._status_item, cx, int(h * 0.725))
        self._canvas.coords(self._user_item, cx, int(h * 0.77))
        self._canvas.coords(self._assistant_item, cx, int(h * 0.825))
        self._canvas.coords(self._error_item, cx, h - 22)
        self._canvas.itemconfigure(self._user_item, width=max(320, int(w * 0.68)))
        self._canvas.itemconfigure(self._assistant_item, width=max(340, int(w * 0.72)))
        self._canvas.itemconfigure(self._error_item, width=max(340, int(w * 0.76)))

    def _on_resize(self, event) -> None:
        w = max(320, int(getattr(event, "width", self._win_w)))
        h = max(260, int(getattr(event, "height", self._win_h)))
        if w == self._win_w and h == self._win_h:
            return
        self._win_w = w
        self._win_h = h
        buf_w, buf_h = self._particle_buffer_size(w, h)
        self._cloud.resize(buf_w, buf_h)
        self._layout_items()

    def _toggle_fullscreen(self, _event=None) -> None:
        self._fullscreen = not self._fullscreen
        try:
            self.root.attributes("-fullscreen", self._fullscreen)
        except Exception:
            pass

    def _exit_fullscreen_or_ignore(self, _event=None) -> None:
        if self._fullscreen:
            self._fullscreen = False
            try:
                self.root.attributes("-fullscreen", False)
            except Exception:
                pass

    def _handle_window_close(self) -> None:
        self._closed = True
        self._speaker_meter.close()
        if self._on_close is not None:
            try:
                self._on_close()
            except Exception:
                pass
        try:
            self.root.destroy()
        except Exception:
            pass

    # --- State & subtitle fading ---

    def _drain_events(self) -> bool:
        while True:
            try:
                kind, payload = self._events.get_nowait()
            except queue.Empty:
                break

            if kind == "close":
                self._handle_window_close()
                return False
            if kind == "status":
                status_text, detail = payload
                self._status = status_text
                self._detail = detail
            elif kind == "user":
                if payload != self._user_target:
                    self._user_target = payload
                    if not self._user_display:
                        self._user_display = payload
                        self._user_fading_out = False
                    else:
                        self._user_fading_out = True
            elif kind == "assistant":
                full_text, spoken_prefix = payload
                self._assistant_spoken_prefix = spoken_prefix
                if full_text != self._assistant_target:
                    self._assistant_target = full_text
                    if not self._assistant_display:
                        self._assistant_display = full_text
                        self._assistant_fading_out = False
                    else:
                        self._assistant_fading_out = True
            elif kind == "error":
                self._error_text = payload
            elif kind == "clear":
                self._user_target = ""
                self._assistant_target = ""
                self._assistant_spoken_prefix = None
                self._user_fading_out = bool(self._user_display)
                self._assistant_fading_out = bool(self._assistant_display)
        return True

    def _update_fades(self, dt: float) -> None:
        fade_in_speed = 3.8
        fade_out_speed = 5.4

        # User subtitle cross-fade
        if self._user_fading_out:
            self._user_alpha = max(0.0, self._user_alpha - fade_out_speed * dt)
            if self._user_alpha <= 0.01:
                self._user_display = self._user_target
                self._user_fading_out = False
        elif self._user_display:
            self._user_alpha = min(1.0, self._user_alpha + fade_in_speed * dt)
        else:
            self._user_alpha = 0.0

        # Assistant subtitle cross-fade
        if self._assistant_fading_out:
            self._assistant_alpha = max(0.0, self._assistant_alpha - fade_out_speed * dt)
            if self._assistant_alpha <= 0.01:
                self._assistant_display = self._assistant_target
                self._assistant_fading_out = False
        elif self._assistant_display:
            self._assistant_alpha = min(1.0, self._assistant_alpha + fade_in_speed * dt)
        else:
            self._assistant_alpha = 0.0

        # Dim user subtitle gently when ZENO is thinking/speaking so focus stays on response
        user_peak = 165.0 if self._status in (UIStatus.LISTENING.value, UIStatus.HEARING.value) else 108.0
        assistant_peak = 236.0 if self._status == UIStatus.SPEAKING.value else 198.0

        self._canvas.itemconfigure(
            self._user_item,
            text=self._user_display,
            fill=_gray_hex(self._user_alpha * user_peak),
        )
        self._canvas.itemconfigure(
            self._assistant_item,
            text=self._assistant_display,
            fill=_gray_hex(self._assistant_alpha * assistant_peak),
        )
        self._canvas.itemconfigure(
            self._error_item,
            text=self._error_text,
            fill=_ERROR_COLOR if self._error_text else _BG,
        )

    def _sample_live_audio(self, now: float) -> tuple[str, float]:
        """Read actual microphone or speaker amplitude (no simulated random values)."""
        base = self._status
        lowered = base.lower()
        if "speak" in lowered:
            peak = self._speaker_meter.get_level()
            level = peak if peak is not None else GLOBAL_AUDIO_LEVEL.get_tts_level()
            if peak is not None:
                GLOBAL_AUDIO_LEVEL.set_tts_level(level)
            return UIStatus.SPEAKING.value, level

        if "listen" in lowered or "hear" in lowered:
            mic_level = GLOBAL_AUDIO_LEVEL.get_mic_level()
            if GLOBAL_AUDIO_LEVEL.is_speech_active():
                self._hearing_hold_until = now + 0.45
            if "hear" in lowered or now < self._hearing_hold_until:
                return UIStatus.HEARING.value, mic_level
            return UIStatus.LISTENING.value, mic_level

        return base, 0.0

    def _tick(self) -> None:
        if self._closed:
            return
        if not self._drain_events():
            return

        now = time.perf_counter()
        dt = max(0.008, min(0.05, now - self._last_frame_t))
        self._last_frame_t = now

        visual_status, audio_level = self._sample_live_audio(now)
        self._live_audio_level = audio_level

        # Update minimal status label (subtle tracked uppercase greyscale text)
        status_label = _format_status_label(visual_status)
        if self._detail and visual_status == UIStatus.ERROR.value:
            status_label = f"{status_label}  ·  {self._detail.upper()}"
        self._canvas.itemconfigure(self._status_item, text=status_label)

        # Advance and blit vectorized sand particle simulation (reuse PhotoImage when same size)
        self._cloud.step(dt, status=visual_status, audio_level=audio_level)
        img = self._cloud.render_image()
        if (
            self._photo is not None
            and self._photo.width() == img.width
            and self._photo.height() == img.height
        ):
            self._photo.paste(img)
        else:
            self._photo = self._ImageTk.PhotoImage(image=img)
            self._canvas.itemconfigure(self._particle_item, image=self._photo)

        # Update cross-fading minimal subtitles
        self._update_fades(dt)

        if not self._closed:
            self.root.after(self._frame_ms, self._tick)


def create_subtitle_ui(
    *,
    enabled: bool = True,
    title: str = "ZENO",
    on_close: Callable[[], None] | None = None,
    fullscreen: bool = True,
    particle_count: int = 2200,
    target_fps: int = 33,
) -> SubtitleController:
    """Create a TkSubtitleUI when available and enabled, otherwise return NullSubtitleUI."""
    if not enabled or not is_tkinter_available():
        return NullSubtitleUI()
    try:
        return TkSubtitleUI(
            title=title,
            on_close=on_close,
            fullscreen=fullscreen,
            particle_count=particle_count,
            target_fps=target_fps,
        )
    except Exception:
        return NullSubtitleUI()


def run_with_subtitle_ui(
    worker: Callable[[SubtitleController, threading.Event], int],
    *,
    title: str = "ZENO",
    enabled: bool = True,
    fullscreen: bool = True,
    particle_count: int = 2200,
    target_fps: int = 33,
) -> int:
    """Run ``worker(ui, stop_event)`` alongside the pure-black particle UI on the main thread.

    Falls back to synchronous execution with ``NullSubtitleUI`` if Tk/Pillow cannot initialize.
    """
    stop_event = threading.Event()
    result_holder: dict[str, int] = {"rc": 0}
    ui = create_subtitle_ui(
        enabled=enabled,
        title=title,
        on_close=stop_event.set,
        fullscreen=fullscreen,
        particle_count=particle_count,
        target_fps=target_fps,
    )
    if not isinstance(ui, TkSubtitleUI):
        return worker(ui, stop_event)

    def _runner() -> None:
        try:
            result_holder["rc"] = worker(ui, stop_event)
        except KeyboardInterrupt:
            stop_event.set()
            result_holder["rc"] = 0
        except Exception:
            result_holder["rc"] = 1
        finally:
            time.sleep(0.05)
            ui.request_close()

    thread = threading.Thread(target=_runner, name="zeno-voice-worker", daemon=True)
    thread.start()
    try:
        ui.run()
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        stop_event.set()
        thread.join(timeout=2.0)
    return result_holder["rc"]
