"""Lightweight, non-blocking Tkinter subtitle overlay for ZENO voice-first mode."""

from __future__ import annotations

import math
import queue
import threading
import time
from enum import Enum
from typing import Any, Callable, Protocol


class UIStatus(str, Enum):
    """User-facing assistant status labels displayed in the subtitle interface."""

    INITIALIZING = "Initializing"
    LISTENING = "Listening"
    HEARING = "Hearing you"
    THINKING = "Thinking"
    SPEAKING = "Speaking"
    ERROR = "Error"


class SubtitleController(Protocol):
    """Thread-safe interface between the voice loop and any subtitle renderer."""

    def set_status(self, status: UIStatus | str, detail: str = "") -> None:
        """Update the displayed status indicator and optional subtle detail."""

    def set_user_subtitle(self, text: str) -> None:
        """Display the user's recognized spoken words."""

    def set_assistant_subtitle(self, text: str, spoken_prefix: str | None = None) -> None:
        """Display ZENO's response text and optional spoken prefix for sync."""

    def set_error(self, message: str) -> None:
        """Show a clear non-blocking microphone or processing error state."""

    def clear_error(self) -> None:
        """Dismiss any active error banner."""

    def clear_subtitles(self) -> None:
        """Clear both user and assistant subtitles."""

    def request_close(self) -> None:
        """Request the UI to close cleanly from a worker thread."""


class NullSubtitleUI:
    """No-op subtitle controller used when GUI subtitles are disabled or unavailable."""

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


_STATUS_COLORS: dict[str, str] = {
    UIStatus.INITIALIZING.value: "#F5B041",  # warm amber
    UIStatus.LISTENING.value: "#4ADE80",     # soft green
    UIStatus.HEARING.value: "#38BDF8",       # sky blue
    UIStatus.THINKING.value: "#A78BFA",      # violet
    UIStatus.SPEAKING.value: "#60A5FA",      # electric blue
    UIStatus.ERROR.value: "#F87171",         # coral red
}

_BG = "#0F172A"           # slate-900
_CARD_BG = "#1E293B"      # slate-800
_BORDER = "#334155"       # slate-700
_TEXT_MAIN = "#F8FAFC"    # slate-50
_TEXT_MUTED = "#94A3B8"   # slate-400
_TEXT_DIM = "#64748B"     # slate-500
_ERR_BG = "#3B1719"
_ERR_TEXT = "#FCA5A5"
_HIGHLIGHT = "#93C5FD"    # blue-300


def is_tkinter_available() -> bool:
    """Return True if tkinter can be imported without error."""
    try:
        import tkinter  # noqa: F401
        return True
    except Exception:
        return False


class TkSubtitleUI:
    """Minimal dark subtitle window with animated status indicator and zero text-input chrome.

    Worker threads only enqueue state updates; the Tkinter main loop drains the queue
    periodically via ``root.after(...)`` so STT, LLM, and TTS never block rendering.
    """

    _POLL_MS = 40
    _BAR_COUNT = 11

    def __init__(
        self,
        *,
        title: str = "ZENO",
        on_close: Callable[[], None] | None = None,
    ) -> None:
        import tkinter as tk

        self._tk = tk
        self._on_close = on_close
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._closed = False
        self._status: str = UIStatus.INITIALIZING.value
        self._detail: str = ""
        self._user_text: str = ""
        self._assistant_text: str = ""
        self._assistant_spoken_prefix: str | None = None
        self._error_text: str = ""
        self._phase: float = 0.0

        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg=_BG)
        self.root.resizable(True, False)
        self.root.attributes("-topmost", True)
        self.root.protocol("WM_DELETE_WINDOW", self._handle_window_close)

        width, height = 680, 210
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        pos_x = max(0, (screen_w - width) // 2)
        pos_y = max(0, screen_h - height - 72)
        self.root.geometry(f"{width}x{height}+{pos_x}+{pos_y}")
        self.root.minsize(480, 190)

        # Outer card frame with subtle border
        card = tk.Frame(
            self.root,
            bg=_CARD_BG,
            highlightbackground=_BORDER,
            highlightthickness=1,
            padx=18,
            pady=14,
        )
        card.pack(fill="both", expand=True, padx=10, pady=10)

        # Header row: status dot + status label + detail + subtle audio bars
        header = tk.Frame(card, bg=_CARD_BG)
        header.pack(fill="x", pady=(0, 8))

        self._dot_canvas = tk.Canvas(
            header,
            width=12,
            height=12,
            bg=_CARD_BG,
            highlightthickness=0,
        )
        self._dot_canvas.pack(side="left", padx=(0, 8))
        self._dot_id = self._dot_canvas.create_oval(
            2, 2, 10, 10, fill=_STATUS_COLORS[self._status], outline=""
        )

        self._status_label = tk.Label(
            header,
            text=self._status,
            fg=_TEXT_MAIN,
            bg=_CARD_BG,
            font=("Segoe UI Semibold", 11),
        )
        self._status_label.pack(side="left")

        self._detail_label = tk.Label(
            header,
            text="",
            fg=_TEXT_DIM,
            bg=_CARD_BG,
            font=("Segoe UI", 9),
        )
        self._detail_label.pack(side="left", padx=(10, 0))

        self._wave_canvas = tk.Canvas(
            header,
            width=116,
            height=28,
            bg=_CARD_BG,
            highlightthickness=0,
        )
        self._wave_canvas.pack(side="right")
        self._bars: list[int] = []
        bar_w = 5
        gap = 5
        for i in range(self._BAR_COUNT):
            x0 = 4 + i * (bar_w + gap)
            bar_id = self._wave_canvas.create_rectangle(
                x0,
                12,
                x0 + bar_w,
                16,
                fill=_STATUS_COLORS[self._status],
                outline="",
            )
            self._bars.append(bar_id)

        # User recognized speech subtitle
        user_row = tk.Frame(card, bg=_CARD_BG)
        user_row.pack(fill="x", pady=(2, 6))

        tk.Label(
            user_row,
            text="YOU",
            fg=_TEXT_DIM,
            bg=_CARD_BG,
            font=("Segoe UI Semibold", 8),
            width=5,
            anchor="w",
        ).pack(side="left", anchor="n", pady=(3, 0))

        self._user_label = tk.Label(
            user_row,
            text="Say \"Hey Zeno\" to begin…",
            fg=_TEXT_MUTED,
            bg=_CARD_BG,
            font=("Segoe UI", 10),
            wraplength=560,
            justify="left",
            anchor="w",
        )
        self._user_label.pack(side="left", fill="x", expand=True)

        # Divider
        tk.Frame(card, bg=_BORDER, height=1).pack(fill="x", pady=(2, 8))

        # Assistant subtitle (using read-only Text widget for smooth spoken-prefix sync)
        assistant_row = tk.Frame(card, bg=_CARD_BG)
        assistant_row.pack(fill="both", expand=True)

        tk.Label(
            assistant_row,
            text=title,
            fg=_TEXT_DIM,
            bg=_CARD_BG,
            font=("Segoe UI Semibold", 8),
            width=5,
            anchor="w",
        ).pack(side="left", anchor="n", pady=(4, 0))

        self._assistant_text_widget = tk.Text(
            assistant_row,
            height=3,
            bg=_CARD_BG,
            fg=_TEXT_MAIN,
            font=("Segoe UI", 12),
            wrap="word",
            bd=0,
            highlightthickness=0,
            cursor="arrow",
            state="disabled",
        )
        self._assistant_text_widget.pack(side="left", fill="both", expand=True)
        self._assistant_text_widget.tag_configure("spoken", foreground=_HIGHLIGHT)
        self._assistant_text_widget.tag_configure("pending", foreground=_TEXT_MAIN)

        # Error banner (hidden unless an error is active)
        self._error_frame = tk.Frame(card, bg=_ERR_BG, padx=10, pady=5)
        self._error_label = tk.Label(
            self._error_frame,
            text="",
            fg=_ERR_TEXT,
            bg=_ERR_BG,
            font=("Segoe UI", 9),
            wraplength=600,
            justify="left",
            anchor="w",
        )
        self._error_label.pack(fill="x")

        self.root.after(self._POLL_MS, self._tick)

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

    # --- Main-thread internals ---

    def _handle_window_close(self) -> None:
        self._closed = True
        if self._on_close is not None:
            try:
                self._on_close()
            except Exception:
                pass
        try:
            self.root.destroy()
        except Exception:
            pass

    def _apply_assistant_text(self) -> None:
        widget = self._assistant_text_widget
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        full = self._assistant_text
        prefix = self._assistant_spoken_prefix
        if full:
            if prefix and full.startswith(prefix) and len(prefix) < len(full):
                widget.insert("end", prefix, "spoken")
                widget.insert("end", full[len(prefix):], "pending")
            elif prefix and full.startswith(prefix):
                widget.insert("end", full, "spoken")
            else:
                widget.insert("end", full, "pending")
        widget.configure(state="disabled")

    def _drain_events(self) -> bool:
        """Process queued state updates. Returns False if window should close."""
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
                color = _STATUS_COLORS.get(self._status, _TEXT_MUTED)
                self._status_label.configure(text=self._status)
                self._detail_label.configure(text=self._detail)
                self._dot_canvas.itemconfigure(self._dot_id, fill=color)
            elif kind == "user":
                self._user_text = payload
                display = self._user_text or "Say \"Hey Zeno\" to begin…"
                self._user_label.configure(
                    text=display,
                    fg=_TEXT_MAIN if self._user_text else _TEXT_MUTED,
                )
            elif kind == "assistant":
                full_text, spoken_prefix = payload
                self._assistant_text = full_text
                self._assistant_spoken_prefix = spoken_prefix
                self._apply_assistant_text()
            elif kind == "error":
                self._error_text = payload
                if self._error_text:
                    self._error_label.configure(text=self._error_text)
                    self._error_frame.pack(fill="x", pady=(8, 0))
                else:
                    self._error_frame.pack_forget()
            elif kind == "clear":
                self._user_text = ""
                self._assistant_text = ""
                self._assistant_spoken_prefix = None
                self._user_label.configure(text="Say \"Hey Zeno\" to begin…", fg=_TEXT_MUTED)
                self._apply_assistant_text()
        return True

    def _animate_bars(self) -> None:
        self._phase += 0.24
        color = _STATUS_COLORS.get(self._status, _TEXT_MUTED)
        center_y = 14.0
        for idx, bar_id in enumerate(self._bars):
            spread = 1.0 - abs(idx - (self._BAR_COUNT - 1) / 2.0) / ((self._BAR_COUNT - 1) / 2.0 + 0.5)
            wave = (math.sin(self._phase + idx * 0.65) + 1.0) * 0.5
            if self._status == UIStatus.SPEAKING.value:
                half_h = 3.0 + (9.5 * wave * (0.45 + 0.55 * spread))
            elif self._status == UIStatus.HEARING.value:
                half_h = 3.0 + (8.0 * wave * (0.5 + 0.5 * spread))
            elif self._status == UIStatus.LISTENING.value:
                breath = (math.sin(self._phase * 0.55 + idx * 0.4) + 1.0) * 0.5
                half_h = 2.0 + (4.2 * breath * (0.4 + 0.6 * spread))
            elif self._status == UIStatus.THINKING.value:
                pulse = (math.sin(self._phase * 1.15 - idx * 0.55) + 1.0) * 0.5
                half_h = 2.0 + (5.5 * (pulse ** 2))
            elif self._status == UIStatus.INITIALIZING.value:
                pulse = (math.sin(self._phase * 0.7 - idx * 0.45) + 1.0) * 0.5
                half_h = 2.0 + (3.2 * pulse)
            else:
                half_h = 1.6

            coords = self._wave_canvas.coords(bar_id)
            if len(coords) == 4:
                self._wave_canvas.coords(
                    bar_id,
                    coords[0],
                    center_y - half_h,
                    coords[2],
                    center_y + half_h,
                )
            self._wave_canvas.itemconfigure(bar_id, fill=color)

    def _tick(self) -> None:
        if self._closed:
            return
        if not self._drain_events():
            return
        self._animate_bars()
        if not self._closed:
            self.root.after(self._POLL_MS, self._tick)


def create_subtitle_ui(
    *,
    enabled: bool = True,
    title: str = "ZENO",
    on_close: Callable[[], None] | None = None,
) -> SubtitleController:
    """Create a TkSubtitleUI when available and enabled, otherwise return NullSubtitleUI."""
    if not enabled or not is_tkinter_available():
        return NullSubtitleUI()
    try:
        return TkSubtitleUI(title=title, on_close=on_close)
    except Exception:
        return NullSubtitleUI()


def run_with_subtitle_ui(
    worker: Callable[[SubtitleController, threading.Event], int],
    *,
    title: str = "ZENO",
    enabled: bool = True,
) -> int:
    """Run ``worker(ui, stop_event)`` alongside the Tkinter subtitle overlay on the main thread.

    Falls back to synchronous execution with ``NullSubtitleUI`` if Tk cannot initialize.
    """
    stop_event = threading.Event()
    result_holder: dict[str, int] = {"rc": 0}
    ui = create_subtitle_ui(enabled=enabled, title=title, on_close=stop_event.set)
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
