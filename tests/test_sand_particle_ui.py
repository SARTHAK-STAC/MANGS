"""Tests for the pure-black sand-particle UI, physics states, and real audio metering."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import audio_level
import config
import main
from sand_particles import SandParticleCloud
from subtitle_ui import TkSubtitleUI, UIStatus


class TestAudioLevelBridge(unittest.TestCase):
    def test_pcm_mapping_silence_and_speech(self) -> None:
        silence = np.zeros(1024, dtype=np.int16).tobytes()
        self.assertEqual(audio_level.pcm_int16_to_level(silence), 0.0)

        t = np.linspace(0, 1.0, 1024, dtype=np.float32)
        loud = (np.sin(2.0 * np.pi * 440.0 * t) * 18000).astype(np.int16).tobytes()
        quiet = (np.sin(2.0 * np.pi * 440.0 * t) * 120).astype(np.int16).tobytes()
        loud_lvl = audio_level.pcm_int16_to_level(loud)
        quiet_lvl = audio_level.pcm_int16_to_level(quiet)
        self.assertGreater(loud_lvl, 0.7)
        self.assertGreater(loud_lvl, quiet_lvl)
        self.assertLessEqual(loud_lvl, 1.0)

    def test_bridge_speech_active_and_reset(self) -> None:
        bridge = audio_level.AudioLevelBridge()
        bridge.set_mic_threshold(120.0)

        quiet = (np.ones(512, dtype=np.int16) * 20).tobytes()
        bridge.push_mic_pcm(quiet)
        self.assertFalse(bridge.is_speech_active())

        speech = (np.ones(512, dtype=np.int16) * 2500).tobytes()
        bridge.push_mic_pcm(speech)
        self.assertTrue(bridge.is_speech_active())
        self.assertGreater(bridge.get_mic_level(), 0.4)

        bridge.reset()
        self.assertEqual(bridge.get_mic_level(), 0.0)
        self.assertEqual(bridge.get_tts_level(), 0.0)
        self.assertFalse(bridge.is_speech_active())


class TestSandParticleCloud(unittest.TestCase):
    def test_strict_greyscale_pure_black_corners_and_count(self) -> None:
        cloud = SandParticleCloud(count=2200, width=480, height=320, seed=7)
        self.assertEqual(cloud.count, 2200)
        cloud.step(0.03, status="LISTENING", audio_level=0.1)
        img = cloud.render_image()
        self.assertEqual(img.size, (480, 320))
        arr = np.asarray(img)
        # Strictly white/silver/grey: R == G == B everywhere.
        self.assertTrue(np.array_equal(arr[:, :, 0], arr[:, :, 1]))
        self.assertTrue(np.array_equal(arr[:, :, 1], arr[:, :, 2]))
        # Pure black corners (#000000).
        self.assertEqual(tuple(arr[0, 0]), (0, 0, 0))
        self.assertEqual(tuple(arr[-1, -1]), (0, 0, 0))
        # Central cloud must be visibly populated and brighter than edges.
        center_mean = float(arr[110:210, 170:310, 0].mean())
        self.assertGreater(center_mean, 8.0)

    def test_thinking_gathers_denser_than_speaking_with_audio(self) -> None:
        c_think = SandParticleCloud(count=1800, width=400, height=280, seed=42)
        c_speak = SandParticleCloud(count=1800, width=400, height=280, seed=42)
        for _ in range(45):
            c_think.step(0.03, status="THINKING", audio_level=0.0)
            c_speak.step(0.03, status="SPEAKING", audio_level=0.85)

        r_think = float(np.mean(np.sqrt(c_think._x**2 + c_think._y**2 + c_think._z**2)))
        r_speak = float(np.mean(np.sqrt(c_speak._x**2 + c_speak._y**2 + c_speak._z**2)))
        self.assertLess(r_think, r_speak)

    def test_resize_updates_output_dimensions(self) -> None:
        cloud = SandParticleCloud(count=1500, width=400, height=280)
        cloud.resize(560, 380)
        cloud.step(0.02, status="IDLE", audio_level=0.0)
        img = cloud.render_image()
        self.assertEqual(img.size, (560, 380))


class TestParticleSubtitleUI(unittest.TestCase):
    def test_compact_cli_flag(self) -> None:
        args = main.parse_args(["--compact"])
        self.assertEqual(args.mode, "voice")
        self.assertTrue(args.compact)

    def test_ui_renders_resizes_fades_and_transitions_states(self) -> None:
        closed: list[bool] = []
        audio_level.GLOBAL_AUDIO_LEVEL.reset()
        ui = TkSubtitleUI(
            title="ZENO",
            on_close=lambda: closed.append(True),
            fullscreen=False,
            particle_count=1600,
            target_fps=30,
        )
        try:
            ui.set_status(UIStatus.LISTENING)
            ui.set_user_subtitle("Hey Zeno, tell me something interesting.")
            ui._drain_events()
            ui._tick()
            # Simulate incoming real speech amplitude triggering HEARING visually
            audio_level.GLOBAL_AUDIO_LEVEL.set_mic_threshold(100.0)
            loud = (np.ones(512, dtype=np.int16) * 3000).tobytes()
            audio_level.GLOBAL_AUDIO_LEVEL.push_mic_pcm(loud)
            status_vis, mic_lvl = ui._sample_live_audio(10.0)
            self.assertEqual(status_vis, UIStatus.HEARING.value)
            self.assertGreater(mic_lvl, 0.4)

            # Transition to THINKING and SPEAKING with subtitle cross-fade
            ui.set_status(UIStatus.THINKING)
            ui._drain_events()
            ui._tick()

            ui.set_status(UIStatus.SPEAKING)
            ui.set_assistant_subtitle("Sand clouds move in gentle zero-gravity waves.")
            ui._drain_events()
            for _ in range(12):
                ui._update_fades(0.05)
            self.assertEqual(ui._assistant_display, "Sand clouds move in gentle zero-gravity waves.")
            self.assertGreater(ui._assistant_alpha, 0.8)

            # Window resize smoothly resizes particle buffer
            evt = type("ResizeEvt", (), {"width": 760, "height": 520})()
            ui._on_resize(evt)
            buf_w, buf_h = ui._cloud.width, ui._cloud.height
            self.assertEqual(buf_w % 4, 0)
            self.assertEqual(buf_h % 4, 0)
            ui._tick()

            # PhotoImage paste reuse works on same-size consecutive frame
            first_photo = ui._photo
            ui._tick()
            self.assertIs(ui._photo, first_photo)
        finally:
            ui.request_close()
            ui._drain_events()
            audio_level.GLOBAL_AUDIO_LEVEL.reset()

        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
