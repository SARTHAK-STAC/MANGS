"""Unit tests for ZENO Vision Phase 1 webcam module (mocked OpenCV)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import vision
from vision import camera as cam_mod


class TestVisionCamera(unittest.TestCase):
    def test_invalid_negative_camera_index(self) -> None:
        with self.assertRaises(cam_mod.CameraError):
            cam_mod.WebcamCamera(camera_index=-1)

    def test_unavailable_or_occupied_camera_raises_and_releases(self) -> None:
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = False
        with patch.object(cam_mod, "_open_capture", return_value=fake_cap):
            cam = cam_mod.WebcamCamera(camera_index=0)
            with self.assertRaises(cam_mod.CameraError) as ctx:
                cam.open()
            self.assertIn("Could not open camera index 0", str(ctx.exception))
            fake_cap.release.assert_called_once()
            self.assertFalse(cam.is_open())

    def test_permission_denied_raises_clear_error(self) -> None:
        with patch.object(cam_mod, "_open_capture", side_effect=PermissionError("denied")):
            cam = cam_mod.WebcamCamera(camera_index=0)
            with self.assertRaises(cam_mod.CameraError) as ctx:
                cam.open()
            self.assertIn("Permission denied", str(ctx.exception))

    def test_invalid_frame_raises_and_releases_on_open(self) -> None:
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (False, None)
        with patch.object(cam_mod, "_open_capture", return_value=fake_cap):
            cam = cam_mod.WebcamCamera(camera_index=1)
            with self.assertRaises(cam_mod.CameraError) as ctx:
                cam.open()
            self.assertIn("invalid or empty frame", str(ctx.exception))
            fake_cap.release.assert_called_once()

    def test_valid_frames_dimensions_fps_and_q_quit_cleanup(self) -> None:
        frame_img = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (True, frame_img)

        fake_cv2 = MagicMock()
        fake_cv2.WINDOW_NORMAL = 0
        fake_cv2.WND_PROP_VISIBLE = 4
        fake_cv2.FONT_HERSHEY_SIMPLEX = 0
        fake_cv2.LINE_AA = 16
        fake_cv2.waitKey.return_value = ord("q")
        fake_cv2.getWindowProperty.return_value = 1.0

        with patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", return_value=fake_cap
        ):
            rc = cam_mod.run_webcam_preview(camera_index=2)

        self.assertEqual(rc, 0)
        fake_cv2.imshow.assert_called_once()
        fake_cv2.putText.assert_called_once()
        hud_text = fake_cv2.putText.call_args[0][1]
        self.assertIn("Cam 2: LIVE", hud_text)
        self.assertIn("640x480", hud_text)
        self.assertIn("FPS:", hud_text)
        fake_cap.release.assert_called_once()
        fake_cv2.destroyAllWindows.assert_called_once()

    def test_ctrl_c_releases_camera_and_destroys_windows(self) -> None:
        frame_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (True, frame_img)

        fake_cv2 = MagicMock()
        fake_cv2.waitKey.side_effect = [KeyboardInterrupt(), -1]

        with patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", return_value=fake_cap
        ):
            rc = cam_mod.run_webcam_preview(camera_index=0)

        self.assertEqual(rc, 0)
        fake_cap.release.assert_called_once()
        fake_cv2.destroyAllWindows.assert_called_once()

    def test_vision_import_does_not_open_camera(self) -> None:
        self.assertTrue(hasattr(vision, "WebcamCamera"))
        self.assertTrue(hasattr(vision, "run_webcam_preview"))

    def test_invalid_resolution_values_raise(self) -> None:
        for bad_w, bad_h in ((0, 1080), (-1920, 1080), (True, 1080), ("1920", 1080), (1920, 0), (1920, -1), (1920, 1080.5)):
            with self.assertRaises(cam_mod.CameraError):
                cam_mod.WebcamCamera(camera_index=0, width=bad_w, height=bad_h)  # type: ignore[arg-type]

    def test_resolution_applied_before_first_read_and_actual_dimensions_reported(self) -> None:
        # Simulate requesting 1920x1080 while camera actually delivers 1280x720.
        actual_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        call_order: list[str] = []

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True

        def record_set(prop, val):
            call_order.append(f"set:{prop}={val}")
            return True

        def record_read():
            call_order.append("read")
            return True, actual_img

        fake_cap.set.side_effect = record_set
        fake_cap.read.side_effect = record_read

        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4

        with patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", return_value=fake_cap
        ):
            cam = cam_mod.WebcamCamera(camera_index=0, width=1920, height=1080)
            cam.open()
            try:
                self.assertEqual(cam.requested_width, 1920)
                self.assertEqual(cam.requested_height, 1080)
                # Actual dimensions reflect captured frame, NOT requested 1920x1080
                self.assertEqual(cam.width, 1280)
                self.assertEqual(cam.height, 720)
                self.assertEqual(call_order, ["set:3=1920", "set:4=1080", "read"])
            finally:
                cam.release()

    def test_resolution_set_failure_falls_back_to_native_and_releases_on_total_failure(self) -> None:
        native_img = np.zeros((480, 640, 3), dtype=np.uint8)

        # Case 1: driver rejects cap.set() -> falls back to native resolution capture cleanly
        bad_cap = MagicMock()
        bad_cap.isOpened.return_value = True
        bad_cap.set.side_effect = RuntimeError("driver rejected prop")

        native_cap = MagicMock()
        native_cap.isOpened.return_value = True
        native_cap.read.return_value = (True, native_img)

        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4

        with patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", side_effect=[bad_cap, native_cap]
        ):
            cam = cam_mod.WebcamCamera(camera_index=0, width=1280, height=720)
            cam.open()
            try:
                self.assertEqual((cam.width, cam.height), (640, 480))
                bad_cap.release.assert_called_once()
            finally:
                cam.release()
                native_cap.release.assert_called_once()

        # Case 2: both requested resolution and fallback native open fail -> raises and releases
        bad_cap2 = MagicMock()
        bad_cap2.isOpened.return_value = True
        bad_cap2.set.side_effect = RuntimeError("driver rejected prop")
        failed_fallback = MagicMock()
        failed_fallback.isOpened.return_value = False

        with patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", side_effect=[bad_cap2, failed_fallback]
        ):
            cam2 = cam_mod.WebcamCamera(camera_index=0, width=1280, height=720)
            with self.assertRaises(cam_mod.CameraError):
                cam2.open()
            bad_cap2.release.assert_called_once()
            failed_fallback.release.assert_called_once()
            self.assertIsNone(cam2.initial_frame)

    def test_initial_frame_captured_once_compatible_with_subsequent_reads_and_cleared_on_release(self) -> None:
        first_img = np.full((720, 1280, 3), 11, dtype=np.uint8)
        second_img = np.full((720, 1280, 3), 22, dtype=np.uint8)
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.side_effect = [(True, first_img), (True, second_img)]

        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4

        with patch.object(cam_mod, "cv2", fake_cv2), patch.object(
            cam_mod, "_open_capture", return_value=fake_cap
        ):
            cam = cam_mod.WebcamCamera(camera_index=0, width=1280, height=720)
            self.assertIsNone(cam.initial_frame)
            cam.open()
            self.assertIsNotNone(cam.initial_frame)
            self.assertIs(cam.initial_frame.image, first_img)
            self.assertEqual(cam.initial_frame.frame_number, 1)
            self.assertEqual(fake_cap.read.call_count, 1)

            # Existing callers calling read_frame() still receive subsequent live frames
            next_frame = cam.read_frame()
            self.assertIs(next_frame.image, second_img)
            self.assertEqual(next_frame.frame_number, 2)
            self.assertEqual(fake_cap.read.call_count, 2)

            cam.release()
            self.assertIsNone(cam.initial_frame)
            fake_cap.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
