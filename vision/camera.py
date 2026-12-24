"""Laptop webcam capture and live OpenCV preview for ZENO Vision (Phase 1)."""

from __future__ import annotations

import platform
import threading
import time
from dataclasses import dataclass

try:
    import cv2
except ImportError:  # pragma: no cover - handled gracefully at runtime
    cv2 = None  # type: ignore[assignment]


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened, read, or accessed."""


@dataclass(frozen=True)
class CameraFrame:
    """Container for a validated webcam frame and capture metadata."""

    image: object
    width: int
    height: int
    fps: float
    frame_number: int
    capture_ms: float = 0.0


def _require_cv2():
    """Return the cv2 module or raise a clear CameraError if opencv-python is missing."""
    if cv2 is None:
        raise CameraError(
            "opencv-python is not installed. Run: pip install -r requirements.txt"
        )
    return cv2


_CAMERA_LOCKS_GUARD = threading.Lock()
_CAMERA_LOCKS: dict[int, threading.Lock] = {}


def _get_camera_device_lock(camera_index: int) -> threading.Lock:
    """Return a per-index lock preventing concurrent opens of the same camera device."""
    with _CAMERA_LOCKS_GUARD:
        lock = _CAMERA_LOCKS.get(camera_index)
        if lock is None:
            lock = threading.Lock()
            _CAMERA_LOCKS[camera_index] = lock
        return lock


def _validate_dimension(value: int | None, label: str) -> int | None:
    """Validate an optional positive integer capture dimension."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CameraError(f"Invalid capture {label} {value!r}: must be a positive integer.")
    return value


def _open_capture(camera_index: int):
    """Open cv2.VideoCapture using a Windows-friendly backend with safe fallback."""
    mod = _require_cv2()
    is_windows = platform.system().lower() == "windows"

    if is_windows and hasattr(mod, "CAP_DSHOW"):
        cap = mod.VideoCapture(camera_index, mod.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            return cap
        if cap is not None:
            cap.release()

    return mod.VideoCapture(camera_index)


def probe_cameras(max_index: int = 5) -> list[int]:
    """Return a list of camera indices that can be opened right now."""
    mod = _require_cv2()
    available: list[int] = []
    for idx in range(max_index):
        cap = mod.VideoCapture(idx)
        try:
            if cap is not None and cap.isOpened():
                available.append(idx)
        finally:
            if cap is not None:
                cap.release()
    return available


class WebcamCamera:
    """Manages an OpenCV VideoCapture lifecycle with frame validation and FPS tracking."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int | None = None,
        height: int | None = None,
        max_consecutive_failures: int = 10,
    ) -> None:
        if isinstance(camera_index, bool) or not isinstance(camera_index, int) or camera_index < 0:
            raise CameraError(f"Invalid camera index {camera_index}: must be >= 0.")
        self.camera_index = camera_index
        self.requested_width = _validate_dimension(width, "width")
        self.requested_height = _validate_dimension(height, "height")
        self.max_consecutive_failures = max(1, max_consecutive_failures)
        self._cap = None
        self._frame_count = 0
        self._last_frame_time: float | None = None
        self._fps = 0.0
        self._width = 0
        self._height = 0
        self._initial_frame: CameraFrame | None = None
        self._instance_lock = threading.RLock()
        self._device_lock = _get_camera_device_lock(self.camera_index)
        self._holds_device_lock = False

    @property
    def width(self) -> int:
        """Actual width of the most recently captured valid frame."""
        return self._width

    @property
    def height(self) -> int:
        """Actual height of the most recently captured valid frame."""
        return self._height

    @property
    def fps(self) -> float:
        """Smoothed measured capture FPS (computed from real frame intervals)."""
        return self._fps

    @property
    def initial_frame(self) -> CameraFrame | None:
        """First validated frame captured during open(), if still available."""
        with self._instance_lock:
            return self._initial_frame

    def is_open(self) -> bool:
        """Return True if the underlying OpenCV capture object is open."""
        with self._instance_lock:
            return self._cap is not None and bool(self._cap.isOpened())

    def _release_capture_handle(self) -> None:
        """Close the OpenCV capture handle without releasing the device index lock."""
        self._initial_frame = None
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def _apply_requested_resolution(self, cap) -> None:
        """Apply requested capture width and height before initial frame read."""
        mod = _require_cv2()
        if self.requested_width is not None:
            cap.set(mod.CAP_PROP_FRAME_WIDTH, self.requested_width)
        if self.requested_height is not None:
            cap.set(mod.CAP_PROP_FRAME_HEIGHT, self.requested_height)

    def open(self) -> None:
        """Open the configured webcam, apply resolution, and verify an initial frame."""
        _require_cv2()
        with self._instance_lock:
            if self.is_open():
                return

            if not self._holds_device_lock:
                self._device_lock.acquire()
                self._holds_device_lock = True

            try:
                try:
                    cap = _open_capture(self.camera_index)
                except PermissionError as exc:
                    raise CameraError(
                        f"Permission denied accessing camera index {self.camera_index}. "
                        "Enable camera access in your OS privacy settings."
                    ) from exc
                except Exception as exc:
                    raise CameraError(
                        f"Failed to initialize camera index {self.camera_index}: {exc}"
                    ) from exc

                if cap is None or not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    raise CameraError(
                        f"Could not open camera index {self.camera_index}. "
                        "The camera may be disconnected, disabled in privacy settings (permission denied), "
                        "or already occupied by another application."
                    )

                self._cap = cap
                self._frame_count = 0
                self._last_frame_time = None
                self._fps = 0.0
                self._width = 0
                self._height = 0
                self._initial_frame = None

                has_requested_res = (
                    self.requested_width is not None or self.requested_height is not None
                )
                try:
                    if has_requested_res:
                        self._apply_requested_resolution(cap)
                    # Validate an initial frame immediately and measure actual accepted dimensions.
                    first_frame = self.read_frame()
                except Exception as primary_exc:
                    self._release_capture_handle()
                    if not has_requested_res:
                        if isinstance(primary_exc, CameraError):
                            raise
                        raise CameraError(
                            f"Failed to read initial frame from camera index {self.camera_index}: {primary_exc}"
                        ) from primary_exc

                    # Fallback to camera native/default resolution if requested dimensions failed.
                    fallback_cap = _open_capture(self.camera_index)
                    if fallback_cap is None or not fallback_cap.isOpened():
                        if fallback_cap is not None:
                            fallback_cap.release()
                        if isinstance(primary_exc, CameraError):
                            raise
                        raise CameraError(
                            f"Failed to configure resolution on camera index {self.camera_index}: {primary_exc}"
                        ) from primary_exc

                    self._cap = fallback_cap
                    self._frame_count = 0
                    self._last_frame_time = None
                    self._fps = 0.0
                    first_frame = self.read_frame()

                self._width = first_frame.width
                self._height = first_frame.height
                self._initial_frame = first_frame
            except BaseException:
                self.release()
                raise

    def read_frame(self) -> CameraFrame:
        """Read and validate one frame from the open webcam, updating measured FPS."""
        with self._instance_lock:
            if not self.is_open():
                raise CameraError("Camera is not open.")

            t_read_start = time.perf_counter()
            try:
                ok, frame = self._cap.read()
            except PermissionError as exc:
                raise CameraError(
                    f"Permission denied reading from camera index {self.camera_index}."
                ) from exc
            except Exception as exc:
                raise CameraError(f"Error reading frame from camera {self.camera_index}: {exc}") from exc
            capture_ms = (time.perf_counter() - t_read_start) * 1000.0

            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                raise CameraError(
                    f"Received an invalid or empty frame from camera index {self.camera_index}. "
                    "The camera may be occupied by another app or blocked by OS privacy permissions."
                )

            shape = getattr(frame, "shape", ())
            if len(shape) < 2 or shape[0] <= 0 or shape[1] <= 0:
                raise CameraError(
                    f"Invalid frame dimensions {shape!r} from camera index {self.camera_index}."
                )

            height, width = int(shape[0]), int(shape[1])
            now = time.perf_counter()
            if self._last_frame_time is not None:
                dt = now - self._last_frame_time
                if dt > 0:
                    instant_fps = 1.0 / dt
                    self._fps = (
                        instant_fps
                        if self._fps == 0.0
                        else (0.85 * self._fps + 0.15 * instant_fps)
                    )
            self._last_frame_time = now
            self._frame_count += 1
            self._width = width
            self._height = height

            return CameraFrame(
                image=frame,
                width=width,
                height=height,
                fps=self._fps,
                frame_number=self._frame_count,
                capture_ms=capture_ms,
            )

    def release(self) -> None:
        """Release the webcam capture handle and device lock safely."""
        with self._instance_lock:
            try:
                self._release_capture_handle()
            finally:
                if self._holds_device_lock:
                    self._holds_device_lock = False
                    self._device_lock.release()

    def __enter__(self) -> WebcamCamera:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def _draw_overlay(frame: CameraFrame, camera_index: int, status: str) -> object:
    """Render camera status, dimensions, FPS, and quit hint onto the preview frame."""
    mod = _require_cv2()
    annotated = frame.image.copy()
    hud_text = (
        f"ZENO Vision | Cam {camera_index}: {status} | "
        f"{frame.width}x{frame.height} | FPS: {frame.fps:.1f} | Press Q to close"
    )
    mod.rectangle(annotated, (0, 0), (frame.width, 34), (20, 20, 20), -1)
    mod.putText(
        annotated,
        hud_text,
        (10, 23),
        mod.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 160),
        1,
        mod.LINE_AA,
    )
    return annotated


def run_webcam_preview(
    camera_index: int = 0,
    width: int | None = None,
    height: int | None = None,
    window_name: str = "ZENO Vision - Webcam Preview",
) -> int:
    """Open the laptop webcam and show a live OpenCV window until Q or Ctrl+C."""
    mod = _require_cv2()
    try:
        camera = WebcamCamera(camera_index=camera_index, width=width, height=height)
    except CameraError as exc:
        print(f"Camera error: {exc}")
        return 1

    print(f"Opening camera index {camera_index}...")

    try:
        camera.open()
    except CameraError as exc:
        print(f"Camera error: {exc}")
        return 1

    print(
        f"Camera {camera_index} status: CONNECTED "
        f"({camera.width}x{camera.height}). Press 'Q' in the window or Ctrl+C to exit."
    )

    consecutive_failures = 0
    try:
        mod.namedWindow(window_name, mod.WINDOW_NORMAL)
        while True:
            try:
                frame = camera.read_frame()
                consecutive_failures = 0
            except CameraError as exc:
                consecutive_failures += 1
                if consecutive_failures >= camera.max_consecutive_failures:
                    print(f"Camera stream lost: {exc}")
                    return 1
                time.sleep(0.05)
                continue

            display = _draw_overlay(frame, camera_index=camera_index, status="LIVE")
            mod.imshow(window_name, display)

            key = mod.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                print("Closing camera (Q pressed).")
                break

            if mod.getWindowProperty(window_name, mod.WND_PROP_VISIBLE) < 1:
                print("Closing camera (window closed).")
                break
    except KeyboardInterrupt:
        print("\nClosing camera (Ctrl+C).")
    finally:
        camera.release()
        try:
            mod.destroyAllWindows()
            mod.waitKey(1)
        except (Exception, KeyboardInterrupt):
            pass
        print("Camera released and OpenCV windows closed.")

    return 0
