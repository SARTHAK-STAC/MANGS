"""Local scene understanding for ZENO Vision using Ollama vision-language models."""

from __future__ import annotations

import base64
import os
import re
from typing import Any

import requests

from vision.camera import CameraError, WebcamCamera

try:
    import cv2
except ImportError:  # pragma: no cover - handled gracefully at runtime
    cv2 = None  # type: ignore[assignment]

DEFAULT_VISION_MODEL = "qwen3-vl:4b"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_NUM_PREDICT = 1536
DEFAULT_SCENE_PROMPT = (
    "What objects and people are clearly visible in front of the camera right now?"
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


class SceneError(RuntimeError):
    """Raised when frame encoding, Ollama availability, or vision inference fails."""


def _require_cv2():
    """Return the cv2 module or raise SceneError if opencv-python is missing."""
    if cv2 is None:
        raise SceneError("opencv-python is not installed. Run: pip install -r requirements.txt")
    return cv2


def strip_thinking(text: str) -> str:
    """Remove any model reasoning traces so only the clean scene description remains."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    closing_match = list(re.finditer(r"</think>", cleaned, flags=re.IGNORECASE))
    if closing_match:
        cleaned = cleaned[closing_match[-1].end() :]
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


def _model_matches(installed_name: str, target_name: str) -> bool:
    """Return True if an installed Ollama model tag matches target_name."""
    if installed_name == target_name:
        return True
    if ":" not in target_name and installed_name == f"{target_name}:latest":
        return True
    return False


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that a required integer parameter is strictly positive."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SceneError(f"Invalid {name} {value!r}: must be a positive integer.")
    return value


def _validate_max_image_dim(max_image_dim: int | None) -> int | None:
    """Validate an optional positive max dimension in pixels."""
    if max_image_dim is None:
        return None
    return _validate_positive_int(max_image_dim, "max_image_dim")


def encode_frame_to_base64(
    frame: Any,
    jpeg_quality: int = 85,
    max_image_dim: int | None = None,
) -> str:
    """Validate an image frame, optionally downscale a copy, and encode as base64 JPEG."""
    max_dim = _validate_max_image_dim(max_image_dim)

    if frame is None:
        raise SceneError("Invalid frame: received None.")

    size = getattr(frame, "size", 0)
    shape = getattr(frame, "shape", None)
    if shape is None or size == 0:
        raise SceneError("Invalid frame: image is empty or missing shape.")

    if len(shape) not in (2, 3) or shape[0] <= 0 or shape[1] <= 0:
        raise SceneError(f"Invalid frame shape: {shape!r}.")

    if len(shape) == 3 and shape[2] not in (1, 3, 4):
        raise SceneError(f"Invalid frame channel count: {shape!r}.")

    mod = _require_cv2()
    encode_input = frame
    if max_dim is not None:
        height, width = int(shape[0]), int(shape[1])
        longest_side = max(height, width)
        if longest_side > max_dim:
            scale = max_dim / float(longest_side)
            target_width = max(1, int(round(width * scale)))
            target_height = max(1, int(round(height * scale)))
            try:
                encode_input = mod.resize(
                    frame,
                    (target_width, target_height),
                    interpolation=mod.INTER_AREA,
                )
            except Exception as exc:
                raise SceneError(f"Failed to resize webcam frame: {exc}") from exc

    quality = max(10, min(int(jpeg_quality), 100))
    try:
        ok, encoded = mod.imencode(".jpg", encode_input, [mod.IMWRITE_JPEG_QUALITY, quality])
    except Exception as exc:
        raise SceneError(f"Failed to encode webcam frame: {exc}") from exc

    if not ok or encoded is None or getattr(encoded, "size", 0) == 0:
        raise SceneError("Failed to encode webcam frame as JPEG.")

    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _validate_prompt(prompt: str | None) -> str:
    """Validate an optional question/prompt or return DEFAULT_SCENE_PROMPT when None."""
    if prompt is None:
        return DEFAULT_SCENE_PROMPT
    if not isinstance(prompt, str):
        raise SceneError("Invalid prompt: question must be a non-empty string.")
    cleaned = prompt.strip()
    if not cleaned:
        raise SceneError("Invalid prompt: question cannot be empty.")
    return cleaned


def _build_scene_system_prompt() -> str:
    """System instruction for grounded, concise visual question answering."""
    return (
        "You are ZENO, a calm, observant AI assistant answering questions about a single webcam image. "
        "Answer the user's question directly and concisely in 1 to 2 clear sentences using only what is "
        "visible in the image. If an object, text, or detail is unclear or cannot be identified confidently "
        "from the image, say so plainly instead of guessing or inventing details. "
        "Do not output bullet lists or internal thinking traces."
    )


class SceneDescriber:
    """Describes single webcam frames locally using Ollama qwen3-vl:4b."""

    def __init__(
        self,
        model_name: str | None = None,
        host: str | None = None,
        timeout: float = 180.0,
        check_timeout: float = 10.0,
        keep_alive: str = "10m",
        num_predict: int = DEFAULT_NUM_PREDICT,
        session: requests.Session | None = None,
        max_image_dim: int | None = None,
    ) -> None:
        resolved_model = (
            model_name
            if model_name is not None
            else os.getenv("ZENO_VISION_MODEL", DEFAULT_VISION_MODEL)
        ).strip()
        if not resolved_model:
            raise SceneError("Vision model name must be a non-empty string.")

        resolved_host = (
            host
            if host is not None
            else os.getenv("ZENO_OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
        ).strip().rstrip("/")
        if not resolved_host:
            raise SceneError("Ollama host URL must be a non-empty string.")

        self.model_name = resolved_model
        self.host = resolved_host
        self.timeout = float(timeout)
        self.check_timeout = float(check_timeout)
        self.keep_alive = keep_alive
        self.num_predict = _validate_positive_int(num_predict, "num_predict")
        self.max_image_dim = _validate_max_image_dim(max_image_dim)
        self._session = session or requests.Session()
        self._owns_session = session is None
        self._verified = False
        self._closed = False

    def close(self) -> None:
        """Close the HTTP session if owned by this describer (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self._owns_session and self._session is not None:
            self._session.close()

    def __enter__(self) -> SceneDescriber:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def check_availability(self) -> None:
        """Verify that local Ollama is reachable and the vision model is installed."""
        if self._closed:
            raise SceneError("SceneDescriber is closed.")
        url = f"{self.host}/api/tags"
        try:
            resp = self._session.get(url, timeout=self.check_timeout)
            resp.raise_for_status()
            payload = resp.json()
        except requests.exceptions.ConnectionError as exc:
            raise SceneError(
                f"Ollama is not running at {self.host}. "
                "Start Ollama (e.g., 'ollama serve') and try again."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise SceneError(f"Timed out connecting to Ollama at {self.host}.") from exc
        except (requests.RequestException, ValueError) as exc:
            raise SceneError(f"Failed to query Ollama at {self.host}: {exc}") from exc

        models = payload.get("models") or []
        installed = [
            str(m.get("name") or m.get("model") or "").strip()
            for m in models
            if isinstance(m, dict)
        ]
        if not any(_model_matches(name, self.model_name) for name in installed):
            raise SceneError(
                f"Vision model '{self.model_name}' is not installed in Ollama at {self.host}. "
                f"Run 'ollama pull {self.model_name}' and try again."
            )
        self._verified = True

    def answer_question(self, frame: Any, question: str) -> str:
        """Answer a specific visual question about a single validated image frame."""
        validated_question = _validate_prompt(question)
        return self.describe_frame(frame, prompt=validated_question)

    def describe_frame(
        self,
        frame: Any,
        prompt: str | None = None,
        max_image_dim: int | None = None,
    ) -> str:
        """Analyze a single validated image frame with a visual question or default prompt."""
        if self._closed:
            raise SceneError("SceneDescriber is closed.")
        user_prompt = _validate_prompt(prompt)
        resolved_max_dim = (
            self.max_image_dim
            if max_image_dim is None
            else _validate_max_image_dim(max_image_dim)
        )
        image_b64 = encode_frame_to_base64(frame, max_image_dim=resolved_max_dim)
        if not self._verified:
            self.check_availability()

        url = f"{self.host}/api/chat"
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": _build_scene_system_prompt()},
                {
                    "role": "user",
                    "content": user_prompt,
                    "images": [image_b64],
                },
            ],
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.2,
                "num_predict": self.num_predict,
            },
        }

        try:
            resp = self._session.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.ConnectionError as exc:
            raise SceneError(
                f"Lost connection to Ollama at {self.host} during scene analysis."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise SceneError(
                f"Local vision model '{self.model_name}' timed out while describing the scene."
            ) from exc
        except (requests.RequestException, ValueError) as exc:
            raise SceneError(f"Vision inference request failed: {exc}") from exc

        if isinstance(data, dict) and data.get("error"):
            raise SceneError(f"Ollama vision error: {data['error']}")

        message = data.get("message") if isinstance(data, dict) else None
        raw_content = message.get("content", "") if isinstance(message, dict) else ""
        description = strip_thinking(str(raw_content))
        if not description:
            if isinstance(data, dict) and data.get("done_reason") == "length":
                raise SceneError(
                    f"Vision model '{self.model_name}' hit the generation limit "
                    f"(num_predict={self.num_predict}) before producing an answer."
                )
            raise SceneError(
                f"Vision model '{self.model_name}' returned an empty scene description."
            )
        return description


def describe_camera_scene(
    camera_index: int = 0,
    width: int | None = 1280,
    height: int | None = 720,
    model_name: str | None = None,
    host: str | None = None,
    prompt: str | None = None,
    describer: SceneDescriber | None = None,
    max_image_dim: int | None = None,
) -> str:
    """Capture one webcam frame, release the camera reliably, and answer a visual question."""
    validated_prompt = _validate_prompt(prompt)
    own_describer = describer is None
    active_describer = describer or SceneDescriber(
        model_name=model_name,
        host=host,
        max_image_dim=max_image_dim,
    )

    try:
        active_describer.check_availability()

        camera = WebcamCamera(camera_index=camera_index, width=width, height=height)
        try:
            camera.open()
            cam_frame = camera.read_frame()
        finally:
            camera.release()

        return active_describer.describe_frame(cam_frame.image, prompt=validated_prompt)
    except CameraError:
        raise
    finally:
        if own_describer:
            active_describer.close()
