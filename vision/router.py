"""Visual intent classification and lazy routing from MANGS Brain to ZENOAssistant."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Literal

from resource_manager import OllamaResourceManager
from vision.assistant import VisionResponse, ZENOAssistant

IntentType = Literal["visual", "ambiguous", "normal"]

CLARIFICATION_PROMPT = (
    "It sounds like you might want me to check with the camera, or refer to something else. "
    "If you want me to look using the webcam, please ask clearly, for example: "
    "'What is in front of me?' or 'What objects are on my desk?'"
)

_NON_VISUAL_OVERRIDE_RE = re.compile(
    r"\b("
    r"let'?s see|see (?:why|how|if|whether|what tomorrow|the weather|when)|"
    r"look up|look into|look forward|look like|"
    r"watch(?:ing)?\s+(?:a |the |some )?(?:movie|movies|video|videos|show|shows|youtube|tv|news|match|game)|"
    r"smart\s*watch|"
    r"explain|define|algorithm|binary search|artificial intelligence|joke|weather|"
    r"cpu|battery|ram|disk|resume|pdf|folder|file|files|python|"
    r"open\s+(?:notepad|chrome|calculator|edge|code|spotify|app|website|camera\s+app)"
    r")\b",
    re.IGNORECASE,
)

_EXPLICIT_VISUAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "explicit_camera",
        re.compile(
            r"\b(?:"
            r"(?:use|check|open|via|through|from|with|on)\s+(?:the\s+|my\s+|live\s+)?(?:webcam|camera)"
            r"|what\s+(?:does|can)\s+(?:the\s+|my\s+)?(?:webcam|camera)\s+see"
            r"|describe\s+(?:the\s+)?(?:webcam|camera(?:\s+view)?|scene)"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_spatial_scene",
        re.compile(
            r"\b(?:"
            r"in\s+front\s+of\s+(?:me|you|the\s+(?:camera|webcam|screen|laptop))"
            r"|(?:on|around)\s+my\s+(?:desk|table|room|surroundings)"
            r"|describe\s+(?:my\s+)?(?:surroundings|desk|room|workspace)"
            r"|what(?:'s|\s+is|\s+are)?\s+(?:around\s+me|behind\s+me|next\s+to\s+me|right\s+there)"
            r"|what\s+(?:objects|things|items)\s+(?:are|is)\s+(?:visible|there|here|on\s+my\s+(?:desk|table)|in\s+front)"
            r"|(?:who|is\s+(?:there\s+(?:a\s+|an\s+|any\s+)?(?:person|someone|anyone|anybody)|(?:anyone|anybody|someone)|(?:a|any)\s+person))\s+(?:is\s+)?(?:standing\s+|sitting\s+|present\s+)?(?:in\s+front(?:\s+of\s+me)?|there|here|behind\s+me|visible)"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_user_appearance_or_held_item",
        re.compile(
            r"\b(?:"
            r"what\s+am\s+i\s+(?:looking\s+at|holding|wearing)"
            r"|am\s+i\s+(?:wearing|holding)\b"
            r"|what\s+(?:is|am\s+i)\s+(?:in\s+)?my\s+hand"
            r"|what\s+color\s+is\s+(?:my|the)\s+(?:shirt|jacket|hoodie|top|glasses|hat|wall|door|mug|cup|bag|phone)\b"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_perception_query",
        re.compile(
            r"\b(?:"
            r"(?:describe|tell\s+me)\s+what\s+you\s+(?:can\s+)?see"
            r"|what\s+(?:do|can)\s+you\s+see(?:\s+right\s+now|\s+here|\s+there)?"
            r"|can\s+you\s+see\s+(?:a|an|the|any|my|me|someone|anyone|anything|who|what)\b"
            r"|look\s+at\s+(?:me|my\s+(?:desk|hand|room)|the\s+(?:camera|desk)|what\s+(?:i|is))"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_read_visual",
        re.compile(
            r"\bread\s+(?:the\s+|this\s+)?(?:text\s+on\s+(?:the\s+)?(?:screen|board|whiteboard|page|sign|paper|card|box|bottle)|sign|label|handwriting|note\s+in\s+front)\b",
            re.IGNORECASE,
        ),
    ),
)

_AMBIGUOUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ambiguous_deictic_visual",
        re.compile(
            r"^\s*(?:"
            r"(?:can\s+you\s+|do\s+you\s+)?see(?:\s+(?:this|that|anything|it))?\??"
            r"|(?:take\s+a\s+|have\s+a\s+)?look(?:\s+here|\s+at\s+(?:this|that|it))?[.!?]*"
            r"|check\s+(?:this|that)(?:\s+out)?[.!?]*"
            r"|(?:describe|identify|read)\s+(?:this|that|it)[.!?]*"
            r"|what\s+(?:is|are)\s+(?:this|that|these|those)\??"
            r")\s*$",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class IntentClassification:
    """Result of classifying a user query as visual, ambiguous, or normal."""

    intent: IntentType
    reason: str
    question: str


@dataclass(frozen=True)
class RouteResult:
    """Structured routing outcome returned by VisionRouter.route()."""

    handled: bool
    intent: IntentType
    reason: str
    question: str
    reply: str | None
    vision_response: VisionResponse | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize routing metadata and optional VisionResponse into JSON-safe types."""
        return {
            "handled": self.handled,
            "intent": self.intent,
            "reason": self.reason,
            "question": self.question,
            "reply": self.reply,
            "vision_response": (
                self.vision_response.to_dict()
                if self.vision_response is not None
                else None
            ),
        }


def classify_visual_intent(user_text: str) -> IntentClassification:
    """Classify user_text into 'visual', 'ambiguous', or 'normal' without side effects."""
    cleaned = user_text.strip()
    if not cleaned:
        return IntentClassification(intent="normal", reason="empty", question="")

    # Reject idiomatic/non-visual phrases ("look up ...", "tell me a joke", "watch movies")
    if _NON_VISUAL_OVERRIDE_RE.search(cleaned):
        # Explicit camera mentions still override conversational keywords.
        if not re.search(r"\b(?:webcam|camera|in\s+front\s+of\s+me|on\s+my\s+desk|surroundings)\b", cleaned, re.IGNORECASE):
            return IntentClassification(
                intent="normal", reason="non_visual_override", question=cleaned
            )

    for reason, pattern in _EXPLICIT_VISUAL_PATTERNS:
        if pattern.search(cleaned):
            return IntentClassification(intent="visual", reason=reason, question=cleaned)

    for reason, pattern in _AMBIGUOUS_PATTERNS:
        if pattern.search(cleaned):
            return IntentClassification(
                intent="ambiguous", reason=reason, question=cleaned
            )

    return IntentClassification(
        intent="normal", reason="default_conversational", question=cleaned
    )


def _format_vision_failure(error: str | None) -> str:
    """Return a concise, honest response when visual inspection fails."""
    detail = (error or "").strip()
    if not detail:
        return "I couldn't inspect the camera right now."
    return f"I couldn't check with the camera ({detail})."


class VisionRouter:
    """Routes explicit visual requests lazily to a persistent ZENOAssistant."""

    def __init__(
        self,
        assistant: ZENOAssistant | None = None,
        assistant_factory: Callable[[], ZENOAssistant] | None = None,
        camera_index: int = 0,
        width: int | None = 1280,
        height: int | None = 720,
        vision_model: str | None = None,
        ollama_host: str | None = None,
        max_image_dim: int | None = None,
        resource_manager: OllamaResourceManager | None = None,
    ) -> None:
        self._assistant = assistant
        self._owns_assistant = assistant is None
        self._assistant_factory = assistant_factory
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.vision_model = vision_model
        self.ollama_host = ollama_host
        self.max_image_dim = max_image_dim
        self._resource_manager = resource_manager or OllamaResourceManager(host=ollama_host)
        self._owns_resource_manager = resource_manager is None
        self._lock = threading.RLock()
        self._closed = False

    @property
    def resource_manager(self) -> OllamaResourceManager:
        """Expose the resource manager used before visual inference."""
        return self._resource_manager

    @property
    def target_vision_model(self) -> str:
        """Return the resolved vision model name without forcing lazy assistant creation."""
        if self._assistant is not None:
            return self._assistant.vision_model
        if self.vision_model is not None:
            return self.vision_model.strip()
        from vision.scene import DEFAULT_VISION_MODEL
        import os

        return os.getenv("ZENO_VISION_MODEL", DEFAULT_VISION_MODEL).strip()

    @property
    def has_assistant(self) -> bool:
        """Return True once the underlying ZENOAssistant has been initialized."""
        return self._assistant is not None

    @property
    def is_closed(self) -> bool:
        """Return True once close() has been called on this router."""
        return self._closed

    def _get_or_create_assistant(self) -> ZENOAssistant:
        """Lazily create and reuse one persistent ZENOAssistant instance."""
        if self._assistant is None:
            if self._assistant_factory is not None:
                self._assistant = self._assistant_factory()
            else:
                self._assistant = ZENOAssistant(
                    camera_index=self.camera_index,
                    width=self.width,
                    height=self.height,
                    vision_model=self.vision_model,
                    ollama_host=self.ollama_host,
                    max_image_dim=self.max_image_dim,
                )
        return self._assistant

    def route(self, user_text: str) -> RouteResult:
        """Classify intent and execute visual Q&A only for explicit visual requests."""
        classification = classify_visual_intent(user_text)

        if classification.intent == "normal":
            return RouteResult(
                handled=False,
                intent="normal",
                reason=classification.reason,
                question=classification.question,
                reply=None,
            )

        if classification.intent == "ambiguous":
            return RouteResult(
                handled=True,
                intent="ambiguous",
                reason=classification.reason,
                question=classification.question,
                reply=CLARIFICATION_PROMPT,
            )

        with self._lock:
            if self._closed:
                return RouteResult(
                    handled=True,
                    intent="visual",
                    reason="router_closed",
                    question=classification.question,
                    reply="Vision is closed and cannot process camera requests.",
                )

            prep = self._resource_manager.prepare_for_model(
                self.target_vision_model, role="vision"
            )
            try:
                assistant = self._get_or_create_assistant()
                response = assistant.ask(classification.question)
            except Exception as exc:
                return RouteResult(
                    handled=True,
                    intent="visual",
                    reason=classification.reason,
                    question=classification.question,
                    reply=_format_vision_failure(f"{type(exc).__name__}: {exc}"),
                )

            if (
                not response.success
                and response.error
                and "timed out" in response.error.lower()
            ):
                recovery = self._resource_manager.recover_from_timeout(
                    assistant.vision_model,
                    was_already_active=prep.was_already_active,
                    attempt=1,
                )
                if recovery.should_retry:
                    retry_response = assistant.ask(classification.question)
                    if retry_response.success and retry_response.answer:
                        return RouteResult(
                            handled=True,
                            intent="visual",
                            reason=classification.reason,
                            question=classification.question,
                            reply=retry_response.answer,
                            vision_response=retry_response,
                        )
                    response = retry_response

            if response.success and response.answer:
                return RouteResult(
                    handled=True,
                    intent="visual",
                    reason=classification.reason,
                    question=classification.question,
                    reply=response.answer,
                    vision_response=response,
                )

            return RouteResult(
                handled=True,
                intent="visual",
                reason=classification.reason,
                question=classification.question,
                reply=_format_vision_failure(response.error),
                vision_response=response,
            )

    def close(self) -> None:
        """Close the lazily initialized owned ZENOAssistant once (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self._owns_assistant and self._assistant is not None:
                    self._assistant.close()
            finally:
                if self._owns_resource_manager and self._resource_manager is not None:
                    self._resource_manager.close()

    def __enter__(self) -> VisionRouter:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
