"""Resource-aware local Ollama model orchestration and timeout recovery for ZENO."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import requests

import config

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - covered by fallback tests
    psutil = None  # type: ignore[assignment]


def _parse_positive_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return value if value > 0 else default


def _model_matches(installed_or_loaded: str, target_name: str) -> bool:
    """Return True when two Ollama model tags refer to the same model."""
    left = installed_or_loaded.strip()
    right = target_name.strip()
    if not left or not right:
        return False
    if left == right:
        return True
    if ":" not in right and left == f"{right}:latest":
        return True
    if ":" not in left and right == f"{left}:latest":
        return True
    return False


@dataclass(frozen=True)
class ResourcePolicy:
    """Configurable RAM and model-switching policy for Ollama orchestration."""

    dual_residency_min_free_gb: float = _parse_positive_float_env(
        "ZENO_DUAL_RESIDENCY_MIN_FREE_GB", 6.5
    )
    low_ram_check_threshold_gb: float = _parse_positive_float_env(
        "ZENO_LOW_RAM_THRESHOLD_GB", 3.5
    )
    unload_when_memory_unknown: bool = True
    check_timeout_seconds: float = config.OLLAMA_CHECK_TIMEOUT_SECONDS
    unload_timeout_seconds: float = 15.0
    max_recovery_attempts: int = 1


@dataclass(frozen=True)
class MemorySnapshot:
    """System available RAM observation with graceful unavailability tracking."""

    available_gb: float | None
    used_pct: float | None
    source: str


@dataclass(frozen=True)
class UnloadReport:
    """Confirmed outcome of unloading an Ollama model via /api/generate."""

    model: str
    attempted: bool
    confirmed: bool
    status: str
    error: str | None = None


@dataclass(frozen=True)
class PrepareReport:
    """Outcome of preparing Ollama memory/residency before running target_model."""

    target_model: str
    role: str
    was_already_active: bool
    action: str
    memory: MemorySnapshot
    unloaded_models: tuple[UnloadReport, ...] = ()
    prepare_ms: float = 0.0
    unload_ms: float = 0.0


@dataclass(frozen=True)
class RecoveryDecision:
    """Decision on whether one controlled retry should run after a timeout."""

    should_retry: bool
    failure_kind: str
    reason: str
    unloaded_models: tuple[UnloadReport, ...] = ()


class OllamaResourceManager:
    """Coordinates Ollama model residency between conversational and vision models."""

    def __init__(
        self,
        host: str | None = None,
        policy: ResourcePolicy | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.host = (host or config.OLLAMA_HOST).strip().rstrip("/")
        self.policy = policy or ResourcePolicy()
        self._session = session or requests.Session()
        self._owns_session = session is None
        self._lock = threading.RLock()
        self._closed = False
        self._active_model: str | None = None
        self._active_role: str | None = None
        self._known_models: set[str] = set()
        self.last_timings: dict[str, Any] = {}

    @property
    def active_model(self) -> str | None:
        """Return the model tag most recently prepared/used in this session."""
        return self._active_model

    @property
    def active_role(self) -> str | None:
        """Return the role ('conversational' or 'vision') of the active model."""
        return self._active_role

    @property
    def is_closed(self) -> bool:
        """Return True once close() has been called."""
        return self._closed

    @staticmethod
    def read_system_memory() -> MemorySnapshot:
        """Read available system RAM safely, returning unavailable fields if psutil fails."""
        if psutil is None:
            return MemorySnapshot(available_gb=None, used_pct=None, source="unavailable")
        try:
            vm = psutil.virtual_memory()
            return MemorySnapshot(
                available_gb=round(float(vm.available) / (1024**3), 3),
                used_pct=round(float(vm.percent), 1),
                source="psutil",
            )
        except Exception:
            return MemorySnapshot(available_gb=None, used_pct=None, source="unavailable")

    def list_loaded_models(self) -> list[dict[str, Any]] | None:
        """Query Ollama /api/ps for currently resident models, or None if unavailable."""
        if self._closed:
            return None
        try:
            resp = self._session.get(
                f"{self.host}/api/ps",
                timeout=self.policy.check_timeout_seconds,
            )
            resp.raise_for_status()
            payload = resp.json()
        except (requests.RequestException, TimeoutError, ValueError):
            return None

        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
            return None

        loaded: list[dict[str, Any]] = []
        for entry in payload["models"]:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or entry.get("model") or "").strip()
            if name:
                loaded.append(
                    {
                        "name": name,
                        "size_mb": round(float(entry.get("size", 0) or 0) / 1048576, 1),
                    }
                )
        return loaded

    def is_ollama_alive(self) -> bool:
        """Return True if Ollama /api/tags responds with valid model metadata."""
        if self._closed:
            return False
        try:
            resp = self._session.get(
                f"{self.host}/api/tags",
                timeout=self.policy.check_timeout_seconds,
            )
            resp.raise_for_status()
            payload = resp.json()
            return isinstance(payload, dict) and isinstance(payload.get("models"), list)
        except (requests.RequestException, TimeoutError, ValueError):
            return False

    def _model_in_list(self, loaded: list[dict[str, Any]], model_name: str) -> bool:
        return any(_model_matches(entry["name"], model_name) for entry in loaded)

    def unload_model(self, model_name: str) -> UnloadReport:
        """Unload model_name via Ollama keep_alive=0 and confirm removal from /api/ps."""
        target = model_name.strip()
        if not target:
            return UnloadReport(
                model="",
                attempted=False,
                confirmed=False,
                status="invalid_model",
                error="Model name must be non-empty.",
            )

        with self._lock:
            if self._closed:
                return UnloadReport(
                    model=target,
                    attempted=False,
                    confirmed=False,
                    status="manager_closed",
                    error="Resource manager is closed.",
                )

            pre_loaded = self.list_loaded_models()
            if pre_loaded is not None and not self._model_in_list(pre_loaded, target):
                self._forget_model(target)
                return UnloadReport(
                    model=target,
                    attempted=False,
                    confirmed=True,
                    status="already_unloaded",
                )

            # Without /api/ps visibility AND without internal tracking, we cannot confirm status.
            if pre_loaded is None and not any(_model_matches(m, target) for m in self._known_models):
                return UnloadReport(
                    model=target,
                    attempted=False,
                    confirmed=False,
                    status="unconfirmed_status",
                    error="Ollama /api/ps unavailable to verify residency.",
                )

            try:
                resp = self._session.post(
                    f"{self.host}/api/generate",
                    json={"model": target, "prompt": "", "keep_alive": 0},
                    timeout=self.policy.unload_timeout_seconds,
                )
                resp.raise_for_status()
                data = resp.json()
            except (requests.RequestException, TimeoutError, ValueError) as exc:
                return UnloadReport(
                    model=target,
                    attempted=True,
                    confirmed=False,
                    status="unload_request_failed",
                    error=f"{type(exc).__name__}: {exc}",
                )

            done_reason = data.get("done_reason") if isinstance(data, dict) else None
            done_flag = data.get("done") if isinstance(data, dict) else False
            if done_reason != "unload" and not done_flag:
                return UnloadReport(
                    model=target,
                    attempted=True,
                    confirmed=False,
                    status="unexpected_unload_response",
                    error=f"Ollama did not confirm unload for '{target}'.",
                )

            post_loaded = self.list_loaded_models()
            if post_loaded is None:
                return UnloadReport(
                    model=target,
                    attempted=True,
                    confirmed=False,
                    status="post_unload_unconfirmed",
                    error="Unload requested, but /api/ps could not confirm removal.",
                )

            if self._model_in_list(post_loaded, target):
                return UnloadReport(
                    model=target,
                    attempted=True,
                    confirmed=False,
                    status="still_resident",
                    error=f"Model '{target}' remained listed in /api/ps after unload.",
                )

            self._forget_model(target)
            return UnloadReport(
                model=target,
                attempted=True,
                confirmed=True,
                status="unloaded",
            )

    def _forget_model(self, model_name: str) -> None:
        self._known_models = {
            m for m in self._known_models if not _model_matches(m, model_name)
        }
        if self._active_model is not None and _model_matches(self._active_model, model_name):
            self._active_model = None
            self._active_role = None

    def _should_unload_competing(self, mem: MemorySnapshot) -> bool:
        if mem.available_gb is None:
            return self.policy.unload_when_memory_unknown
        return mem.available_gb < self.policy.dual_residency_min_free_gb

    def _unload_competing_models(self, target_model: str) -> list[UnloadReport]:
        """Find and unload any resident/tracked model different from target_model."""
        candidates: list[str] = []
        loaded = self.list_loaded_models()
        if loaded is not None:
            for entry in loaded:
                name = entry["name"]
                if not _model_matches(name, target_model):
                    candidates.append(name)
        else:
            for known in sorted(self._known_models):
                if not _model_matches(known, target_model):
                    candidates.append(known)

        reports: list[UnloadReport] = []
        for name in candidates:
            reports.append(self.unload_model(name))
        return reports

    def prepare_for_model(self, target_model: str, *, role: str) -> PrepareReport:
        """Ensure RAM and residency policy allow running target_model cleanly."""
        target = target_model.strip()
        with self._lock:
            t_prep0 = time.perf_counter()
            mem = self.read_system_memory()

            # Consecutive request of the same active model avoids unload/reload overhead.
            if (
                self._active_model is not None
                and _model_matches(self._active_model, target)
                and all(_model_matches(m, target) for m in self._known_models)
            ):
                self._active_role = role
                prep_ms = (time.perf_counter() - t_prep0) * 1000.0
                self.last_timings = {
                    "target_model": target,
                    "action": "reused_active",
                    "prepare_ms": prep_ms,
                    "unload_ms": 0.0,
                }
                return PrepareReport(
                    target_model=target,
                    role=role,
                    was_already_active=True,
                    action="reused_active",
                    memory=mem,
                    prepare_ms=prep_ms,
                    unload_ms=0.0,
                )

            switching_from_other = (
                self._active_model is not None
                and not _model_matches(self._active_model, target)
            )
            low_or_unknown_ram = (
                mem.available_gb is None
                or mem.available_gb < self.policy.low_ram_check_threshold_gb
            )

            unloaded: list[UnloadReport] = []
            unload_ms = 0.0
            if switching_from_other and self._should_unload_competing(mem):
                t_un0 = time.perf_counter()
                unloaded = self._unload_competing_models(target)
                unload_ms = (time.perf_counter() - t_un0) * 1000.0
                action = "switched_and_unloaded" if unloaded else "switched_no_competing_loaded"
            elif low_or_unknown_ram and not switching_from_other:
                t_un0 = time.perf_counter()
                unloaded = self._unload_competing_models(target)
                unload_ms = (time.perf_counter() - t_un0) * 1000.0
                action = "evicted_preexisting_competing" if unloaded else "checked_ready"
            else:
                action = "ready"

            self._active_model = target
            self._active_role = role
            self._known_models.add(target)
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0
            self.last_timings = {
                "target_model": target,
                "action": action,
                "prepare_ms": prep_ms,
                "unload_ms": unload_ms,
            }
            return PrepareReport(
                target_model=target,
                role=role,
                was_already_active=False,
                action=action,
                memory=mem,
                unloaded_models=tuple(unloaded),
                prepare_ms=prep_ms,
                unload_ms=unload_ms,
            )

    def recover_from_timeout(
        self,
        target_model: str,
        *,
        was_already_active: bool,
        attempt: int = 1,
    ) -> RecoveryDecision:
        """Evaluate an Ollama timeout and optionally authorize one controlled recovery retry."""
        with self._lock:
            if self._closed:
                return RecoveryDecision(
                    should_retry=False,
                    failure_kind="manager_closed",
                    reason="Resource manager is closed.",
                )

            if attempt > self.policy.max_recovery_attempts:
                return RecoveryDecision(
                    should_retry=False,
                    failure_kind="inference_timeout",
                    reason="Controlled recovery limit already reached.",
                )

            if not self.is_ollama_alive():
                return RecoveryDecision(
                    should_retry=False,
                    failure_kind="ollama_unreachable",
                    reason=f"Ollama server at {self.host} did not respond to health check.",
                )

            unloaded = tuple(self._unload_competing_models(target_model))
            loaded = self.list_loaded_models()
            now_loaded = loaded is not None and self._model_in_list(loaded, target_model)

            # Retry once only when failure looks like cold-load / model-swap contention
            # rather than a steady-state warm inference timeout.
            if not was_already_active or any(r.confirmed and r.attempted for r in unloaded):
                kind = "model_load_delay" if now_loaded or not was_already_active else "memory_contention"
                return RecoveryDecision(
                    should_retry=True,
                    failure_kind=kind,
                    reason=(
                        "Timeout likely occurred during cold model load or model switching; "
                        "retrying once with competing models cleared."
                    ),
                    unloaded_models=unloaded,
                )

            return RecoveryDecision(
                should_retry=False,
                failure_kind="inference_timeout",
                reason="Model was already warm and exceeded generation timeout.",
                unloaded_models=unloaded,
            )

    def close(self) -> None:
        """Close the HTTP session owned by this resource manager (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._active_model = None
            self._active_role = None
            self._known_models.clear()
            if self._owns_session and self._session is not None:
                self._session.close()
