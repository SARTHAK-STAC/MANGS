"""Benchmarking and timing CLI for ZENO Vision single-shot and persistent hybrid pipelines."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - exercised via fallback tests
    psutil = None  # type: ignore[assignment]

from vision import camera as camera_mod
from vision import hybrid as hybrid_mod
from vision import scene as scene_mod
from vision.camera import CameraFrame
from vision.hybrid import HybridSceneAnalyzer, HybridSceneResult, analyze_camera_hybrid
from vision.scene import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_SCENE_PROMPT,
    DEFAULT_VISION_MODEL,
)

TIMING_FIELDS: tuple[str, ...] = (
    "camera_open_ms",
    "camera_capture_ms",
    "yolo_ms",
    "vlm_ms",
    "total_ms",
    "model_load_ms",
)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Validated configuration for a ZENO Vision benchmark run."""

    mode: str
    requests: int
    camera_index: int
    width: int
    height: int
    yolo_model: str
    confidence: float
    image_size: int
    device: str
    vision_model: str
    host: str
    question: str
    warmup: bool
    continue_on_error: bool
    max_image_dim: int | None
    output_path: str | None
    print_json: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark configuration to a JSON-compatible dict."""
        return {
            "mode": self.mode,
            "requests": self.requests,
            "camera_index": self.camera_index,
            "width": self.width,
            "height": self.height,
            "yolo_model": self.yolo_model,
            "confidence": self.confidence,
            "image_size": self.image_size,
            "device": self.device,
            "vision_model": self.vision_model,
            "host": self.host,
            "question": self.question,
            "warmup": self.warmup,
            "continue_on_error": self.continue_on_error,
            "max_image_dim": self.max_image_dim,
            "output_path": self.output_path,
        }


def _collect_memory_fallback() -> dict[str, Any]:
    """Collect best-effort memory metrics without psutil when unavailable."""
    used_pct: float | None = None
    avail_gb: float | None = None
    rss_mb: float | None = None
    source = "unavailable"

    if os.name == "nt":  # pragma: no cover - OS-specific fallback
        try:
            import ctypes
            from ctypes import wintypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                used_pct = float(stat.dwMemoryLoad)
                avail_gb = round(stat.ullAvailPhys / (1024**3), 3)
                source = "stdlib_fallback"
        except Exception:
            pass

    return {
        "process_rss_mb": rss_mb,
        "process_uss_mb": None,
        "system_ram_used_pct": used_pct,
        "system_available_gb": avail_gb,
        "source": source,
    }


def collect_memory_snapshot() -> dict[str, Any]:
    """Capture current process and system RAM metrics using psutil or a safe fallback."""
    if psutil is None:
        return _collect_memory_fallback()

    rss_mb: float | None = None
    uss_mb: float | None = None
    used_pct: float | None = None
    avail_gb: float | None = None

    try:
        proc = psutil.Process(os.getpid())
        rss_mb = round(proc.memory_info().rss / (1024**2), 2)
        try:
            uss_mb = round(proc.memory_full_info().uss / (1024**2), 2)
        except Exception:
            uss_mb = None
    except Exception:
        rss_mb = None
        uss_mb = None

    try:
        vm = psutil.virtual_memory()
        used_pct = round(float(vm.percent), 1)
        avail_gb = round(vm.available / (1024**3), 3)
    except Exception:
        used_pct = None
        avail_gb = None

    source = "psutil" if any(v is not None for v in (rss_mb, uss_mb, used_pct, avail_gb)) else "unavailable"
    return {
        "process_rss_mb": rss_mb,
        "process_uss_mb": uss_mb,
        "system_ram_used_pct": used_pct,
        "system_available_gb": avail_gb,
        "source": source,
    }


@contextlib.contextmanager
def _observe_request_timings(
    extra_session: Any = None,
) -> Iterator[dict[str, float | None]]:
    """Non-invasively record camera open/capture and Ollama load duration for one request."""
    observed: dict[str, float | None] = {
        "camera_open_ms": None,
        "camera_capture_ms": None,
        "model_load_ms": None,
    }

    orig_hybrid_cam = hybrid_mod.WebcamCamera
    orig_hybrid_desc = hybrid_mod.SceneDescriber
    orig_scene_session_cls = scene_mod.requests.Session
    wrapped_sessions: list[tuple[Any, Any]] = []

    def _make_wrapped_post(orig_post: Any) -> Any:
        def wrapped_post(*args: Any, **kwargs: Any) -> Any:
            resp = orig_post(*args, **kwargs)
            orig_json = getattr(resp, "json", None)
            if callable(orig_json):
                def wrapped_json(*jargs: Any, **jkwargs: Any) -> Any:
                    data = orig_json(*jargs, **jkwargs)
                    if isinstance(data, dict) and data.get("load_duration") is not None:
                        try:
                            observed["model_load_ms"] = float(data["load_duration"]) / 1e6
                        except (TypeError, ValueError):
                            pass
                    return data

                resp.json = wrapped_json
            return resp

        return wrapped_post

    def _wrap_session(session: Any) -> Any:
        if session is None or not hasattr(session, "post"):
            return session
        if not any(s is session for s, _ in wrapped_sessions):
            orig_post = session.post
            session.post = _make_wrapped_post(orig_post)
            wrapped_sessions.append((session, orig_post))
        return session

    def _wrap_camera(cam: Any) -> Any:
        orig_open = cam.open
        orig_read = cam.read_frame

        def wrapped_open(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return orig_open(*args, **kwargs)
            finally:
                observed["camera_open_ms"] = (time.perf_counter() - t0) * 1000.0
                init_frame = getattr(cam, "initial_frame", None)
                if isinstance(init_frame, CameraFrame) and init_frame.capture_ms > 0.0:
                    observed["camera_capture_ms"] = float(init_frame.capture_ms)

        def wrapped_read(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            frame = orig_read(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(frame, CameraFrame) and frame.capture_ms > 0.0:
                observed["camera_capture_ms"] = float(frame.capture_ms)
            else:
                observed["camera_capture_ms"] = elapsed_ms
            return frame

        cam.open = wrapped_open
        cam.read_frame = wrapped_read
        return cam

    if extra_session is not None:
        _wrap_session(extra_session)

    def hooked_cam(*args: Any, **kwargs: Any) -> Any:
        return _wrap_camera(orig_hybrid_cam(*args, **kwargs))

    def hooked_desc(*args: Any, **kwargs: Any) -> Any:
        desc = orig_hybrid_desc(*args, **kwargs)
        _wrap_session(getattr(desc, "_session", None))
        return desc

    def hooked_session(*args: Any, **kwargs: Any) -> Any:
        return _wrap_session(orig_scene_session_cls(*args, **kwargs))

    hybrid_mod.WebcamCamera = hooked_cam  # type: ignore[assignment]
    hybrid_mod.SceneDescriber = hooked_desc  # type: ignore[assignment]
    scene_mod.requests.Session = hooked_session  # type: ignore[assignment,misc]
    try:
        yield observed
    finally:
        for sess_obj, orig_post in reversed(wrapped_sessions):
            sess_obj.post = orig_post
        hybrid_mod.WebcamCamera = orig_hybrid_cam  # type: ignore[assignment]
        hybrid_mod.SceneDescriber = orig_hybrid_desc  # type: ignore[assignment]
        scene_mod.requests.Session = orig_scene_session_cls  # type: ignore[assignment,misc]


def _round_optional(value: float | None, digits: int = 2) -> float | None:
    """Round a numeric metric cleanly while keeping None intact."""
    return None if value is None else round(float(value), digits)


def _metric_summary(values: list[float]) -> dict[str, Any]:
    """Compute count, average, median, min, and max for a list of non-None timings."""
    if not values:
        return {
            "count": 0,
            "avg_ms": None,
            "median_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    return {
        "count": len(values),
        "avg_ms": round(statistics.mean(values), 2),
        "median_ms": round(statistics.median(values), 2),
        "min_ms": round(min(values), 2),
        "max_ms": round(max(values), 2),
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build latency summary statistics over measured request records."""
    ok_records = [r for r in records if r["status"] == "ok"]
    failed_records = [r for r in records if r["status"] != "ok"]

    timing_stats = {
        field: _metric_summary(
            [float(r[field]) for r in ok_records if r.get(field) is not None]
        )
        for field in TIMING_FIELDS
    }

    first_ok = ok_records[0] if ok_records else None
    subsequent_ok = ok_records[1:] if len(ok_records) > 1 else []

    first_summary = (
        {field: first_ok.get(field) for field in TIMING_FIELDS}
        if first_ok is not None
        else None
    )
    subsequent_summary = (
        {
            field: _metric_summary(
                [float(r[field]) for r in subsequent_ok if r.get(field) is not None]
            )
            for field in TIMING_FIELDS
        }
        if subsequent_ok
        else None
    )

    return {
        "total_requests": len(records),
        "successful_requests": len(ok_records),
        "failed_requests": len(failed_records),
        "metrics": timing_stats,
        "first_request": first_summary,
        "subsequent_requests": subsequent_summary,
    }


def _execute_timed_request(
    mode: str,
    request_index: int,
    run_fn: Callable[[], HybridSceneResult],
    session_to_wrap: Any = None,
) -> dict[str, Any]:
    """Execute one request sequentially, recording timing, metadata, memory, and any error."""
    with _observe_request_timings(extra_session=session_to_wrap) as observed:
        t_start = time.perf_counter()
        error_msg: str | None = None
        result: HybridSceneResult | None = None
        try:
            result = run_fn()
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
        total_ms = (time.perf_counter() - t_start) * 1000.0

    mem_after = collect_memory_snapshot()
    return {
        "mode": mode,
        "request_index": request_index,
        "status": "ok" if error_msg is None else "error",
        "error": error_msg,
        "camera_open_ms": _round_optional(observed["camera_open_ms"]),
        "camera_capture_ms": _round_optional(observed["camera_capture_ms"]),
        "yolo_ms": _round_optional(result.yolo_ms if result is not None else None),
        "vlm_ms": _round_optional(result.vlm_ms if result is not None else None),
        "total_ms": round(total_ms, 2),
        "model_load_ms": _round_optional(observed["model_load_ms"]),
        "object_count": result.object_count if result is not None else None,
        "frame_width": result.frame_width if result is not None else None,
        "frame_height": result.frame_height if result is not None else None,
        "memory_after": mem_after,
    }


def _run_persistent_mode(config: BenchmarkConfig) -> dict[str, Any]:
    """Run optional warmup + N measured requests on one persistent HybridSceneAnalyzer."""
    mem_before = collect_memory_snapshot()
    warmup_record: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []
    cleanup_error: str | None = None

    analyzer: HybridSceneAnalyzer | None = None
    try:
        analyzer = HybridSceneAnalyzer(
            model_path=config.yolo_model,
            confidence=config.confidence,
            image_size=config.image_size,
            device=config.device,
            vision_model=config.vision_model,
            ollama_host=config.host,
            release_detector_after_detect=False,
            max_image_dim=config.max_image_dim,
        )
        session = getattr(getattr(analyzer, "describer", None), "_session", None)

        def invoke() -> HybridSceneResult:
            assert analyzer is not None
            return analyzer.analyze_camera(
                camera_index=config.camera_index,
                width=config.width,
                height=config.height,
                question=config.question,
            )

        if config.warmup:
            warmup_record = _execute_timed_request(
                "persistent", 0, invoke, session_to_wrap=session
            )
            if warmup_record["status"] == "ok" or config.continue_on_error:
                for idx in range(1, config.requests + 1):
                    rec = _execute_timed_request(
                        "persistent", idx, invoke, session_to_wrap=session
                    )
                    records.append(rec)
                    if rec["status"] != "ok" and not config.continue_on_error:
                        break
        else:
            for idx in range(1, config.requests + 1):
                rec = _execute_timed_request(
                    "persistent", idx, invoke, session_to_wrap=session
                )
                records.append(rec)
                if rec["status"] != "ok" and not config.continue_on_error:
                    break
    finally:
        if analyzer is not None:
            try:
                analyzer.close()
            except Exception as exc:
                cleanup_error = f"{type(exc).__name__}: {exc}"

    return _finalize_mode_report(
        "persistent", records, warmup_record, mem_before, cleanup_error
    )


def _run_single_shot_mode(config: BenchmarkConfig) -> dict[str, Any]:
    """Run optional warmup + N measured single-shot requests with fresh lifecycles."""
    mem_before = collect_memory_snapshot()
    warmup_record: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []

    def invoke() -> HybridSceneResult:
        kwargs: dict[str, Any] = {
            "camera_index": config.camera_index,
            "width": config.width,
            "height": config.height,
            "question": config.question,
            "model_path": config.yolo_model,
            "confidence": config.confidence,
            "image_size": config.image_size,
            "device": config.device,
            "vision_model": config.vision_model,
            "ollama_host": config.host,
        }
        if config.max_image_dim is not None:
            kwargs["max_image_dim"] = config.max_image_dim
        return analyze_camera_hybrid(**kwargs)

    if config.warmup:
        warmup_record = _execute_timed_request("single-shot", 0, invoke)
        if warmup_record["status"] != "ok" and not config.continue_on_error:
            return _finalize_mode_report(
                "single-shot", records, warmup_record, mem_before, None
            )

    for idx in range(1, config.requests + 1):
        rec = _execute_timed_request("single-shot", idx, invoke)
        records.append(rec)
        if rec["status"] != "ok" and not config.continue_on_error:
            break

    return _finalize_mode_report(
        "single-shot", records, warmup_record, mem_before, None
    )


def _finalize_mode_report(
    mode: str,
    records: list[dict[str, Any]],
    warmup_record: dict[str, Any] | None,
    mem_before: dict[str, Any],
    cleanup_error: str | None,
) -> dict[str, Any]:
    """Capture post-cleanup and post-GC memory and assemble the mode report."""
    mem_after_cleanup = collect_memory_snapshot()
    gc.collect()
    mem_after_gc = collect_memory_snapshot()

    errors = []
    if warmup_record is not None and warmup_record["status"] != "ok":
        errors.append(
            {"mode": mode, "request_index": "warmup", "error": warmup_record["error"]}
        )
    for rec in records:
        if rec["status"] != "ok":
            errors.append(
                {"mode": mode, "request_index": rec["request_index"], "error": rec["error"]}
            )
    if cleanup_error is not None:
        errors.append({"mode": mode, "request_index": "cleanup", "error": cleanup_error})

    return {
        "mode": mode,
        "warmup": warmup_record,
        "requests": records,
        "summary": summarize_records(records),
        "memory": {
            "before": mem_before,
            "after_cleanup": mem_after_cleanup,
            "after_gc": mem_after_gc,
        },
        "errors": errors,
    }


def _build_mode_comparison(
    persistent_report: dict[str, Any],
    single_shot_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare persistent vs. single-shot summary latencies and memory."""
    p_metrics = persistent_report["summary"]["metrics"]
    s_metrics = single_shot_report["summary"]["metrics"]

    latency_diff: dict[str, Any] = {}
    for field in TIMING_FIELDS:
        p_avg = p_metrics[field]["avg_ms"]
        s_avg = s_metrics[field]["avg_ms"]
        diff = None if (p_avg is None or s_avg is None) else round(s_avg - p_avg, 2)
        speedup = (
            round(s_avg / p_avg, 2)
            if (p_avg is not None and s_avg is not None and p_avg > 0)
            else None
        )
        latency_diff[field] = {
            "persistent_avg_ms": p_avg,
            "single_shot_avg_ms": s_avg,
            "single_shot_minus_persistent_ms": diff,
            "persistent_speedup_x": speedup,
        }

    p_first = persistent_report["summary"]["first_request"]
    s_first = single_shot_report["summary"]["first_request"]
    p_sub = persistent_report["summary"]["subsequent_requests"]
    s_sub = single_shot_report["summary"]["subsequent_requests"]

    return {
        "average_latency": latency_diff,
        "first_vs_subsequent_total_ms": {
            "persistent_first_ms": p_first["total_ms"] if p_first else None,
            "persistent_subsequent_avg_ms": p_sub["total_ms"]["avg_ms"] if p_sub else None,
            "single_shot_first_ms": s_first["total_ms"] if s_first else None,
            "single_shot_subsequent_avg_ms": s_sub["total_ms"]["avg_ms"] if s_sub else None,
        },
        "memory_after_gc": {
            "persistent": persistent_report["memory"]["after_gc"],
            "single_shot": single_shot_report["memory"]["after_gc"],
        },
    }


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    """Run the configured ZENO Vision benchmark and return a structured report."""
    overall_mem_before = collect_memory_snapshot()
    modes_to_run = (
        ("persistent", "single-shot") if config.mode == "both" else (config.mode,)
    )

    mode_reports: dict[str, dict[str, Any]] = {}
    try:
        for mode_name in modes_to_run:
            if mode_name == "persistent":
                mode_reports["persistent"] = _run_persistent_mode(config)
            else:
                mode_reports["single-shot"] = _run_single_shot_mode(config)
    finally:
        mem_after_cleanup = collect_memory_snapshot()
        gc.collect()
        mem_after_gc = collect_memory_snapshot()

    all_errors: list[dict[str, Any]] = []
    total_ok = 0
    total_attempted = 0
    for report in mode_reports.values():
        all_errors.extend(report["errors"])
        total_ok += report["summary"]["successful_requests"]
        total_attempted += report["summary"]["total_requests"]

    if all_errors and total_ok == 0:
        completion_status = "failed"
    elif all_errors:
        completion_status = "partial"
    else:
        completion_status = "completed"

    comparison = None
    if "persistent" in mode_reports and "single-shot" in mode_reports:
        comparison = _build_mode_comparison(
            mode_reports["persistent"], mode_reports["single-shot"]
        )

    return {
        "configuration": config.to_dict(),
        "status": completion_status,
        "modes": mode_reports,
        "comparison": comparison,
        "memory": {
            "before": overall_mem_before,
            "after_cleanup": mem_after_cleanup,
            "after_gc": mem_after_gc,
        },
        "errors": all_errors,
        "summary": {
            "modes_run": list(modes_to_run),
            "total_requests": total_attempted,
            "successful_requests": total_ok,
            "failed_requests": len(all_errors),
        },
    }


def _fmt_ms(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.1f}ms"


def _fmt_mem(snap: dict[str, Any]) -> str:
    rss = "n/a" if snap.get("process_rss_mb") is None else f"{snap['process_rss_mb']:.1f}MB RSS"
    uss = "" if snap.get("process_uss_mb") is None else f" / {snap['process_uss_mb']:.1f}MB USS"
    pct = "n/a" if snap.get("system_ram_used_pct") is None else f"{snap['system_ram_used_pct']:.1f}%"
    avail = "n/a" if snap.get("system_available_gb") is None else f"{snap['system_available_gb']:.2f}GB free"
    return f"{rss}{uss} | sys {pct} ({avail})"


def format_terminal_report(report: dict[str, Any]) -> str:
    """Format a structured benchmark report for readable terminal display."""
    cfg = report["configuration"]
    lines: list[str] = [
        "=== ZENO Vision Benchmark Report ===",
        (
            f"Config: mode={cfg['mode']} | requests={cfg['requests']} | warmup={cfg['warmup']} | "
            f"cam={cfg['camera_index']} ({cfg['width']}x{cfg['height']}) | "
            f"yolo={cfg['yolo_model']} | vlm={cfg['vision_model']}"
        ),
        f"Status: {report['status']} | Overall Mem Before: {_fmt_mem(report['memory']['before'])}",
    ]

    for mode_name, mode_rep in report["modes"].items():
        lines.append("")
        lines.append(f"--- Mode: {mode_name} ---")
        if mode_rep["warmup"] is not None:
            w = mode_rep["warmup"]
            lines.append(
                f"  [warmup] status={w['status']} | total={_fmt_ms(w['total_ms'])} | "
                f"open={_fmt_ms(w['camera_open_ms'])} | cap={_fmt_ms(w['camera_capture_ms'])} | "
                f"yolo={_fmt_ms(w['yolo_ms'])} | vlm={_fmt_ms(w['vlm_ms'])} | load={_fmt_ms(w['model_load_ms'])}"
            )

        for r in mode_rep["requests"]:
            line = (
                f"  [req {r['request_index']}] status={r['status']} | total={_fmt_ms(r['total_ms'])} | "
                f"open={_fmt_ms(r['camera_open_ms'])} | cap={_fmt_ms(r['camera_capture_ms'])} | "
                f"yolo={_fmt_ms(r['yolo_ms'])} | vlm={_fmt_ms(r['vlm_ms'])} | "
                f"load={_fmt_ms(r['model_load_ms'])} | mem=({_fmt_mem(r['memory_after'])})"
            )
            if r["error"]:
                line += f" | error={r['error']}"
            lines.append(line)

        summary = mode_rep["summary"]
        lines.append(
            f"  Summary: ok={summary['successful_requests']}/{summary['total_requests']} | "
            f"failed={summary['failed_requests']}"
        )
        for field in TIMING_FIELDS:
            s = summary["metrics"][field]
            lines.append(
                f"    {field}: avg={_fmt_ms(s['avg_ms'])}, median={_fmt_ms(s['median_ms'])}, "
                f"min={_fmt_ms(s['min_ms'])}, max={_fmt_ms(s['max_ms'])} (n={s['count']})"
            )

        if summary["first_request"] is not None:
            first_tot = summary["first_request"]["total_ms"]
            sub_tot = (
                summary["subsequent_requests"]["total_ms"]["avg_ms"]
                if summary["subsequent_requests"]
                else None
            )
            first_yolo = summary["first_request"]["yolo_ms"]
            sub_yolo = (
                summary["subsequent_requests"]["yolo_ms"]["avg_ms"]
                if summary["subsequent_requests"]
                else None
            )
            lines.append(
                f"  First vs Subsequent: total first={_fmt_ms(first_tot)} vs avg subsequent={_fmt_ms(sub_tot)} | "
                f"yolo first={_fmt_ms(first_yolo)} vs avg subsequent={_fmt_ms(sub_yolo)}"
            )

        mem_m = mode_rep["memory"]
        lines.append(f"  Memory before:        {_fmt_mem(mem_m['before'])}")
        lines.append(f"  Memory after cleanup: {_fmt_mem(mem_m['after_cleanup'])}")
        lines.append(f"  Memory after GC:      {_fmt_mem(mem_m['after_gc'])}")

    if report.get("comparison") is not None:
        comp = report["comparison"]
        lines.append("")
        lines.append("--- Persistent vs Single-Shot Comparison ---")
        for field in ("total_ms", "yolo_ms", "vlm_ms", "camera_open_ms"):
            c = comp["average_latency"][field]
            spd = "n/a" if c["persistent_speedup_x"] is None else f"{c['persistent_speedup_x']:.2f}x"
            lines.append(
                f"  {field}: persistent={_fmt_ms(c['persistent_avg_ms'])} vs "
                f"single-shot={_fmt_ms(c['single_shot_avg_ms'])} (speedup {spd})"
            )

    if report["errors"]:
        lines.append("")
        lines.append("--- Failed Requests / Errors ---")
        for err in report["errors"]:
            lines.append(f"  [{err['mode']} #{err['request_index']}] {err['error']}")

    lines.append("")
    lines.append(f"Overall After GC Mem: {_fmt_mem(report['memory']['after_gc'])}")
    return "\n".join(lines)


def _positive_int(raw: str, name: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be an integer, got {raw!r}.") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{name} must be > 0, got {value}.")
    return value


def _non_negative_int(raw: str, name: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"{name} must be >= 0, got {value}.")
    return value


def parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    """Parse and validate CLI arguments for the ZENO Vision benchmark tool."""
    parser = argparse.ArgumentParser(
        description="ZENO Vision V2.0 — Benchmark single-shot and persistent hybrid vision pipelines."
    )
    parser.add_argument(
        "--mode",
        choices=("persistent", "single-shot", "both"),
        default="persistent",
        help="Execution lifecycle to benchmark (default: persistent).",
    )
    parser.add_argument(
        "--requests",
        type=lambda s: _positive_int(s, "--requests"),
        default=3,
        help="Number of measured requests per mode (default: 3).",
    )
    parser.add_argument(
        "--camera-index",
        "--index",
        dest="camera_index",
        type=lambda s: _non_negative_int(s, "--camera-index"),
        default=0,
        help="Camera device index (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=lambda s: _positive_int(s, "--width"),
        default=1280,
        help="Requested camera capture width (default: 1280).",
    )
    parser.add_argument(
        "--height",
        type=lambda s: _positive_int(s, "--height"),
        default=720,
        help="Requested camera capture height (default: 720).",
    )
    parser.add_argument(
        "--model",
        "--vision-model",
        dest="vision_model",
        type=str,
        default=os.getenv("ZENO_VISION_MODEL", DEFAULT_VISION_MODEL),
        help=f"Ollama vision model name (default: {DEFAULT_VISION_MODEL}).",
    )
    parser.add_argument(
        "--question",
        "--prompt",
        dest="question",
        type=str,
        default=DEFAULT_SCENE_PROMPT,
        help="Visual question sent to the hybrid pipeline.",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Run one uncounted warmup request before measured iterations.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining requests if a request fails (default: stop on first failure).",
    )
    parser.add_argument(
        "--output",
        "--json-out",
        dest="output",
        type=str,
        default=None,
        help="Optional path to save the full benchmark JSON report.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON report to stdout instead of the text summary.",
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default="yolo11n.pt",
        help="YOLO model weights path/name (default: yolo11n.pt).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.40,
        help="YOLO minimum detection confidence in (0.0, 1.0] (default: 0.40).",
    )
    parser.add_argument(
        "--image-size",
        type=lambda s: _positive_int(s, "--image-size"),
        default=640,
        help="YOLO inference image size (default: 640).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="YOLO inference device (default: cpu).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("ZENO_OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
        help=f"Local Ollama server URL (default: {DEFAULT_OLLAMA_HOST}).",
    )
    parser.add_argument(
        "--max-image-dim",
        type=lambda s: _positive_int(s, "--max-image-dim"),
        default=None,
        help="Optional max longest-edge size for VLM JPEG encoding (default: unscaled).",
    )

    args = parser.parse_args(argv)

    vision_model = args.vision_model.strip()
    if not vision_model:
        parser.error("--model must be a non-empty string.")
    question = args.question.strip()
    if not question:
        parser.error("--question must be a non-empty string.")
    yolo_model = args.yolo_model.strip()
    if not yolo_model:
        parser.error("--yolo-model must be a non-empty string.")
    host = args.host.strip().rstrip("/")
    if not host:
        parser.error("--host must be a non-empty string.")
    if not (0.0 < args.confidence <= 1.0):
        parser.error("--confidence must be in (0.0, 1.0].")
    output_path = args.output.strip() if args.output is not None else None
    if output_path == "":
        parser.error("--output must be a non-empty path when provided.")

    return BenchmarkConfig(
        mode=args.mode,
        requests=args.requests,
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        yolo_model=yolo_model,
        confidence=float(args.confidence),
        image_size=args.image_size,
        device=args.device.strip() or "cpu",
        vision_model=vision_model,
        host=host,
        question=question,
        warmup=bool(args.warmup),
        continue_on_error=bool(args.continue_on_error),
        max_image_dim=args.max_image_dim,
        output_path=output_path,
        print_json=bool(args.json),
    )


def save_report_json(report: dict[str, Any], output_path: str) -> Path:
    """Write benchmark JSON report to disk, creating parent directories if needed."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return dest


def main(argv: list[str] | None = None) -> int:
    """Run the ZENO Vision benchmark CLI, print report, optionally save JSON, and exit."""
    config = parse_args(argv)

    try:
        report = run_benchmark(config)
    except KeyboardInterrupt:
        print("\nBenchmark cancelled by user.", file=sys.stderr)
        return 1

    if config.output_path is not None:
        try:
            saved = save_report_json(report, config.output_path)
            if not config.print_json:
                print(f"Saved JSON report to: {saved}")
        except OSError as exc:
            print(f"Failed to write JSON report '{config.output_path}': {exc}", file=sys.stderr)
            return 1

    if config.print_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_terminal_report(report))

    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
