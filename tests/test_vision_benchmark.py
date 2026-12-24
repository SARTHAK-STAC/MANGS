"""Unit tests for ZENO Vision Stage 5 benchmarking tool (mocked camera, YOLO, and Ollama)."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import vision_benchmark
from vision import camera as cam_mod
from vision import hybrid as hybrid_mod
from vision import scene as scene_mod
from vision.camera import CameraError, CameraFrame
from vision.detector import DetectionError
from vision.scene import DEFAULT_SCENE_PROMPT, DEFAULT_VISION_MODEL


_REAL_SESSION_CLS = requests.Session


class TestVisionBenchmark(unittest.TestCase):
    @staticmethod
    def _mock_yolo_model(label: str = "person") -> MagicMock:
        boxes = MagicMock()
        boxes.xyxy = np.array([[10, 20, 100, 200]])
        boxes.conf = np.array([0.91])
        boxes.cls = np.array([0])
        result = MagicMock()
        result.boxes = boxes
        result.names = {0: label}
        model = MagicMock()
        model.predict.return_value = [result]
        return model

    @staticmethod
    def _mock_session_factory(load_durations_ns: list[int | None] | None = None):
        sessions: list[MagicMock] = []
        call_idx = [0]

        def factory(*_args, **_kwargs):
            sess = MagicMock(spec=_REAL_SESSION_CLS)
            tag_resp = MagicMock()
            tag_resp.json.return_value = {
                "models": [{"name": "qwen3-vl:4b"}, {"name": "qwen3-vl:2b"}]
            }
            tag_resp.raise_for_status.return_value = None
            sess.get.return_value = tag_resp

            def post_fn(*_pargs, **_pkwargs):
                i = call_idx[0]
                call_idx[0] += 1
                resp = MagicMock()
                payload: dict = {"message": {"content": f"Scene answer {i + 1}."}}
                if load_durations_ns is not None and i < len(load_durations_ns):
                    if load_durations_ns[i] is not None:
                        payload["load_duration"] = load_durations_ns[i]
                resp.json.return_value = payload
                resp.raise_for_status.return_value = None
                return resp

            sess.post.side_effect = post_fn
            sessions.append(sess)
            return sess

        return factory, sessions

    def test_cli_argument_parsing_and_validation(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            cfg = vision_benchmark.parse_args([])
        self.assertEqual(cfg.mode, "persistent")
        self.assertEqual(cfg.requests, 3)
        self.assertEqual(cfg.camera_index, 0)
        self.assertEqual((cfg.width, cfg.height), (1280, 720))
        self.assertEqual(cfg.vision_model, DEFAULT_VISION_MODEL)
        self.assertEqual(cfg.question, DEFAULT_SCENE_PROMPT)
        self.assertFalse(cfg.warmup)
        self.assertFalse(cfg.continue_on_error)
        self.assertIsNone(cfg.output_path)

        custom = vision_benchmark.parse_args(
            [
                "--mode",
                "both",
                "--requests",
                "5",
                "--camera-index",
                "2",
                "--width",
                "1920",
                "--height",
                "1080",
                "--model",
                "qwen3-vl:2b",
                "--question",
                "What is on my desk?",
                "--warmup",
                "--continue-on-error",
                "--max-image-dim",
                "640",
                "--output",
                "out/bench.json",
            ]
        )
        self.assertEqual(custom.mode, "both")
        self.assertEqual(custom.requests, 5)
        self.assertEqual(custom.camera_index, 2)
        self.assertEqual((custom.width, custom.height), (1920, 1080))
        self.assertEqual(custom.vision_model, "qwen3-vl:2b")
        self.assertEqual(custom.question, "What is on my desk?")
        self.assertTrue(custom.warmup)
        self.assertTrue(custom.continue_on_error)
        self.assertEqual(custom.max_image_dim, 640)
        self.assertEqual(custom.output_path, "out/bench.json")

        for bad_argv in (
            ["--mode", "invalid"],
            ["--requests", "0"],
            ["--requests", "-2"],
            ["--camera-index", "-1"],
            ["--width", "0"],
            ["--height", "-5"],
            ["--model", "   "],
            ["--question", "   "],
            ["--confidence", "1.5"],
            ["--max-image-dim", "0"],
            ["--output", ""],
        ):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                vision_benchmark.parse_args(bad_argv)

    def test_persistent_vs_single_shot_counts_timings_and_json_output(self) -> None:
        frame_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        caps: list[MagicMock] = []

        def open_cap(_idx):
            cap = MagicMock()
            cap.isOpened.return_value = True
            cap.read.return_value = (True, frame_img)
            caps.append(cap)
            return cap

        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4
        fake_yolo = self._mock_yolo_model()
        sess_factory, sessions = self._mock_session_factory(
            # warmup + 3 persistent + 1 warmup + 3 single-shot (last without load_duration)
            [5_000_000_000, 12_000_000, 10_000_000, 11_000_000, 4_000_000_000, 15_000_000, 14_000_000, None]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "nested" / "bench.json"
            out = io.StringIO()
            with patch("ultralytics.YOLO", return_value=fake_yolo) as mock_yolo_cls, patch.object(
                cam_mod, "cv2", fake_cv2
            ), patch.object(cam_mod, "_open_capture", side_effect=open_cap), patch.object(
                scene_mod.requests, "Session", side_effect=sess_factory
            ), contextlib.redirect_stdout(out):
                rc = vision_benchmark.main(
                    [
                        "--mode",
                        "both",
                        "--requests",
                        "3",
                        "--warmup",
                        "--model",
                        "qwen3-vl:2b",
                        "--output",
                        str(json_path),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertTrue(json_path.exists())
            parsed = json.loads(json_path.read_text(encoding="utf-8"))

        # Verify request counts (warmup excluded from measured summary)
        self.assertEqual(parsed["status"], "completed")
        self.assertEqual(parsed["configuration"]["vision_model"], "qwen3-vl:2b")
        p_mode = parsed["modes"]["persistent"]
        s_mode = parsed["modes"]["single-shot"]
        self.assertIsNotNone(p_mode["warmup"])
        self.assertEqual(len(p_mode["requests"]), 3)
        self.assertEqual(p_mode["summary"]["successful_requests"], 3)
        self.assertEqual(len(s_mode["requests"]), 3)
        self.assertEqual(s_mode["summary"]["successful_requests"], 3)

        # Persistent initialized YOLO ONCE; single-shot initialized YOLO 4 times (1 warmup + 3 measured)
        self.assertEqual(mock_yolo_cls.call_count, 5)
        # Total sessions: 1 persistent + 4 single-shot, every session & camera released
        self.assertEqual(len(sessions), 5)
        for sess in sessions:
            sess.close.assert_called_once()
        self.assertEqual(len(caps), 8)
        for cap in caps:
            cap.release.assert_called_once()

        # Verify Ollama load_duration extraction vs None when unavailable (never 0.0)
        self.assertAlmostEqual(p_mode["warmup"]["model_load_ms"], 5000.0, places=2)
        self.assertAlmostEqual(p_mode["requests"][0]["model_load_ms"], 12.0, places=2)
        self.assertIsNone(s_mode["requests"][2]["model_load_ms"])
        self.assertEqual(s_mode["summary"]["metrics"]["model_load_ms"]["count"], 2)

        # Verify camera open/capture recorded (not fabricated 0.0), first vs subsequent, and comparison
        self.assertIsNotNone(p_mode["requests"][0]["camera_open_ms"])
        self.assertIsNotNone(p_mode["summary"]["first_request"])
        self.assertIsNotNone(p_mode["summary"]["subsequent_requests"])
        self.assertIn("average_latency", parsed["comparison"])
        self.assertIn("Persistent vs Single-Shot Comparison", out.getvalue())

        # Hooks always restored cleanly after run
        self.assertIs(hybrid_mod.WebcamCamera, cam_mod.WebcamCamera)
        self.assertIs(hybrid_mod.SceneDescriber, scene_mod.SceneDescriber)

    def test_timing_aggregation_math_and_unavailable_fields(self) -> None:
        records = [
            {
                "mode": "persistent",
                "request_index": 1,
                "status": "ok",
                "error": None,
                "camera_open_ms": 100.0,
                "camera_capture_ms": 20.0,
                "yolo_ms": 300.0,
                "vlm_ms": 1000.0,
                "total_ms": 1450.0,
                "model_load_ms": None,
            },
            {
                "mode": "persistent",
                "request_index": 2,
                "status": "ok",
                "error": None,
                "camera_open_ms": 80.0,
                "camera_capture_ms": 10.0,
                "yolo_ms": 50.0,
                "vlm_ms": 500.0,
                "total_ms": 650.0,
                "model_load_ms": None,
            },
            {
                "mode": "persistent",
                "request_index": 3,
                "status": "ok",
                "error": None,
                "camera_open_ms": 90.0,
                "camera_capture_ms": 15.0,
                "yolo_ms": 60.0,
                "vlm_ms": 700.0,
                "total_ms": 880.0,
                "model_load_ms": None,
            },
        ]
        summary = vision_benchmark.summarize_records(records)
        tot = summary["metrics"]["total_ms"]
        self.assertEqual(tot["count"], 3)
        self.assertEqual(tot["min_ms"], 650.0)
        self.assertEqual(tot["max_ms"], 1450.0)
        self.assertEqual(tot["median_ms"], 880.0)
        self.assertAlmostEqual(tot["avg_ms"], 993.33, places=2)

        self.assertEqual(summary["metrics"]["model_load_ms"]["count"], 0)
        self.assertIsNone(summary["metrics"]["model_load_ms"]["avg_ms"])
        self.assertEqual(summary["first_request"]["yolo_ms"], 300.0)
        self.assertEqual(summary["subsequent_requests"]["yolo_ms"]["avg_ms"], 55.0)

    def test_memory_measurement_fallback_without_psutil(self) -> None:
        with patch.object(vision_benchmark, "psutil", None):
            snap = vision_benchmark.collect_memory_snapshot()
        self.assertIn(snap["source"], ("stdlib_fallback", "unavailable"))
        self.assertIsNone(snap["process_rss_mb"])
        self.assertIsNone(snap["process_uss_mb"])
        formatted = vision_benchmark._fmt_mem(snap)
        self.assertIn("n/a", formatted)
        self.assertIn("sys", formatted)

        # Also test full unavailable fallback when OS status query fails
        with patch.object(vision_benchmark, "psutil", None), patch.object(
            vision_benchmark.os, "name", "posix"
        ):
            unavail = vision_benchmark.collect_memory_snapshot()
        self.assertEqual(unavail["source"], "unavailable")
        self.assertIsNone(unavail["system_ram_used_pct"])
        self.assertEqual(vision_benchmark._fmt_mem(unavail), "n/a | sys n/a (n/a)")

    def test_failed_request_stop_continue_and_cleanup(self) -> None:
        frame_img = np.zeros((480, 640, 3), dtype=np.uint8)
        caps: list[MagicMock] = []

        def open_cap(_idx):
            cap = MagicMock()
            cap.isOpened.return_value = True
            cap.read.return_value = (True, frame_img)
            caps.append(cap)
            return cap

        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4

        # 1. Stop on error (default): request 2 fails YOLO -> stops immediately, cleans up camera & session
        yolo_boxes = MagicMock()
        yolo_boxes.xyxy = np.array([[0, 0, 50, 50]])
        yolo_boxes.conf = np.array([0.8])
        yolo_boxes.cls = np.array([0])
        ok_res = MagicMock()
        ok_res.boxes = yolo_boxes
        ok_res.names = {0: "cup"}

        fake_yolo_stop = MagicMock()
        fake_yolo_stop.predict.side_effect = [[ok_res], RuntimeError("YOLO fail #2"), [ok_res]]
        sess_factory, sessions_stop = self._mock_session_factory()

        with tempfile.TemporaryDirectory() as tmpdir:
            stop_json = Path(tmpdir) / "stop.json"
            out_stop = io.StringIO()
            with patch("ultralytics.YOLO", return_value=fake_yolo_stop), patch.object(
                cam_mod, "cv2", fake_cv2
            ), patch.object(cam_mod, "_open_capture", side_effect=open_cap), patch.object(
                scene_mod.requests, "Session", side_effect=sess_factory
            ), contextlib.redirect_stdout(out_stop):
                rc_stop = vision_benchmark.main(
                    ["--mode", "persistent", "--requests", "3", "--output", str(stop_json)]
                )
            self.assertEqual(rc_stop, 1)
            stop_report = json.loads(stop_json.read_text(encoding="utf-8"))

        self.assertEqual(stop_report["status"], "partial")
        self.assertEqual(len(stop_report["modes"]["persistent"]["requests"]), 2)
        self.assertEqual(stop_report["modes"]["persistent"]["summary"]["successful_requests"], 1)
        self.assertEqual(stop_report["modes"]["persistent"]["summary"]["failed_requests"], 1)
        self.assertIn("DetectionError", stop_report["errors"][0]["error"])
        sessions_stop[0].close.assert_called_once()
        for cap in caps:
            cap.release.assert_called_once()

        # 2. --continue-on-error: continues through request 3 after camera failure on request 1
        caps.clear()
        bad_cap = MagicMock()
        bad_cap.isOpened.return_value = False
        good_cap = MagicMock()
        good_cap.isOpened.return_value = True
        good_cap.read.return_value = (True, frame_img)
        fake_yolo_cont = self._mock_yolo_model()
        sess_factory_cont, sessions_cont = self._mock_session_factory()

        with patch("ultralytics.YOLO", return_value=fake_yolo_cont), patch.object(
            cam_mod, "cv2", fake_cv2
        ), patch.object(cam_mod, "_open_capture", side_effect=[bad_cap, good_cap, good_cap]), patch.object(
            scene_mod.requests, "Session", side_effect=sess_factory_cont
        ):
            cfg_cont = vision_benchmark.parse_args(
                ["--mode", "persistent", "--requests", "3", "--continue-on-error"]
            )
            cont_report = vision_benchmark.run_benchmark(cfg_cont)

        self.assertEqual(cont_report["status"], "partial")
        reqs = cont_report["modes"]["persistent"]["requests"]
        self.assertEqual([r["status"] for r in reqs], ["error", "ok", "ok"])
        self.assertIn("CameraError", reqs[0]["error"])
        bad_cap.release.assert_called_once()
        good_cap.release.assert_called()
        sessions_cont[0].close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
