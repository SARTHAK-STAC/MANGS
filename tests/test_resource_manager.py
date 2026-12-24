"""Unit tests for Stage 9 resource-aware Ollama model orchestration and timeout recovery."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests

MANGS_DIR = Path(__file__).resolve().parents[1]
if str(MANGS_DIR) not in sys.path:
    sys.path.insert(0, str(MANGS_DIR))

import brain
import resource_manager
from resource_manager import MemorySnapshot, OllamaResourceManager, ResourcePolicy
from vision import camera as cam_mod
from vision import scene as scene_mod
from vision.router import VisionRouter

_REAL_SESSION_CLS = requests.Session


def _mock_resp(payload: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


class TestOllamaResourceManager(unittest.TestCase):
    def test_initialization_is_lazy_with_no_preloading_or_camera(self) -> None:
        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        with patch.object(cam_mod, "_open_capture") as mock_open:
            mgr = OllamaResourceManager(session=rm_sess)
            self.assertIsNone(mgr.active_model)
            self.assertIsNone(mgr.active_role)
            self.assertFalse(mgr.is_closed)
            rm_sess.get.assert_not_called()
            rm_sess.post.assert_not_called()
            mock_open.assert_not_called()
            mgr.close()
            # Injected session owned by caller stays unclosed
            rm_sess.close.assert_not_called()

    def test_consecutive_same_model_reused_without_unload(self) -> None:
        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess.get.return_value = _mock_resp({"models": []})
        mgr = OllamaResourceManager(session=rm_sess)

        with patch.object(
            mgr,
            "read_system_memory",
            return_value=MemorySnapshot(available_gb=3.0, used_pct=80.0, source="psutil"),
        ):
            p1 = mgr.prepare_for_model("qwen3:4b", role="conversational")
            p2 = mgr.prepare_for_model("qwen3:4b", role="conversational")
            p3 = mgr.prepare_for_model("qwen3:4b", role="conversational")

        self.assertFalse(p1.was_already_active)
        self.assertTrue(p2.was_already_active)
        self.assertEqual(p2.action, "reused_active")
        self.assertTrue(p3.was_already_active)
        rm_sess.post.assert_not_called()
        # Only initial check ran; consecutive calls skipped redundant /api/ps polling
        self.assertEqual(rm_sess.get.call_count, 1)

    def test_confirmed_and_failed_unload_and_idempotency(self) -> None:
        # 1. Confirmed unload (pre-loaded -> unload POST -> confirmed empty /api/ps)
        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess.get.side_effect = [
            _mock_resp({"models": [{"name": "qwen3:4b", "size": 3000 * 1048576}]}),
            _mock_resp({"models": []}),
            # Second call checks /api/ps -> already absent -> idempotent
            _mock_resp({"models": []}),
        ]
        rm_sess.post.return_value = _mock_resp({"model": "qwen3:4b", "done": True, "done_reason": "unload"})

        mgr = OllamaResourceManager(session=rm_sess)
        rep1 = mgr.unload_model("qwen3:4b")
        self.assertTrue(rep1.attempted)
        self.assertTrue(rep1.confirmed)
        self.assertEqual(rep1.status, "unloaded")

        rep2 = mgr.unload_model("qwen3:4b")
        self.assertFalse(rep2.attempted)
        self.assertTrue(rep2.confirmed)
        self.assertEqual(rep2.status, "already_unloaded")
        self.assertEqual(rm_sess.post.call_count, 1)

        # 2. Failed unload if HTTP fails or model remains resident in /api/ps -> never claims confirmed
        rm_fail = MagicMock(spec=_REAL_SESSION_CLS)
        rm_fail.get.side_effect = [
            _mock_resp({"models": [{"name": "qwen3-vl:4b", "size": 3400 * 1048576}]}),
            # Still present after unload attempt!
            _mock_resp({"models": [{"name": "qwen3-vl:4b", "size": 3400 * 1048576}]}),
        ]
        rm_fail.post.return_value = _mock_resp({"model": "qwen3-vl:4b", "done": True, "done_reason": "unload"})
        mgr_fail = OllamaResourceManager(session=rm_fail)
        rep_still = mgr_fail.unload_model("qwen3-vl:4b")
        self.assertTrue(rep_still.attempted)
        self.assertFalse(rep_still.confirmed)
        self.assertEqual(rep_still.status, "still_resident")

        # 3. Post HTTP network error -> confirmed=False
        rm_err = MagicMock(spec=_REAL_SESSION_CLS)
        rm_err.get.return_value = _mock_resp({"models": [{"name": "qwen3:4b"}]})
        rm_err.post.side_effect = requests.exceptions.ConnectionError("refused")
        mgr_err = OllamaResourceManager(session=rm_err)
        rep_err = mgr_err.unload_model("qwen3:4b")
        self.assertTrue(rep_err.attempted)
        self.assertFalse(rep_err.confirmed)
        self.assertEqual(rep_err.status, "unload_request_failed")

    def test_low_memory_threshold_and_memory_fallback_policy(self) -> None:
        # High RAM above configurable threshold (8.0 >= 6.5) allows switching without forced unload
        rm_high = MagicMock(spec=_REAL_SESSION_CLS)
        policy = ResourcePolicy(dual_residency_min_free_gb=6.5, low_ram_check_threshold_gb=5.0)
        mgr_high = OllamaResourceManager(session=rm_high, policy=policy)
        with patch.object(
            mgr_high,
            "read_system_memory",
            return_value=MemorySnapshot(available_gb=8.0, used_pct=48.0, source="psutil"),
        ):
            mgr_high.prepare_for_model("qwen3:4b", role="conversational")
            prep_vis = mgr_high.prepare_for_model("qwen3-vl:2b", role="vision")
        self.assertEqual(prep_vis.action, "ready")
        self.assertEqual(prep_vis.unloaded_models, ())
        rm_high.post.assert_not_called()

        # Memory unavailable (psutil = None fallback) -> safely unloads competing model before switch
        rm_fallback = MagicMock(spec=_REAL_SESSION_CLS)
        rm_fallback.get.side_effect = [
            _mock_resp({"models": []}),  # pre-check on first use when ram unavailable
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),  # switch check
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),  # unload pre-check
            _mock_resp({"models": []}),  # unload post-check confirmed
        ]
        rm_fallback.post.return_value = _mock_resp({"model": "qwen3:4b", "done": True, "done_reason": "unload"})
        mgr_fb = OllamaResourceManager(session=rm_fallback, policy=policy)
        with patch.object(resource_manager, "psutil", None):
            snap = mgr_fb.read_system_memory()
            self.assertEqual(snap.source, "unavailable")
            self.assertIsNone(snap.available_gb)
            mgr_fb.prepare_for_model("qwen3:4b", role="conversational")
            prep_switch = mgr_fb.prepare_for_model("qwen3-vl:2b", role="vision")
        self.assertEqual(prep_switch.action, "switched_and_unloaded")
        self.assertTrue(prep_switch.unloaded_models[0].confirmed)
        self.assertEqual(prep_switch.unloaded_models[0].model, "qwen3:4b")


class TestOrchestratedSwitchingAndRecovery(unittest.TestCase):
    def test_alternating_normal_visual_normal_and_visual_normal_visual_switching(self) -> None:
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
        fake_yolo = MagicMock()
        yolo_res = MagicMock()
        yolo_res.boxes = None
        fake_yolo.predict.return_value = [yolo_res]

        brain_sess = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess.post.side_effect = [
            _mock_resp({"message": {"content": "Binary search halves the array."}}),
            _mock_resp({"message": {"content": "Python was created by Guido van Rossum."}}),
        ]

        vision_sess = MagicMock(spec=_REAL_SESSION_CLS)
        vision_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3-vl:2b"}]})
        vision_sess.post.side_effect = [
            _mock_resp({"message": {"content": "I see a wooden desk."}}),
            _mock_resp({"message": {"content": "I still see a desk and a keyboard."}}),
        ]

        # Simulate Ollama /api/ps tracking loaded models across unloads/chats
        resident: list[str] = []
        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)

        def rm_get(url, **_kw):
            if url.endswith("/api/ps"):
                return _mock_resp({"models": [{"name": m, "size": 2500 * 1048576} for m in resident]})
            return _mock_resp({"models": [{"name": "qwen3:4b"}, {"name": "qwen3-vl:2b"}]})

        def rm_post(_url, json=None, **_kw):
            m = json["model"]
            if m in resident:
                resident.remove(m)
            return _mock_resp({"model": m, "done": True, "done_reason": "unload"})

        rm_sess.get.side_effect = rm_get
        rm_sess.post.side_effect = rm_post

        # Whenever brain or vision runs chat, mark that model resident in simulated Ollama /api/ps
        brain_answers = [
            "Binary search halves the array.",
            "Python was created by Guido van Rossum.",
        ]
        brain_calls = [0]

        def tracked_brain_post(*a, **kw):
            if "qwen3:4b" not in resident:
                resident.append("qwen3:4b")
            idx = brain_calls[0]
            brain_calls[0] += 1
            return _mock_resp({"message": {"content": brain_answers[idx]}})

        brain_sess.post.side_effect = tracked_brain_post

        orig_vis_answers = ["I see a wooden desk.", "I still see a desk and a keyboard."]
        vis_calls = [0]

        def tracked_vis_post(*a, **kw):
            if "qwen3-vl:2b" not in resident:
                resident.append("qwen3-vl:2b")
            idx = vis_calls[0]
            vis_calls[0] += 1
            return _mock_resp({"message": {"content": orig_vis_answers[idx]}})

        vision_sess.post.side_effect = tracked_vis_post

        unloaded_seq: list[str] = []
        orig_rm_post_fn = rm_post

        def spy_rm_post(url, json=None, **kw):
            unloaded_seq.append(json["model"])
            return orig_rm_post_fn(url, json=json, **kw)

        rm_sess.post.side_effect = spy_rm_post

        mgr = OllamaResourceManager(session=rm_sess)
        router = VisionRouter(vision_model="qwen3-vl:2b", resource_manager=mgr)

        with patch.object(
            mgr,
            "read_system_memory",
            return_value=MemorySnapshot(available_gb=3.8, used_pct=75.0, source="psutil"),
        ), patch("ultralytics.YOLO", return_value=fake_yolo) as mock_yolo_cls, patch.object(
            cam_mod, "cv2", fake_cv2
        ), patch.object(cam_mod, "_open_capture", side_effect=open_cap), patch.object(
            scene_mod.requests, "Session", return_value=vision_sess
        ):
            zb = brain.ZenoBrain(
                session=brain_sess,
                check_on_init=False,
                vision_router=router,
                resource_manager=mgr,
            )

            # Sequence: Normal -> Visual -> Normal -> Visual
            self.assertEqual(zb.ask("Explain binary search."), "Binary search halves the array.")
            self.assertFalse(router.has_assistant)

            self.assertEqual(zb.ask("What is on my desk?"), "I see a wooden desk.")
            self.assertIn("qwen3:4b", unloaded_seq[0])

            self.assertEqual(zb.ask("Who created Python?"), "Python was created by Guido van Rossum.")
            self.assertIn("qwen3-vl:2b", unloaded_seq[1])

            self.assertEqual(zb.ask("What is on my desk?"), "I still see a desk and a keyboard.")
            self.assertIn("qwen3:4b", unloaded_seq[2])

            # Same ZENOAssistant, YOLO, and vision HTTP session reused across visual switches!
            mock_yolo_cls.assert_called_once()
            self.assertEqual(fake_yolo.predict.call_count, 2)
            vision_sess.get.assert_called_once()
            self.assertEqual(len(caps), 2)
            for cap in caps:
                cap.release.assert_called_once()

            router.close()
            zb.close()
            mgr.close()
            vision_sess.close.assert_called_once()

    def test_timeout_distinction_and_single_controlled_recovery_for_brain_and_vision(self) -> None:
        # 1. Cold Brain timeout -> Ollama alive + was_already_active=False -> 1 retry succeeds
        brain_sess = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess.post.side_effect = [
            requests.exceptions.Timeout("cold load took > 60s"),
            _mock_resp({"message": {"content": "Recovered reply after warm load."}}),
        ]
        rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess.get.side_effect = [
            _mock_resp({"models": []}),  # pre-check
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),  # /api/tags alive
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),  # /api/ps after unload check
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),  # /api/ps loaded check
        ]
        mgr = OllamaResourceManager(session=rm_sess)
        with patch.object(
            mgr,
            "read_system_memory",
            return_value=MemorySnapshot(available_gb=3.5, used_pct=77.0, source="psutil"),
        ):
            zb = brain.ZenoBrain(session=brain_sess, check_on_init=False, resource_manager=mgr)
            reply = zb.ask("What is 2 plus 2?")

        self.assertEqual(reply, "Recovered reply after warm load.")
        self.assertEqual(brain_sess.post.call_count, 2)
        self.assertEqual(len(zb._history), 2)  # Clean 1 user + 1 assistant turn

        # 2. If second recovery attempt ALSO times out -> stops cleanly (no infinite retries), clean rollback
        brain_sess_fail = MagicMock(spec=_REAL_SESSION_CLS)
        brain_sess_fail.post.side_effect = requests.exceptions.Timeout("still timed out")
        rm_sess_fail = MagicMock(spec=_REAL_SESSION_CLS)
        rm_sess_fail.get.side_effect = [
            _mock_resp({"models": []}),
            _mock_resp({"models": [{"name": "qwen3:4b"}]}),
            _mock_resp({"models": []}),
            _mock_resp({"models": []}),
        ]
        mgr_fail = OllamaResourceManager(session=rm_sess_fail)
        with patch.object(
            mgr_fail,
            "read_system_memory",
            return_value=MemorySnapshot(available_gb=3.5, used_pct=77.0, source="psutil"),
        ):
            zb_fail = brain.ZenoBrain(
                session=brain_sess_fail, check_on_init=False, resource_manager=mgr_fail
            )
            err_reply = zb_fail.ask("What is 2 plus 2?")
        self.assertIn("timed out", err_reply.lower())
        self.assertEqual(brain_sess_fail.post.call_count, 2)
        self.assertEqual(zb_fail._history, [])

        # 3. Vision timeout triggers 1 recovery attempt AND still releases camera cleanly on every attempt
        frame_img = np.zeros((480, 640, 3), dtype=np.uint8)
        vis_caps: list[MagicMock] = []

        def open_vis_cap(_idx):
            c = MagicMock()
            c.isOpened.return_value = True
            c.read.return_value = (True, frame_img)
            vis_caps.append(c)
            return c

        fake_cv2 = MagicMock()
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4
        fake_yolo = MagicMock()
        yolo_res = MagicMock()
        yolo_res.boxes = None
        fake_yolo.predict.return_value = [yolo_res]

        vis_sess = MagicMock(spec=_REAL_SESSION_CLS)
        vis_sess.get.return_value = _mock_resp({"models": [{"name": "qwen3-vl:2b"}]})
        vis_sess.post.side_effect = [
            requests.exceptions.Timeout("cold vision timeout"),
            _mock_resp({"message": {"content": "A desk is visible after recovery."}}),
        ]
        vis_rm_sess = MagicMock(spec=_REAL_SESSION_CLS)
        vis_rm_sess.get.side_effect = [
            _mock_resp({"models": []}),
            _mock_resp({"models": [{"name": "qwen3-vl:2b"}]}),
            _mock_resp({"models": [{"name": "qwen3-vl:2b"}]}),
            _mock_resp({"models": [{"name": "qwen3-vl:2b"}]}),
        ]
        vis_mgr = OllamaResourceManager(session=vis_rm_sess)
        vis_router = VisionRouter(vision_model="qwen3-vl:2b", resource_manager=vis_mgr)

        with patch.object(
            vis_mgr,
            "read_system_memory",
            return_value=MemorySnapshot(available_gb=3.5, used_pct=77.0, source="psutil"),
        ), patch("ultralytics.YOLO", return_value=fake_yolo), patch.object(
            cam_mod, "cv2", fake_cv2
        ), patch.object(cam_mod, "_open_capture", side_effect=open_vis_cap), patch.object(
            scene_mod.requests, "Session", return_value=vis_sess
        ):
            rr = vis_router.route("What is in front of me?")
            self.assertTrue(rr.handled)
            self.assertEqual(rr.reply, "A desk is visible after recovery.")
            self.assertEqual(len(vis_caps), 2)
            for cap in vis_caps:
                cap.release.assert_called_once()
            vis_router.close()
            vis_sess.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
