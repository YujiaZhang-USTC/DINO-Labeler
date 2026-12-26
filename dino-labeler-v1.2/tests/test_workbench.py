"""Local regression suite. No model downloads, GPU or external image directories required."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np

import workbench
from dinolabeler import ImageAnnotation, hub_manager, imwrite_unicode, evaluate_against_isat_dir, export_yolo_det
from dinolabeler.formats import sync_single_image_exports
from project import Project, parse_objects, to_annotation
from workbench import perform, targets


class TestProject(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "带中文的目录"
        self.src.mkdir()
        self.old = self.root / "legacy"
        self.old.mkdir()
        self.out = self.root / "output"
        for img in ["a", "b", "c"]:
            imwrite_unicode(self.src / (img + ".png"), np.full((50, 100, 3), 77, np.uint8))
            (self.old / (img + ".txt")).write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf8")
        (self.old / "classes.txt").write_text("car\nperson\n", encoding="utf8")
        self.box = dict(category="car", bbox=[30, 15, 70, 35], confidence=0.81)

    def project(self):
        return Project(str(self.src), str(self.out), "detection")

    def test_legacy_order_and_resume(self):
        (self.src / "isat.yaml").write_text(
            "label:\n  - name: side_line\n  - name: exit\n", encoding="utf8"
        )
        p = self.project()
        p.import_labels(str(self.old), "yolo_det")
        p.export()
        before = (self.out / "yolo_det" / "b.txt").read_bytes()
        p.edit(0, 1, "confirm", [self.box])
        self.assertEqual((self.out / "yolo_det" / "b.txt").read_bytes(), before)
        self.assertEqual(
            (self.out / "yolo_det" / "classes.txt").read_text().splitlines(), ["car", "person"]
        )
        p.edit(1, 1, "reference", [self.box])
        p.edit(2, 1, "draft", [])
        q = self.project()
        self.assertEqual([r["state"] for r in q.snapshot()["images"]], ["confirmed", "reference", "draft"])
        self.assertEqual(q.frame(1)["objects"][0]["confidence"], 0.81)
        self.assertEqual(q.frame(2)["draft"], [])
        self.assertEqual(q.frame(2)["objects"][0]["category"], "car")
        self.assertRaises(ValueError, targets, q, "rerun")
        q.edit(2, 2, "discard", [])
        self.assertIsNone(q.frame(2)["draft"])

    def test_export_reordered_categories(self):
        p = self.project()
        p.import_labels(str(self.old), "yolo_det")
        anns = p.annotations()
        export_yolo_det(anns, self.out / "yolo_det", ["car", "person"])
        sync_single_image_exports(
            anns[0], anns, self.out, self.src, False, ["yolo_det"], ["side_line", "exit", "person", "car"]
        )
        labels = (self.out / "yolo_det" / "classes.txt").read_text().splitlines()
        for n in ("a", "b"):
            cid = int((self.out / "yolo_det" / (n + ".txt")).read_text().split()[0])
            self.assertEqual(labels[cid], "car")

    def test_refuse_unknown_classes(self):
        (self.old / "classes.txt").write_text("car\n\nperson\n", encoding="utf8")
        self.assertRaises(ValueError, self.project().import_labels, str(self.old), "yolo_det")
        self.assertFalse(self.out.exists())

    def test_sessions(self):
        p = perform("open", {"source": str(self.src), "out": str(self.out)})
        perform("edit", dict(key=p["key"], i=0, version=0, action="confirm", objects=[self.box]))
        other = self.root / "other"
        other.mkdir()
        imwrite_unicode(other / "a.png", np.zeros((50, 100, 3), np.uint8))
        self.assertRaises(ValueError, Project, str(other), str(self.out))
        q = perform("open", {"source": str(other)})
        self.assertEqual(q["images"][0]["state"], "new")
        self.assertRaises(ValueError, perform, "frame", dict(key=p["key"], i=0))
        self.assertEqual(perform("frame", dict(key=q["key"], i=0))["objects"], [])

    def test_versions_and_replaced_image(self):
        p = self.project()
        p.edit(0, 0, "draft", [self.box])
        stale = self.project()
        p.edit(0, 1, "confirm", [self.box])
        self.assertRaises(ValueError, p.edit, 0, 0, "confirm", [])
        self.assertRaises(ValueError, stale.edit, 0, 1, "confirm", [])
        imwrite_unicode(self.src / "a.png", np.zeros((500, 500, 3), np.uint8))
        q = self.project()
        self.assertEqual(q.stale, {"a.png"})
        self.assertRaises(ValueError, q.frame, 0)
        self.assertEqual(q.frame(1)["width"], 100)
        self.assertEqual(q.snapshot()["images"][0]["state"], "stale")

    def test_multiformat(self):
        p = self.project()
        p.update_settings(dict(formats=["isat", "yolo_seg", "yolo_det", "voc", "labelme", "coco", "vis"]))
        f = p.edit(0, 0, "confirm", [self.box])
        self.assertNotIn("export_error", f)
        for n in [
            "isat/a.json",
            "yolo_seg/a.txt",
            "yolo_det/a.txt",
            "voc/a.xml",
            "labelme/a.json",
            "coco/annotations_coco.json",
            "vis_preview/a_vis.jpg",
        ]:
            self.assertTrue((self.out / n).is_file(), n)
        self.assertFalse((self.src / "a.json").exists())
        p.edit(1, 0, "draft", [self.box])
        self.assertEqual(p.export(), 1)
        self.assertFalse((self.out / "yolo_det/b.txt").exists())

    def test_different_metrics(self):
        p = self.project()
        f = p.edit(0, 0, "confirm", [self.box])
        ann = to_annotation(self.src / "a.png", f)
        gt = {
            "objects": [
                {
                    "category": "car",
                    "bbox": [30, 15, 70, 35],
                    "segmentation": [[30, 15], [70, 35], [70, 33]],
                }
            ]
        }
        (self.src / "a.json").write_text(json.dumps(gt))
        self.assertEqual(evaluate_against_isat_dir([ann], self.src, task="detection").overall_f1_50, 1.0)
        self.assertEqual(evaluate_against_isat_dir([ann], self.src, task="segmentation").overall_f1_50, 0.0)

    def test_preserve_thin_edges(self):
        import cv2
        from dinolabeler.refinement import simplify_contour

        source = np.zeros((230, 90), np.uint8)
        cv2.line(source, (18, 1), (55, 228), 1, 8)
        contour = cv2.findContours(source, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
        result = np.zeros_like(source)
        cv2.fillPoly(result, [simplify_contour(contour, 1.2, True)], 1)
        self.assertLessEqual(np.count_nonzero(source != result), int(source.sum() * 0.002))

    def test_resume_scope(self):
        p = self.project()
        p.edit(0, 0, "reference", [self.box])
        p.edit(1, 0, "confirm", [])
        self.assertEqual(targets(p, "remaining"), ([0], [2]))
        d = p.frame(2)
        d.update(state="auto", objects=[], score=0.31, initial=[])
        for k in ("index", "version", "name"):
            d.pop(k)
        p.commit({"c.png": d})
        q = self.project()
        self.assertEqual(q.frame(2)["score"], 0.31)
        self.assertEqual(targets(q, "rerun"), ([0], [2]))
        self.assertRaises(ValueError, targets, q, "remaining")


class TestV12(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "imgs"
        self.src.mkdir()
        self.old = self.root / "legacy"
        self.old.mkdir()
        self.out = self.root / "output"
        for img in ["a", "b", "c"]:
            imwrite_unicode(self.src / (img + ".png"), np.full((50, 100, 3), 77, np.uint8))
            (self.old / (img + ".txt")).write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf8")
        (self.old / "classes.txt").write_text("car\nperson\n", encoding="utf8")
        self.box = dict(category="car", bbox=[30, 15, 70, 35], confidence=0.81)

    def project(self):
        return Project(str(self.src), str(self.out), "detection")

    def commit_doc(self, p, i, **fields):
        d = p.frame(i)
        for k in ("objects", "initial"):
            if fields.get(k):
                fields[k] = parse_objects(fields[k], d["width"], d["height"])
        d.update(fields)
        for k in ("index", "version", "name"):
            d.pop(k)
        p.commit({p.paths[i].name: d})

    def test_rename_and_merge_categories(self):
        p = self.project()
        p.import_labels(str(self.old), "yolo_det")
        p.edit(0, p.frame(0)["version"], "confirm", [self.box])
        p.edit(1, p.frame(1)["version"], "confirm", [dict(self.box, category="person", bbox=[10, 5, 40, 25])])
        self.commit_doc(p, 2, state="auto", objects=[self.box], initial=[self.box], score=0.9, task="detection")
        p.edit(2, p.frame(2)["version"], "draft", [self.box, dict(self.box, bbox=[5, 5, 20, 20])])
        r = p.rename_category("car", "vehicle")
        self.assertFalse(r["merged"])
        self.assertEqual(r["changed"], 2)
        self.assertNotIn("export_error", r)
        self.assertEqual(p.cats, ["vehicle", "person"])
        self.assertEqual((self.out / "yolo_det" / "classes.txt").read_text().splitlines(), ["vehicle", "person"])
        self.assertEqual((self.out / "yolo_det" / "a.txt").read_text().split()[0], "0")
        self.assertEqual((self.out / "yolo_det" / "b.txt").read_text().split()[0], "1")
        self.assertEqual(p.frame(2)["initial"][0]["category"], "vehicle")
        self.assertEqual([o["category"] for o in p.frame(2)["draft"]], ["vehicle", "vehicle"])
        self.assertEqual(p.snapshot()["counts"], {"vehicle": 2, "person": 1})
        r2 = p.rename_category("vehicle", "person")
        self.assertTrue(r2["merged"])
        self.assertNotIn("export_error", r2)
        self.assertEqual(p.cats, ["person"])
        self.assertEqual((self.out / "yolo_det" / "classes.txt").read_text().splitlines(), ["person"])
        self.assertEqual((self.out / "yolo_det" / "a.txt").read_text().split()[0], "0")
        self.assertEqual(p.frame(2)["initial"][0]["category"], "person")
        self.assertEqual([o["category"] for o in p.frame(2)["draft"]], ["person", "person"])
        self.assertRaises(ValueError, p.rename_category, "missing", "x")
        self.assertRaises(ValueError, p.rename_category, "person", "person")
        self.assertRaises(ValueError, p.rename_category, "person", "__background__")
        self.assertEqual(p.cats, ["person"])

    def test_api_responses_refresh_categories_and_counts(self):
        key = perform("open", {"source": str(self.src), "out": str(self.out), "task": "detection"})["key"]
        r = perform("edit", {"key": key, "i": 0, "version": 0, "action": "confirm", "objects": [self.box]})
        self.assertEqual(r["counts"], {"car": 1})
        perform("add", {"key": key, "name": "bus"})
        r = perform("rename", {"key": key, "old": "car", "new": "vehicle"})
        self.assertEqual(r["categories"], ["vehicle", "bus"])
        self.assertEqual(r["counts"], {"vehicle": 1})
        r = perform("rename", {"key": key, "old": "bus", "new": "vehicle"})
        self.assertTrue(r["merged"])
        self.assertEqual(r["categories"], ["vehicle"])
        self.assertEqual(r["counts"], {"vehicle": 1})

    def test_revisions_and_revert(self):
        p = self.project()
        box2 = dict(category="car", bbox=[10, 10, 50, 30], confidence=0.5)
        f1 = p.edit(0, 0, "confirm", [self.box])
        self.assertEqual(f1["version"], 1)
        self.assertEqual(len(p.history(0)), 1)
        p.edit(0, 1, "draft", [box2])
        self.assertEqual(len(p.history(0)), 1)
        p.edit(0, 2, "confirm", [box2])
        hist = p.history(0)
        self.assertEqual([h["version"] for h in hist], [3, 1])
        self.assertEqual(hist[0]["state"], "confirmed")
        first_rev = hist[-1]["id"]
        self.assertRaises(ValueError, p.revert, 0, 2, first_rev)
        f4 = p.revert(0, 3, first_rev)
        self.assertEqual(f4["version"], 4)
        self.assertEqual(f4["objects"][0]["bbox"], self.box["bbox"])
        self.assertEqual(f4["state"], "confirmed")
        self.assertIsNone(f4["draft"])
        self.assertEqual([h["version"] for h in p.history(0)], [4, 3, 1])
        q = self.project()
        self.assertEqual(q.frame(0)["objects"][0]["bbox"], self.box["bbox"])
        self.assertEqual(q.frame(0)["version"], 4)
        self.assertRaises(ValueError, q.revert, 0, 4, 99999)
        line = (self.out / "yolo_det" / "a.txt").read_text().split()
        self.assertAlmostEqual(float(line[1]), 0.5, places=3)

    def test_stale_frame_isolation_and_restore(self):
        p = self.project()
        p.edit(0, 0, "confirm", [self.box])
        p.edit(1, 0, "confirm", [self.box])
        b = self.src / "b.png"
        st = b.stat()
        imwrite_unicode(b, np.zeros((80, 100, 3), np.uint8))
        q = self.project()
        self.assertEqual(q.stale, {"b.png"})
        snap = q.snapshot()
        self.assertEqual([r["state"] for r in snap["images"]], ["confirmed", "stale", "new"])
        self.assertEqual(snap["stale"], ["b.png"])
        self.assertEqual(snap["counts"], {"car": 1})
        self.assertRaises(ValueError, q.frame, 1)
        q.edit(0, 1, "reference", [self.box])
        self.assertEqual(targets(q, "remaining"), ([0], [2]))
        self.assertRaises(ValueError, q.export, ["b.png"])
        imwrite_unicode(b, np.full((50, 100, 3), 77, np.uint8))
        os.utime(b, ns=(st.st_atime_ns, st.st_mtime_ns))
        r = self.project()
        self.assertEqual(r.stale, set())
        self.assertEqual(r.frame(1)["state"], "confirmed")

    def test_gt_background_and_cache(self):
        p = self.project()
        p.edit(2, 0, "reference", [self.box])
        self.commit_doc(p, 1, state="auto", objects=[self.box], initial=[self.box], score=0.9, task="detection")
        gt = {"objects": [{"category": "car", "bbox": [30, 15, 70, 35], "segmentation": []}]}
        (self.src / "b.json").write_text(json.dumps(gt), encoding="utf8")
        key = perform("open", {"source": str(self.src), "out": str(self.out), "task": "detection"})["key"]
        first = perform("gt", {"key": key})
        self.assertTrue(first.get("running") or first.get("report"))
        st = first
        for _ in range(300):
            st = perform("gt_status", {"key": key})
            if not st["running"]:
                break
            time.sleep(0.02)
        self.assertFalse(st["running"], st)
        self.assertEqual(st["error"], "")
        self.assertEqual(st["report"]["evaluated_images"], 1)
        self.assertAlmostEqual(st["report"]["per_category"]["car"]["f1_50"], 1.0)
        again = perform("gt", {"key": key})
        self.assertFalse(again["running"])
        self.assertEqual(again["report"]["evaluated_images"], 1)
        perform("edit", dict(key=key, i=2, version=1, action="confirm", objects=[self.box]))
        third = perform("gt", {"key": key})
        self.assertTrue(third["running"])

    def test_default_output_dir_and_legacy_resume(self):
        legacy = self.root / (self.src.name + "_autolabeled_v11")
        p = Project(str(self.src), str(legacy), "detection")
        p.edit(0, 0, "confirm", [self.box])
        q = Project(str(self.src), "", "detection")
        self.assertEqual(q.out, legacy.resolve())
        self.assertEqual(q.frame(0)["state"], "confirmed")
        pref = self.root / (self.src.name + "_autolabeled_v12")
        r = Project(str(self.src), str(pref), "detection")
        r.edit(1, 0, "confirm", [self.box])
        s = Project(str(self.src), "", "detection")
        self.assertEqual(s.out, pref.resolve())
        self.assertEqual(s.frame(0)["state"], "new")
        self.assertEqual(s.frame(1)["state"], "confirmed")

    def test_batch_failure_isolation(self):
        key = perform("open", {"source": str(self.src), "out": str(self.out), "task": "detection"})["key"]
        perform("edit", {"key": key, "i": 0, "version": 0, "action": "reference", "objects": [self.box]})

        class FakeEngine:
            def fit_references(self, inputs):
                self.fitted = len(inputs)

            def predict_image(self, frame, image_path="", return_heatmaps=False):
                if Path(image_path).name == "b.png":
                    raise RuntimeError("模拟单张失败")
                h, w = frame.shape[:2]
                return ImageAnnotation(
                    str(image_path), Path(image_path).name, w, h, objects=[], min_confidence=0.9, infer_ms=1.0, total_ms=2.0
                )

        with patch.object(workbench, "build_engine", return_value=FakeEngine()):
            self.assertTrue(perform("start", {"key": key, "scope": "rerun"})["running"])
            st = {}
            for _ in range(300):
                st = perform("status", {"key": key})
                if not st["running"]:
                    break
                time.sleep(0.02)
        self.assertFalse(st["running"])
        self.assertEqual(st["error"], "")
        self.assertEqual(st["done"], 1)
        self.assertEqual(st["failed"], 1)
        self.assertTrue(any("b.png" in e and "模拟单张失败" in e for e in st["errors"]))
        p = workbench.active
        self.assertEqual(p.frame(1)["state"], "new")
        self.assertEqual(p.frame(2)["state"], "auto")

    def test_cut_rejects_partial_purification(self):
        key = perform("open", {"source": str(self.src), "out": str(self.out), "task": "detection"})["key"]

        class FakeEngine:
            config = SimpleNamespace(polygon_epsilon=1.2, min_area=36, preserve_edges=False)

            def __init__(self, empty):
                self.empty = empty

            def _purify_single_reference(self, frame, prompts):
                pairs = []
                for prompt in prompts:
                    mask = np.zeros(frame.shape[:2], np.uint8) if prompt.category in self.empty else np.ones(frame.shape[:2], np.uint8)
                    pairs.append((prompt, mask))
                return None, pairs

        boxes = [
            dict(category="car", bbox=[5, 5, 45, 45]),
            dict(category="car", bbox=[50, 5, 95, 45]),
        ]
        with patch.object(workbench, "build_engine", return_value=FakeEngine({"car"})):
            with self.assertRaises(ValueError) as ctx:
                perform("cut", {"key": key, "i": 0, "objects": boxes})
            self.assertIn("未能提取出轮廓", str(ctx.exception))
        with patch.object(workbench, "build_engine", return_value=FakeEngine(set())):
            r = perform("cut", {"key": key, "i": 0, "objects": boxes})
        self.assertEqual(len(r["objects"]), 2)
        self.assertEqual({o["category"] for o in r["objects"]}, {"car"})


class TestModelHub(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.models_dir = self.root / "models"
        self.models_dir.mkdir()
        for p in (
            patch.object(hub_manager, "MODELS_DIR", self.models_dir),
            patch.object(hub_manager, "scan_cache_dir", side_effect=RuntimeError("offline test")),
        ):
            p.start()
            self.addCleanup(p.stop)

    def make_model_dir(self, path, name_or_path=""):
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps({"_name_or_path": name_or_path}), encoding="utf-8")
        (path / "model.safetensors").write_bytes(b"0" * 128)
        return path

    def test_dinov3_modelscope_first_without_token(self):
        calls = []

        def fake_ms(repo_id, local_dir):
            calls.append(repo_id)
            self.make_model_dir(local_dir)
            return str(local_dir)

        with (
            patch.object(hub_manager, "_modelscope_snapshot_download", side_effect=fake_ms),
            patch.object(hub_manager, "snapshot_download", side_effect=AssertionError("HF should not be called")),
            patch.object(hub_manager, "get_active_hf_token", return_value=None),
        ):
            path = hub_manager.download_model_to_cache("dinov3-vitb16")
        expected = self.models_dir / "facebook--dinov3-vitb16-pretrain-lvd1689m"
        self.assertEqual(Path(path), expected)
        self.assertEqual(calls, ["facebook/dinov3-vitb16-pretrain-lvd1689m"])
        self.assertEqual(hub_manager.find_local_cached_snapshot("dinov3-vitb16"), expected)
        summary = hub_manager.get_cached_models_summary()
        self.assertEqual(summary["facebook/dinov3-vitb16-pretrain-lvd1689m"]["source"], "modelscope")
        catalog = {row["alias"]: row for row in hub_manager.get_model_catalog()}
        self.assertTrue(catalog["dinov3-vitb16"]["cached"])
        self.assertEqual(catalog["dinov3-vitb16"]["source"], "modelscope")
        self.assertFalse(catalog["dinov3-vitl16"]["cached"])
        with (
            patch.object(hub_manager, "_modelscope_snapshot_download", side_effect=AssertionError("already cached")),
            patch.object(hub_manager, "snapshot_download", side_effect=AssertionError("already cached")),
        ):
            self.assertEqual(hub_manager.download_model_to_cache("dinov3-vitb16"), expected)
        self.assertEqual(len(calls), 1)

    def test_modelscope_failure_falls_back_to_hf_with_token(self):
        hf_dir = self.make_model_dir(self.root / "hf_snapshot")
        hf_calls = []

        def fake_hf(repo_id, **kwargs):
            hf_calls.append((repo_id, kwargs.get("token")))
            return str(hf_dir)

        with (
            patch.object(hub_manager, "_modelscope_snapshot_download", side_effect=RuntimeError("ModelScope 不可达")),
            patch.object(hub_manager, "snapshot_download", side_effect=fake_hf),
            patch.object(hub_manager, "get_active_hf_token", return_value="hf_test_token_123456"),
        ):
            path = hub_manager.download_model_to_cache("dinov3-vits16")
        self.assertEqual(Path(path), hf_dir)
        self.assertEqual(hf_calls, [("facebook/dinov3-vits16-pretrain-lvd1689m", "hf_test_token_123456")])

    def test_download_failure_reports_both_sources(self):
        with (
            patch.object(hub_manager, "_modelscope_snapshot_download", side_effect=RuntimeError("未安装 modelscope")),
            patch.object(hub_manager, "snapshot_download", side_effect=RuntimeError("401 Client Error: gated repo")),
            patch.object(hub_manager, "get_active_hf_token", return_value=None),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                hub_manager.download_model_to_cache("dinov3-vitb16")
        msg = str(ctx.exception)
        self.assertIn("ModelScope", msg)
        self.assertIn("Hugging Face", msg)
        self.assertIn("Agree", msg)
        self.assertIn("未安装 modelscope", msg)

    def test_local_dir_import_and_forget(self):
        local_dir = self.make_model_dir(self.root / "my_dinov3", "facebook/dinov3-vits16-pretrain-lvd1689m")
        info = hub_manager.register_local_model("", str(local_dir))
        self.assertEqual(info["repo_id"], "facebook/dinov3-vits16-pretrain-lvd1689m")
        self.assertTrue((self.models_dir / "registry.json").is_file())
        self.assertEqual(hub_manager.find_local_cached_snapshot("dinov3-vits16"), local_dir.resolve())
        row = {r["alias"]: r for r in hub_manager.get_model_catalog()}["dinov3-vits16"]
        self.assertTrue(row["cached"])
        self.assertEqual(row["source"], "local")
        self.assertEqual(Path(row["path"]), local_dir.resolve())

        other = self.make_model_dir(self.root / "custom_model")
        info2 = hub_manager.register_local_model("dinov2-small-reg", str(other))
        self.assertEqual(info2["repo_id"], "facebook/dinov2-with-registers-small")
        self.assertEqual(hub_manager.find_local_cached_snapshot("dinov2-small-reg"), other.resolve())
        with self.assertRaises(ValueError):
            hub_manager.register_local_model("", str(other))

        self.assertTrue(hub_manager.forget_local_model("dinov3-vits16"))
        self.assertIsNone(hub_manager.find_local_cached_snapshot("dinov3-vits16"))
        self.assertFalse(hub_manager.forget_local_model("dinov3-vits16"))

        bad = self.root / "incomplete"
        bad.mkdir()
        (bad / "config.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            hub_manager.register_local_model("dinov2-small-reg", str(bad))
        self.assertIn("缺少", str(ctx.exception))

    def test_ui_choice_tags_reflect_modelscope(self):
        with patch.object(hub_manager, "is_modelscope_available", return_value=True):
            labels = dict(
                (alias, label) for label, alias in hub_manager.build_model_ui_choices(cached_summary={}, has_token=False)
            )
            self.assertIn("ModelScope", labels["dinov3-vitb16"])
            self.assertIn("免 Token", labels["dinov3-vitb16"])
        with patch.object(hub_manager, "is_modelscope_available", return_value=False):
            labels = dict(
                (alias, label) for label, alias in hub_manager.build_model_ui_choices(cached_summary={}, has_token=False)
            )
            self.assertIn("modelscope", labels["dinov3-vitb16"])

    def test_model_api_ops(self):
        def fake_download(target, prefer_source=None, progress_cb=None):
            if progress_cb:
                progress_cb("模拟进度")
            if target == "dinov3-vitl16":
                raise RuntimeError("模拟下载失败")
            return self.make_model_dir(self.models_dir / "facebook--dinov3-vitb16-pretrain-lvd1689m")

        with patch.object(workbench, "download_model_to_cache", side_effect=fake_download):
            st = perform("models", {})
            self.assertIn("models", st)
            self.assertIn("auth", st)
            self.assertEqual(st["download"]["running"], False)
            started = perform("models_download", {"model": "dinov3-vitb16", "source": "auto"})
            self.assertTrue(started["running"])
            for _ in range(300):
                st = perform("models", {})
                if not st["download"]["running"]:
                    break
                time.sleep(0.02)
            self.assertFalse(st["download"]["running"])
            self.assertEqual(st["download"]["error"], "")
            self.assertIn("facebook--dinov3-vitb16-pretrain-lvd1689m", st["download"]["path"])
            self.assertTrue({r["alias"]: r for r in st["models"]}["dinov3-vitb16"]["cached"])
            self.assertTrue(perform("models_download", {"model": "dinov3-vitl16", "source": "auto"})["running"])
            for _ in range(300):
                st = perform("models", {})
                if not st["download"]["running"]:
                    break
                time.sleep(0.02)
            self.assertFalse(st["download"]["running"])
            self.assertIn("模拟下载失败", st["download"]["error"])

        local_dir = self.make_model_dir(self.root / "imported_dino", "facebook/dinov3-vits16-pretrain-lvd1689m")
        r = perform("models_register", {"model": "", "path": str(local_dir)})
        self.assertEqual(r["registered"]["repo_id"], "facebook/dinov3-vits16-pretrain-lvd1689m")
        self.assertIn("已绑定本地目录", r["notice"])
        self.assertTrue({x["alias"]: x for x in r["models"]}["dinov3-vits16"]["cached"])
        r2 = perform("models_forget", {"model": "dinov3-vits16"})
        self.assertFalse({x["alias"]: x for x in r2["models"]}["dinov3-vits16"]["cached"])

        with patch.object(workbench, "save_hf_token_permanently", return_value=(True, "已保存")) as saved:
            r3 = perform("models_token", {"token": "hf_secret_value_123456", "verify": False})
            saved.assert_called_once()
            self.assertEqual(r3["notice"], "已保存")
            self.assertNotIn("hf_secret_value_123456", json.dumps(r3, ensure_ascii=False))
        with patch.object(workbench, "save_hf_token_permanently", return_value=(False, "Token 验证失败（401）")):
            with self.assertRaises(ValueError):
                perform("models_token", {"token": "bad", "verify": False})
        with patch.object(workbench, "clear_saved_hf_token", return_value="已清除") as cleared:
            r4 = perform("models_token_clear", {})
            cleared.assert_called_once()
            self.assertEqual(r4["notice"], "已清除")


if __name__ == "__main__":
    unittest.main()
