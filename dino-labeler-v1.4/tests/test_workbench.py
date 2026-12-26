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
from suspicion import analyze_suspicions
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
        legacy11 = self.root / (self.src.name + "_autolabeled_v11")
        p11 = Project(str(self.src), str(legacy11), "detection")
        p11.edit(0, 0, "confirm", [self.box])
        q = Project(str(self.src), "", "detection")
        self.assertEqual(q.out, legacy11.resolve())
        self.assertEqual(q.frame(0)["state"], "confirmed")
        legacy12 = self.root / (self.src.name + "_autolabeled_v12")
        p12 = Project(str(self.src), str(legacy12), "detection")
        p12.edit(1, 0, "confirm", [self.box])
        s = Project(str(self.src), "", "detection")
        self.assertEqual(s.out, legacy12.resolve())
        self.assertEqual(s.frame(0)["state"], "new")
        self.assertEqual(s.frame(1)["state"], "confirmed")
        pref13 = self.root / (self.src.name + "_autolabeled_v13")
        pref13.mkdir(parents=True)
        self.assertEqual(Project(str(self.src), "", "detection").out, legacy12.resolve())
        p13 = Project(str(self.src), str(pref13), "detection")
        p13.edit(2, 0, "confirm", [self.box])
        v13 = Project(str(self.src), "", "detection")
        self.assertEqual(v13.out, pref13.resolve())
        self.assertEqual(v13.frame(0)["state"], "new")
        self.assertEqual(v13.frame(1)["state"], "new")
        self.assertEqual(v13.frame(2)["state"], "confirmed")
        pref14 = self.root / (self.src.name + "_autolabeled_v14")
        p14 = Project(str(self.src), str(pref14), "detection")
        p14.edit(0, 0, "confirm", [self.box])
        v14 = Project(str(self.src), "", "detection")
        self.assertEqual(v14.out, pref14.resolve())
        self.assertEqual(v14.frame(0)["state"], "confirmed")
        self.assertEqual(v14.frame(2)["state"], "new")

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


class TestV13(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "imgs"
        self.src.mkdir()
        self.out = self.root / "output"
        self.names = ["a", "b", "c", "d"]
        for img in self.names:
            imwrite_unicode(self.src / (img + ".png"), np.full((400, 800, 3), 77, np.uint8))
        self.box = dict(category="car", bbox=[100, 100, 200, 200], confidence=0.9)

    def project(self):
        return Project(str(self.src), str(self.out), "detection")

    def commit_doc(self, p, i, **fields):
        d = p.frame(i)
        for k in ("objects", "initial", "draft"):
            if fields.get(k) is not None and k != "draft":
                fields[k] = parse_objects(fields[k], d["width"], d["height"])
            elif k == "draft" and fields.get(k) is not None:
                fields[k] = parse_objects(fields[k], d["width"], d["height"])
        d.update(fields)
        for k in ("index", "version", "name"):
            d.pop(k)
        p.commit({p.paths[i].name: d})

    def doc(self, state, objects, **kw):
        base = dict(width=1000, height=500, state=state, objects=objects, draft=None, score=None)
        base.update(kw)
        return base

    def obj(self, cat, bbox, conf=0.9):
        return dict(category=cat, bbox=list(bbox), segmentation=[], confidence=conf, shape_type="rectangle")

    def test_suspicion_heuristics(self):
        # Low confidence, empty result and refinement disagreement in isolation.
        low = analyze_suspicions(
            ["x.png"], {"x.png": self.doc("auto", [self.obj("car", [10, 10, 110, 110], 0.4)], score=0.4, refine_iou=0.9)}
        )
        self.assertEqual(low["x.png"]["flags"], ["low"])
        empty = analyze_suspicions(["x.png"], {"x.png": self.doc("auto", [], score=0.2, refine_iou=0.9)})
        self.assertEqual(empty["x.png"]["flags"], ["empty", "low"])
        refine = analyze_suspicions(
            ["x.png"], {"x.png": self.doc("auto", [self.obj("car", [10, 10, 110, 110])], score=0.9, refine_iou=0.4)}
        )
        self.assertEqual(refine["x.png"]["flags"], ["refine"])
        self.assertIn("0.40", refine["x.png"]["details"][0])

        # Same-category width anomaly: width 260 vs median width 100.
        names = ["f0.png", "f1.png", "f2.png", "f3.png", "f4.png"]
        docs = {
            "f0.png": self.doc("auto", [self.obj("car", [20, 100, 280, 200])], score=0.9, refine_iou=0.9),
            "f1.png": self.doc("reference", [self.obj("car", [100, 100, 200, 200])]),
            "f2.png": self.doc("confirmed", [self.obj("car", [100, 100, 200, 200])]),
            "f3.png": self.doc("auto", [self.obj("car", [100, 100, 200, 200])], score=0.9, refine_iou=0.9),
            "f4.png": self.doc("auto", [self.obj("car", [100, 100, 200, 200])], score=0.9, refine_iou=0.9),
        }
        sus = analyze_suspicions(names, docs)
        self.assertEqual(set(sus), {"f0.png"})
        self.assertEqual(sus["f0.png"]["flags"], ["width"])
        self.assertEqual(sus["f0.png"]["score"], 2)
        self.assertIn("同类中位", sus["f0.png"]["details"][0])

        # Boundary jump between adjacent processed frames.
        docs = {
            "f0.png": self.doc("confirmed", [self.obj("car", [100, 100, 200, 200])]),
            "f1.png": self.doc("auto", [self.obj("car", [700, 100, 800, 200])], score=0.9, refine_iou=0.9),
        }
        sus = analyze_suspicions(["f0.png", "f1.png"], docs)
        self.assertEqual(sus["f1.png"]["flags"], ["jump"])
        self.assertIn("中心偏移", sus["f1.png"]["details"][0])

        # Adjacent object disappearance, both partial and complete.
        docs = {
            "f0.png": self.doc("confirmed", [self.obj("car", [100, 100, 200, 200]), self.obj("car", [400, 100, 500, 200])]),
            "f1.png": self.doc("auto", [self.obj("car", [100, 100, 200, 200])], score=0.9, refine_iou=0.9),
            "f2.png": self.doc("auto", [], score=0.9, refine_iou=0.9),
        }
        sus = analyze_suspicions(["f0.png", "f1.png", "f2.png"], docs)
        self.assertIn("missing", sus["f1.png"]["flags"])
        self.assertIn("missing", sus["f2.png"]["flags"])
        self.assertIn("empty", sus["f2.png"]["flags"])
        self.assertFalse(any("jump" in rec["flags"] for rec in sus.values()))

        # Confirmed / reference / new / stale frames are never flagged.
        docs = {
            "f0.png": self.doc("confirmed", [self.obj("car", [100, 100, 200, 200], 0.1)], score=0.1, refine_iou=0.1),
            "f1.png": self.doc("reference", [self.obj("car", [100, 100, 200, 200], 0.1)], score=0.1, refine_iou=0.1),
            "f2.png": self.doc("new", []),
            "f3.png": self.doc("auto", [], score=0.1, refine_iou=0.1),
        }
        self.assertEqual(analyze_suspicions(["f0.png", "f1.png", "f2.png", "f3.png"], docs, stale={"f3.png"}), {})

    def test_suspicion_in_api_and_edit_refresh(self):
        p = self.project()
        p.edit(0, 0, "reference", [self.box])
        self.commit_doc(
            p,
            1,
            state="auto",
            objects=[dict(self.box, confidence=0.5)],
            initial=[dict(self.box, confidence=0.5)],
            score=0.5,
            refine_iou=0.3,
            task="detection",
        )
        snap = p.snapshot()
        self.assertIsNone(snap["images"][0]["suspect"])
        self.assertEqual(snap["images"][1]["suspect"]["flags"], ["low", "refine"])
        key = perform("open", {"source": str(self.src), "out": str(self.out), "task": "detection"})["key"]
        f = perform("frame", {"key": key, "i": 1})
        self.assertEqual(f["suspect"]["flags"], ["low", "refine"])
        self.assertEqual(f["refine_iou"], 0.3)
        r = perform("edit", {"key": key, "i": 1, "version": f["version"], "action": "confirm", "objects": [self.box]})
        self.assertIsNone(r["frame"]["suspect"])
        self.assertNotIn("b.png", r["suspects"])
        snap2 = perform("list", {"key": key})
        self.assertIsNone(snap2["images"][1]["suspect"])
        # Reverting the first commit restores refine_iou so refinement hints keep working.
        q = workbench.active
        d = q.frame(1)
        rev = [h["id"] for h in q.history(1) if h["state"] == "auto"][0]
        back = q.revert(1, d["version"], rev)
        self.assertEqual(back["state"], "auto")
        self.assertEqual(back["refine_iou"], 0.3)
        sus = q.suspicion_map()["b.png"]
        self.assertIn("refine", sus["flags"])

    def test_batch_records_refine_iou(self):
        key = perform("open", {"source": str(self.src), "out": str(self.out), "task": "detection"})["key"]
        perform("edit", {"key": key, "i": 0, "version": 0, "action": "reference", "objects": [self.box]})

        class FakeEngine:
            def fit_references(self, inputs):
                self.fitted = len(inputs)

            def predict_image(self, frame, image_path="", return_heatmaps=False):
                h, w = frame.shape[:2]
                return ImageAnnotation(
                    str(image_path), Path(image_path).name, w, h, objects=[], min_confidence=0.9, refine_iou=0.42
                )

        with patch.object(workbench, "build_engine", return_value=FakeEngine()):
            self.assertTrue(perform("start", {"key": key, "scope": "remaining"})["running"])
            st = {}
            for _ in range(300):
                st = perform("status", {"key": key})
                if not st["running"]:
                    break
                time.sleep(0.02)
            self.assertFalse(st["running"], st)
        p = workbench.active
        f = p.frame(1)
        self.assertEqual(f["state"], "auto")
        self.assertAlmostEqual(f["refine_iou"], 0.42)
        self.assertIn("refine", p.suspicion_map()["b.png"]["flags"])

    def test_report_is_read_only_and_exports(self):
        p = self.project()
        p.edit(0, 0, "reference", [self.box])
        p.edit(1, 0, "confirm", [self.box])
        self.commit_doc(
            p,
            2,
            state="auto",
            objects=[dict(self.box, bbox=[300, 100, 420, 220], confidence=0.3)],
            initial=[dict(self.box, bbox=[300, 100, 420, 220], confidence=0.3)],
            score=0.3,
            refine_iou=0.5,
            task="detection",
        )
        # Fresh project preview is read-only and does not create the output directory.
        fresh_out = self.root / "fresh_output"
        fresh = Project(str(self.src), str(fresh_out), "detection")
        preview = fresh.progress_report()
        self.assertEqual(preview["summary"]["total"], 4)
        self.assertEqual(preview["summary"]["pending"], 0)
        self.assertFalse(fresh_out.exists())
        self.assertRaises(ValueError, fresh.export_progress_report)

        before_version, before_docs, before_versions = p.meta_version, json.dumps(p.docs, sort_keys=True), dict(p.versions)
        before_hist = len(p.history(1))
        key = perform("open", {"source": str(self.src), "out": str(self.out), "task": "detection"})["key"]
        r = perform("report", {"key": key})
        self.assertNotIn("paths", r)
        self.assertFalse((self.out / "reports").exists())
        self.assertEqual(p.meta_version, before_version)
        self.assertEqual(json.dumps(p.docs, sort_keys=True), before_docs)
        self.assertEqual(p.versions, before_versions)
        self.assertEqual(len(p.history(1)), before_hist)
        self.assertEqual(r["summary"]["total"], len(self.names))
        self.assertEqual(r["summary"]["pending"], 1)
        self.assertEqual(r["summary"]["reviewed"], 1)
        self.assertEqual(r["summary"]["suspect_frames"], 1)
        self.assertEqual(r["summary"]["suspect_high_priority"], 1)
        self.assertIn("# DINO Labeler 1.4 · 进度与交接清单", r["markdown"])
        self.assertIn("交接核对清单", r["markdown"])
        self.assertIn("- [ ]", r["markdown"])
        self.assertIn("c.png", r["markdown"])
        self.assertIn("低置信度", r["markdown"])
        data = json.loads(r["json"])
        self.assertEqual(data["tool"], "DINO Labeler 1.4")
        self.assertEqual(len(data["frames"]), len(self.names))
        self.assertEqual(data["frames"][2]["suspect"]["flags"], ["low", "refine"])
        self.assertTrue(any(c["key"] == "suspect" and not c["done"] for c in data["checklist"]))
        self.assertFalse((self.out / "reports").exists())

        exported = perform("report_export", {"key": key})
        md_path, json_path = Path(exported["paths"]["markdown"]), Path(exported["paths"]["json"])
        self.assertEqual(md_path.parent, self.out / "reports")
        self.assertTrue(md_path.is_file() and json_path.is_file())
        self.assertEqual(md_path.name, "handoff_checklist_v14.md")
        self.assertEqual(json_path.name, "progress_v14.json")
        self.assertEqual(md_path.read_text(encoding="utf-8"), exported["markdown"])
        self.assertEqual(json.loads(json_path.read_text(encoding="utf-8"))["tool"], "DINO Labeler 1.4")
        # Exporting the report must not touch the project database or label versions.
        self.assertEqual(p.meta_version, before_version)
        self.assertEqual(json.dumps(p.docs, sort_keys=True), before_docs)
        self.assertEqual(p.versions, before_versions)
        self.assertEqual(len(p.history(1)), before_hist)
        # A reopened project still passes the empty-directory guard because the DB exists.
        reopened = Project(str(self.src), str(self.out), "detection")
        self.assertEqual(reopened.frame(2)["state"], "auto")
        # Once all review work is done the checklist marks it complete.
        p.edit(2, p.frame(2)["version"], "confirm", [self.box])
        all_done = p.progress_report()
        self.assertEqual(all_done["summary"]["pending"], 0)
        self.assertTrue(any(c["key"] == "review" and c["done"] for c in all_done["data"]["checklist"]))


class TestV14(unittest.TestCase):
    def setUp(self):
        workbench.POINT_FEATURE_CACHE.clear()
        self.addCleanup(workbench.POINT_FEATURE_CACHE.clear)
        self._old_job = workbench.job.copy()
        self._old_active, self._old_session = workbench.active, workbench.session
        self.addCleanup(self._restore_job)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "imgs"
        self.src.mkdir()
        self.out = self.root / "out_v14"
        self.box = dict(category="car", bbox=[4, 4, 28, 28], confidence=None)
        scene_img, _ = self._make_scene()
        for name in ("a", "b", "c"):
            imwrite_unicode(self.src / (name + ".png"), scene_img)

    def _restore_job(self):
        workbench.job.clear()
        workbench.job.update(self._old_job)
        workbench.active, workbench.session = self._old_active, self._old_session

    @staticmethod
    def _make_scene():
        import torch

        h = w = 64
        gh = gw = 8
        img = np.full((h, w, 3), 40, np.uint8)
        img[4:28, 4:28] = (200, 40, 40)
        img[4:28, 36:60] = (200, 40, 40)
        fg = np.array([0.0, 1.0, 0.0, 0.0], np.float32)
        bg = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
        fg_img = np.zeros((h, w), np.float32)
        fg_img[4:28, 4:28] = 1.0
        fg_img[4:28, 36:60] = 1.0
        frac = fg_img.reshape(gh, 8, gw, 8).mean(axis=(1, 3))
        feat = bg[None, None, :] * (1 - frac[..., None]) + fg[None, None, :] * frac[..., None]
        feat = feat / np.linalg.norm(feat, axis=-1, keepdims=True)
        from dinolabeler.backbone import DenseFeatureOutput

        fo = DenseFeatureOutput(
            features=torch.from_numpy(feat),
            grid_h=gh,
            grid_w=gw,
            orig_h=h,
            orig_w=w,
            resized_h=h,
            resized_w=w,
            infer_ms=0.0,
        )
        return img, fo

    def test_segment_point_single_instance_modes(self):
        from dinolabeler.engine import DINOAutoLabeler, LabelerConfig

        img, fo = self._make_scene()
        for mode in ("grabcut", "guided"):
            eng = DINOAutoLabeler(None, LabelerConfig(task_mode="segmentation", refinement_mode=mode, min_area=16))
            obj = eng.segment_point(img, (16, 16), "car", feat_out=fo)
            self.assertEqual(obj.category, "car")
            self.assertEqual(obj.shape_type, "polygon")
            self.assertLess(obj.bbox[0], 10)
            self.assertLess(obj.bbox[2], 32)
            self.assertGreater(obj.bbox[2] - obj.bbox[0], 16)
            left_mask = int(obj.mask[0:32, 0:32].sum())
            right_mask = int(obj.mask[0:32, 32:64].sum())
            self.assertGreater(left_mask, 200)
            self.assertEqual(right_mask, 0)

        det = DINOAutoLabeler(None, LabelerConfig(task_mode="detection", refinement_mode="grabcut", min_area=16))
        od = det.segment_point(img, (48, 16), "truck", feat_out=fo)
        self.assertEqual(od.shape_type, "rectangle")
        self.assertEqual(od.category, "truck")
        self.assertGreater(od.bbox[0], 32)
        self.assertGreater(od.bbox[2], 56)

        raw = DINOAutoLabeler(None, LabelerConfig(task_mode="segmentation", refinement_mode="raw", min_area=16))
        oraw = raw.segment_point(img, (16, 16), "car", feat_out=fo)
        self.assertLess(oraw.bbox[2], 32)

    def test_segment_point_errors_and_fallback_backbone(self):
        import torch
        from dinolabeler.backbone import DenseFeatureOutput
        from dinolabeler.engine import DINOAutoLabeler, LabelerConfig

        img, fo = self._make_scene()
        bg = np.broadcast_to(np.array([1.0, 0, 0, 0], np.float32), (8, 8, 4)).copy()
        fo_u = DenseFeatureOutput(torch.from_numpy(bg), 8, 8, 64, 64, 64, 64, 0.0)
        eng = DINOAutoLabeler(None, LabelerConfig())
        with self.assertRaises(ValueError):
            eng.segment_point(img, (16, 16), "car", feat_out=fo_u)
        with self.assertRaises(ValueError):
            eng.segment_point(img, (-1, 16), "car", feat_out=fo)
        with self.assertRaises(ValueError):
            eng.segment_point(img, (16, 64), "car", feat_out=fo)
        with self.assertRaises(ValueError):
            eng.segment_point(img, (16, 16), "", feat_out=fo)

        class FakeBB:
            def __init__(self, out):
                self.out = out
                self.calls = 0

            def extract_dense_features(self, image_bgr, input_size=672):
                self.calls += 1
                return self.out

        bb = FakeBB(fo)
        eng2 = DINOAutoLabeler(bb, LabelerConfig())
        got = eng2.segment_point(img, (16, 16), "car")
        self.assertIsNotNone(got)
        self.assertEqual(bb.calls, 1)

    def test_point_cut_api_readonly_and_cache(self):
        from dinolabeler.engine import DINOAutoLabeler

        img, fo = self._make_scene()

        class FakeBB:
            model_name = "fake-dino"

            def __init__(self):
                self.calls = 0

            def extract_dense_features(self, frame, input_size=672):
                self.calls += 1
                return fo

        bb = FakeBB()

        from dinolabeler import LabelerConfig

        class FakeEngine:
            def __init__(self, task="detection"):
                self.backbone = bb
                self.config = LabelerConfig(
                    input_size=224,
                    task_mode=task,
                    refinement_mode="grabcut",
                    preserve_edges=(task == "segmentation"),
                    min_area=16,
                )

            def segment_point(self, frame, point_xy, category, feat_out=None):
                real = DINOAutoLabeler(None, self.config)
                return real.segment_point(frame, point_xy, category, feat_out=feat_out)

        opened = perform("open", {"source": str(self.src), "out": str(self.out), "task": "detection"})
        key = opened["key"]
        self.assertFalse(self.out.exists())

        with patch.object(workbench, "build_engine", side_effect=lambda s: FakeEngine(s["task"])):
            r1 = perform("point_cut", {"key": key, "i": 0, "x": 16, "y": 16, "category": "car"})
            self.assertFalse(self.out.exists(), "point_cut must not create project DB or output directory")
            self.assertEqual(bb.calls, 1)
            o1 = r1["object"]
            self.assertIsNone(o1["confidence"])
            self.assertEqual(o1["shape_type"], "rectangle")
            self.assertEqual(o1["category"], "car")
            self.assertLess(o1["bbox"][2], 32)

            r2 = perform("point_cut", {"key": key, "i": 0, "x": 20, "y": 18, "category": "car"})
            self.assertEqual(bb.calls, 1, "second click on same image should hit feature cache")

            perform("point_cut", {"key": key, "i": 1, "x": 16, "y": 16, "category": "car"})
            self.assertEqual(bb.calls, 2)
            perform("point_cut", {"key": key, "i": 2, "x": 16, "y": 16, "category": "car"})
            self.assertEqual(bb.calls, 3)
            self.assertLessEqual(len(workbench.POINT_FEATURE_CACHE), 2)

            # b.png was evicted by LRU (a->b->c keeps b,c? a was evicted at c): clicking a.png reloads features.
            perform("point_cut", {"key": key, "i": 0, "x": 16, "y": 16, "category": "car"})
            self.assertEqual(bb.calls, 4)

            for bad in (
                {"i": 0, "x": -1, "y": 10, "category": "car"},
                {"i": 0, "x": 10, "y": 500, "category": "car"},
                {"i": 0, "x": float("nan"), "y": 10, "category": "car"},
                {"i": 0, "x": 10, "y": 10, "category": "  "},
            ):
                with self.assertRaises(ValueError):
                    perform("point_cut", {"key": key, **bad})

        self.assertIsNone(workbench.active.docs.get("a.png"))
        workbench.job["running"] = True
        with patch.object(workbench, "build_engine", side_effect=lambda s: FakeEngine(s["task"])):
            with self.assertRaises(ValueError):
                perform("point_cut", {"key": key, "i": 0, "x": 16, "y": 16, "category": "car"})
        workbench.job["running"] = False

        # Confirming point-derived objects later must not fabricate `initial` predictions.
        edit = perform(
            "edit",
            {"key": key, "i": 0, "version": 0, "action": "confirm", "objects": [r1["object"]]},
        )
        self.assertEqual(edit["frame"]["state"], "confirmed")
        self.assertIsNone(edit["frame"]["initial"])
        self.assertTrue((self.out / ".dinolabeler.sqlite3").is_file())

    def test_v14_static_and_version_markers(self):
        import project as project_mod

        root = Path(__file__).resolve().parents[1]
        html = (root / "web" / "index.html").read_text(encoding="utf-8")
        js = (root / "web" / "editor.js").read_text(encoding="utf-8")
        self.assertEqual(project_mod.OUTPUT_SUFFIX, "_autolabeled_v14")
        self.assertEqual(project_mod.LEGACY_SUFFIXES, ("_autolabeled_v13", "_autolabeled_v12", "_autolabeled_v11"))
        self.assertIn("<sub>1.4</sub>", html)
        self.assertIn('data-tool="point"', html)
        self.assertIn('data-qf="confirmed"', html)
        self.assertIn('data-qf="todo"', html)
        self.assertIn("handoff_checklist_v14.md", html)
        self.assertIn("progress_v14.json", html)
        self.assertIn("q:'point'", js)
        self.assertIn("'dino-v14','dino-v13','dino-v12','dino-v11'", js)
        self.assertIn("dino-v14-views", js)
        self.assertIn("point_cut", js)
        self.assertNotIn("$('filter').value='todo';$('sort').value='low'", js)


if __name__ == "__main__":
    unittest.main()
