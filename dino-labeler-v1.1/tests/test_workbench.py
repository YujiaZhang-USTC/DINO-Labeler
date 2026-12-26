"""Local regression suite. No model downloads, GPU or external image directories required."""
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np

from dinolabeler import imwrite_unicode, evaluate_against_isat_dir, export_yolo_det
from dinolabeler.formats import sync_single_image_exports
from project import Project, to_annotation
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
        self.assertRaises(ValueError, self.project)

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


if __name__ == "__main__":
    unittest.main()
