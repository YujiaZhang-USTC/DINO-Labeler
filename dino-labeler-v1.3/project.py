"""Persistent, image-scoped state. Exports are derived from the last committed revision."""
from __future__ import annotations

import json
import math
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from dinolabeler import (
    ImageAnnotation,
    LabeledObject,
    build_category_colors,
    imread_unicode,
    list_images_in_dir,
    load_isat_json,
    load_isat_yaml,
    load_voc_xml,
    render_annotation_overlay_bgr,
    sync_single_image_exports,
)
from dinolabeler.formats import write_classes, yolo_order
from suspicion import analyze_suspicions

FORMATS = {"isat", "yolo_det", "yolo_seg", "voc", "labelme", "vis", "coco"}
DB_NAME = ".dinolabeler.sqlite3"
OUTPUT_SUFFIX = "_autolabeled_v13"
PREVIOUS_SUFFIX = "_autolabeled_v12"
LEGACY_SUFFIX = "_autolabeled_v11"
REVISION_KEEP = 30
REPORT_DIR = "reports"
STATE_LABELS = {
    "new": "未标注",
    "auto": "待复核",
    "draft": "草稿",
    "imported": "已导入",
    "confirmed": "已确认",
    "reference": "参考帧",
    "stale": "文件已变动",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def md_cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def dump(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def unique_names(names):
    result = []
    for raw in names:
        name = str(raw).strip()
        check(
            name and len(name) <= 128 and name != "__background__" and all(ord(c) >= 32 for c in name),
            "类别名无效，请检查空白和换行。",
        )
        if name not in result:
            result.append(name)
    return result


def annotation_objects(ann):
    return [
        dict(
            category=o.category,
            bbox=list(map(float, o.bbox)),
            segmentation=[]
            if o.shape_type == "rectangle"
            else [[float(x), float(y)] for x, y in o.segmentation],
            confidence=float(o.confidence),
            shape_type=o.shape_type,
        )
        for o in ann.objects
    ]


def parse_objects(objects, w, h):
    """Validate editable geometry and recompute all derived fields on the server."""
    clean = []
    for item in objects:
        c = unique_names([item["category"]])[0]
        conf = item.get("confidence")
        if conf is not None:
            conf = float(conf)
            check(math.isfinite(conf) and 0 <= conf <= 1.00001, "置信度超出范围。")
        shape = item.get("shape_type", "rectangle")
        check(shape in {"rectangle", "polygon"}, "未知标注形状。")
        if shape == "rectangle":
            x, y, r, b = [float(x) for x in item["bbox"]]
            points = []
        else:
            points = [[float(x), float(y)] for x, y in item["segmentation"]]
            check(len(points) >= 3 and all(math.isfinite(t) for p in points for t in p), "多边形至少需要三个有效顶点。")
            arr = np.asarray(points, np.float32)
            check(cv2.contourArea(arr) >= 0.5, "多边形面积过小。")
            x, y = map(float, arr.min(axis=0))
            r, b = map(float, arr.max(axis=0))
        # ISAT boxes can extend half a pixel past the first or last pixel center.
        check(
            -0.51 <= x < r <= w + 0.51
            and -0.51 <= y < b <= h + 0.51
            and min(w, r) > max(0.0, x)
            and min(h, b) > max(0.0, y),
            f"{c} 的坐标越界或面积为零。",
        )
        clean.append(
            dict(
                category=c,
                confidence=conf,
                shape_type=shape,
                bbox=[max(0.0, x), max(0.0, y), min(w, r), min(h, b)],
                segmentation=points,
            )
        )
    return clean


def to_annotation(path, data):
    objs = []
    for i, o in enumerate(data["objects"], 1):
        x, y, r, b = o["bbox"]
        pts = o["segmentation"] or [[x, y], [r, y], [r, b], [x, b]]
        c = o["confidence"] if o["confidence"] is not None else 1.0
        area = float(cv2.contourArea(np.asarray(pts, np.float32)))
        objs.append(
            LabeledObject(
                o["category"],
                pts,
                o["bbox"],
                area,
                c,
                c,
                group=i,
                layer=float(i),
                shape_type=o["shape_type"],
            )
        )
    score = data.get("score")
    return ImageAnnotation(
        str(path),
        path.name,
        data["width"],
        data["height"],
        objects=objs,
        is_manual=data["state"] == "confirmed",
        is_reference=data["state"] == "reference",
        min_confidence=score if score is not None else 0.0,
        mean_confidence=sum(o.confidence for o in objs) / max(len(objs), 1),
        infer_ms=data.get("infer_ms", 0.0),
        total_ms=data.get("total_ms", 0.0),
    )


def stamp(path):
    info = path.stat()
    return f"{info.st_size}/{info.st_mtime_ns}"


def read_image(path):
    path = Path(path)
    result = imread_unicode(path)
    check(result is not None, f"无法读取图片 {path.name}")
    return result


def make_doc(w, h):
    return dict(width=w, height=h, objects=[], state="new", score=None, draft=None, initial=None)


def import_doc(image, labels, fmt, classes):
    """Read a legacy folder. Never update its files or assume imported boxes are verified."""
    h, w = read_image(image).shape[:2]
    doc = make_doc(w, h)
    doc["state"] = "imported"
    items = []
    if fmt == "yolo_det":
        for line in labels.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            check(len(parts) == 5, f"{labels.name} 应包含 5 列 YOLO 检测数据，请勿导入分割标签。")
            cid = int(parts[0])
            check(0 <= cid < len(classes), f"{labels.name} 的类别 ID {cid} 在 classes.txt 中不存在。")
            cx, cy, rw, rh = map(float, parts[1:])
            check(all(math.isfinite(v) and 0 <= v <= 1 for v in (cx, cy, rw, rh)), f"{labels.name} 坐标异常。")
            box = [
                max(0, (cx - rw / 2) * w),
                max(0, (cy - rh / 2) * h),
                min(w, (cx + rw / 2) * w),
                min(h, (cy + rh / 2) * h),
            ]
            items.append(dict(category=classes[cid], bbox=box))
    elif fmt == "voc":
        objs = load_voc_xml(labels)
        check(objs is not None, f"VOC 文件损坏 {labels.name}")
        items = objs
    else:
        src = load_isat_json(labels)
        check(isinstance(src, dict) and isinstance(src.get("objects"), list), f"无法读取 ISAT 文件 {labels.name}")
        info = src.get("info") or {}
        check(int(info.get("width", w)) == w and int(info.get("height", h)) == h, f"{labels.name} 尺寸与原图不同。")
        note = str(info.get("note", "")).lower()
        if "reference" in note and "dino-labeler" in note:
            doc["state"] = "reference"
        elif "manual" in note and "dino-labeler" in note:
            doc["state"] = "confirmed"
        for obj in src["objects"]:
            poly = obj.get("segmentation") or []
            hint = str(obj.get("note", ""))
            confidence = float(hint.split("dino_conf=")[1].split()[0]) if "dino_conf=" in hint else None
            items.append(
                dict(
                    category=obj["category"],
                    bbox=obj.get("bbox", []),
                    segmentation=poly,
                    shape_type="polygon" if len(poly) >= 3 else "rectangle",
                    confidence=confidence,
                )
            )
    doc["objects"] = parse_objects(items, w, h)
    doc["score"] = min(
        (o["confidence"] for o in doc["objects"] if o["confidence"] is not None), default=None
    )
    if not doc["objects"] and doc["state"] == "reference":
        doc["state"] = "imported"
    return doc


class Project:
    def __init__(self, source, output="", task="segmentation"):
        check(source.strip().strip('"'), "请填写图片目录。")
        self.src = Path(source.strip().strip('"')).expanduser().resolve()
        self.paths = list_images_in_dir(self.src)
        check(self.paths, "目录中未找到可读图片，请检查路径。")
        check(len({p.stem.casefold() for p in self.paths}) == len(self.paths), "存在同名不同后缀的图片，导出前请先区分文件名。")
        check(task in ("segmentation", "detection"), "任务类型无效。")
        if output.strip():
            self.out = Path(output.strip().strip('"')).resolve()
        else:
            preferred = self.src.with_name(self.src.name + OUTPUT_SUFFIX)
            legacy = None
            for suffix in (PREVIOUS_SUFFIX, LEGACY_SUFFIX):
                candidate = self.src.with_name(self.src.name + suffix)
                if (candidate / DB_NAME).is_file():
                    legacy = candidate
                    break
            # Resume an existing 1.2 or 1.1 project next to the images unless a 1.3 folder already exists.
            self.out = legacy if (legacy is not None and not preferred.exists()) else preferred
        check(self.out != self.src, "新版网页使用独立输出目录，请勿选择原图目录。")
        self.db = self.out / DB_NAME
        self.lock = threading.RLock()
        self.names = {p.name: i for i, p in enumerate(self.paths)}
        self.docs = {}
        self.versions = {}
        self.stamps = {}
        self.stale = set()
        self.settings = dict(
            task=task,
            formats=["isat", "vis"] if task == "segmentation" else ["yolo_det", "voc", "vis"],
            refinement="grabcut" if task == "segmentation" else "guided",
            cursor="",
            source=str(self.src),
        )
        self.cats = load_isat_yaml(self.src)[0] if (self.src / "isat.yaml").exists() else []
        self.meta_version = 0
        if self.db.exists():
            with closing(sqlite3.connect(self.db)) as conn:
                meta = conn.execute("SELECT version,data FROM meta WHERE id=1").fetchone()
                check(meta, "项目数据库不完整，请另选输出目录。")
                self.meta_version, raw = meta
                payload = json.loads(raw)
                self.settings = payload["settings"]
                check(Path(self.settings["source"]) == self.src, "该输出目录属于其他图片项目，请指定新的输出目录。")
                self.cats = payload["categories"]
                for name, sig, version, data in conn.execute("SELECT name,sig,version,data FROM frames"):
                    file = self.src / name
                    if name not in self.names or not file.is_file() or stamp(file) != sig:
                        # Keep the row untouched in the database; restoring the original file re-enables it.
                        self.stale.add(name)
                        continue
                    self.docs[name] = json.loads(data)
                    self.versions[name] = version
                    self.stamps[name] = sig
        elif self.out.exists():
            check(self.out.is_dir() and not any(self.out.iterdir()), "该目录已有其他文件。请选择空目录，旧标注请用“导入已有标注”。")
        self.stamps.update({p.name: stamp(p) for p in self.paths if p.name not in self.stamps})

    def path(self, i):
        check(isinstance(i, int) and 0 <= i < len(self.paths), "图片序号无效。")
        p = self.paths[i]
        check(p.name not in self.stale, f"{p.name} 与原图记录不一致，已跳过。请恢复原图后重新打开项目。")
        check(stamp(p) == self.stamps[p.name], f"{p.name} 已替换，请重新打开项目。")
        return p

    def frame(self, i):
        p = self.path(i)
        doc = self.docs.get(p.name)
        if doc is None:
            h, w = read_image(p).shape[:2]
            doc = make_doc(w, h)
        return dict(doc, index=i, name=p.name, version=self.versions.get(p.name, 0))

    def category_counts(self):
        counts = {}
        for p in self.paths:
            if p.name in self.stale:
                continue
            for o in self.docs.get(p.name, {}).get("objects", []):
                counts[o["category"]] = counts.get(o["category"], 0) + 1
        return counts

    def suspicion_map(self):
        return analyze_suspicions([p.name for p in self.paths], self.docs, self.stale)

    def snapshot(self):
        rows = []
        counts = self.category_counts()
        suspects = self.suspicion_map()
        for i, p in enumerate(self.paths):
            if p.name in self.stale:
                rows.append(
                    dict(name=p.name, state="stale", ref=False, count=0, score=None, version=0, suspect=None)
                )
                continue
            d = self.docs.get(p.name, {})
            draft = d.get("draft") is not None
            rows.append(
                dict(
                    name=p.name,
                    state="draft" if draft else d.get("state", "new"),
                    ref=d.get("state") == "reference",
                    count=len(d["draft"] if draft else d.get("objects", [])),
                    score=d.get("score"),
                    version=self.versions.get(p.name, 0),
                    suspect=suspects.get(p.name),
                )
            )
        return dict(
            source=str(self.src),
            out=str(self.out),
            categories=self.cats,
            counts=counts,
            stale=sorted(self.stale),
            settings=self.settings,
            images=rows,
            cursor=self.names.get(self.settings.get("cursor", ""), 0),
        )

    def commit(self, changes, *, cats=None, settings=None):
        """Persist one revision per update and reject stale writers, including other processes."""
        cats = self.cats if cats is None else cats
        cats = unique_names(
            [
                *cats,
                *(
                    o["category"]
                    for d in changes.values()
                    for o in (d["draft"] if d["draft"] is not None else d["objects"])
                ),
            ]
        )
        settings = settings or self.settings
        self.out.mkdir(parents=True, exist_ok=True)
        if not self.db.exists():
            check(not any(self.out.iterdir()), "输出目录已被其他文件占用，请重新选择。")
        with closing(sqlite3.connect(self.db, timeout=4)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS meta(id INTEGER PRIMARY KEY, version INTEGER, data TEXT)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS frames(name TEXT PRIMARY KEY,sig TEXT,version INTEGER,data TEXT)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS revisions(id INTEGER PRIMARY KEY AUTOINCREMENT,"
                "name TEXT,version INTEGER,data TEXT,created REAL)"
            )
            rec = conn.execute("SELECT version FROM meta WHERE id=1").fetchone()
            check((rec[0] if rec else 0) == self.meta_version, "其他窗口已更新该项目，请重新打开后再保存。")
            conn.execute(
                "INSERT OR REPLACE INTO meta VALUES(1,?,?)",
                (self.meta_version + 1, dump(dict(categories=cats, settings=settings))),
            )
            for name, doc in changes.items():
                self.path(self.names[name])
                nv = self.versions.get(name, 0) + 1
                conn.execute(
                    "INSERT OR REPLACE INTO frames VALUES(?,?,?,?)",
                    (name, self.stamps[name], nv, dump(doc)),
                )
                if doc.get("draft") is None:
                    conn.execute(
                        "INSERT INTO revisions(name,version,data,created) VALUES(?,?,?,?)",
                        (name, nv, dump(doc), time.time()),
                    )
                    conn.execute(
                        "DELETE FROM revisions WHERE name=? AND id NOT IN "
                        "(SELECT id FROM revisions WHERE name=? ORDER BY id DESC LIMIT ?)",
                        (name, name, REVISION_KEEP),
                    )
        self.meta_version += 1
        self.cats, self.settings = cats, settings
        self.docs.update(changes)
        for name in changes:
            self.versions[name] = self.versions.get(name, 0) + 1

    def update_settings(self, opts):
        task = opts.get("task", self.settings["task"])
        check(task in ("detection", "segmentation"), "任务类型错误。")
        formats = opts.get("formats", self.settings["formats"])
        check(formats and set(formats) <= FORMATS, "请选择有效的导出格式。")
        allowed = {
            "model",
            "device",
            "fp16",
            "input_size",
            "refinement",
            "threshold",
            "min_area",
            "similarity",
            "mask_threshold",
            "max_instances",
            "epsilon",
            "merge_gap",
            "purify",
            "preserve_edges",
            "memory",
            "prior",
            "task",
            "formats",
        }
        settings = {**self.settings, **{k: v for k, v in opts.items() if k in allowed}}
        self.commit({}, settings=settings)

    def edit(self, i, version, action, objects):
        d = self.frame(i)
        check(d.pop("version") == version, "图片版本已变化，请重新打开该图片。")
        name = d.pop("name")
        d.pop("index")
        if action == "discard":
            d["draft"] = None
        elif action == "draft":
            items = parse_objects(objects, d["width"], d["height"])
            d["draft"] = None if items == d["objects"] else items
        elif action in ("confirm", "reference", "unreference"):
            items = parse_objects(objects, d["width"], d["height"])
            if action == "reference":
                check(items, "参考图至少需要一个目标。")
            d.update(objects=items, state="reference" if action == "reference" else "confirmed", draft=None)
        else:
            raise ValueError("未知编辑操作。")
        self.commit({name: d}, settings={**self.settings, "cursor": name})
        result = self.frame(i)
        if action not in ("discard", "draft"):
            try:
                self.export([name])
            except Exception as ex:
                result["export_error"] = f"已保存到项目，导出失败。请修复后点“导出”重试。{ex}"
        return result

    def history(self, i):
        p = self.path(i)
        if not self.db.exists():
            return []
        with closing(sqlite3.connect(self.db)) as conn:
            has = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='revisions'"
            ).fetchone()
            if not has:
                return []
            rows = conn.execute(
                "SELECT id,version,data,created FROM revisions WHERE name=? ORDER BY id DESC", (p.name,)
            ).fetchall()
        result = []
        for rid, ver, raw, created in rows:
            d = json.loads(raw)
            result.append(
                dict(id=rid, version=ver, state=d.get("state"), count=len(d.get("objects", [])), created=created)
            )
        return result

    def revert(self, i, version, rev):
        """Restore a committed revision as a new revision so the current state stays recoverable."""
        d = self.frame(i)
        check(d.pop("version") == version, "图片版本已变化，请重新打开该图片。")
        name = d.pop("name")
        d.pop("index")
        check(self.db.exists(), "没有可恢复的历史版本。")
        with closing(sqlite3.connect(self.db)) as conn:
            has = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='revisions'"
            ).fetchone()
            row = (
                conn.execute("SELECT data FROM revisions WHERE id=? AND name=?", (int(rev), name)).fetchone()
                if has
                else None
            )
        check(row, "历史版本不存在。")
        old = json.loads(row[0])
        d.update(
            objects=old.get("objects", []),
            draft=None,
            state=old.get("state", "confirmed"),
            initial=old.get("initial"),
            score=old.get("score"),
            task=old.get("task"),
            infer_ms=old.get("infer_ms", 0.0),
            total_ms=old.get("total_ms", 0.0),
        )
        if "refine_iou" in old:
            d["refine_iou"] = old["refine_iou"]
        else:
            d.pop("refine_iou", None)
        self.commit({name: d}, settings={**self.settings, "cursor": name})
        result = self.frame(i)
        try:
            self.export([name])
        except Exception as ex:
            result["export_error"] = f"已恢复历史版本，导出失败。请修复后点“导出”重试。{ex}"
        return result

    def rename_category(self, old, new):
        """Rename or merge a category across committed labels, drafts and raw predictions, then re-export."""
        check(old in self.cats, "类别不存在。")
        new = unique_names([new])[0]
        check(new != old, "新旧类别名相同。")
        merged = new in self.cats
        cats = []
        for c in self.cats:
            c2 = new if c == old else c
            if c2 not in cats:
                cats.append(c2)
        changes = {}
        for name, doc in self.docs.items():
            d = json.loads(dump(doc))
            hit = False
            for key in ("objects", "draft", "initial"):
                for o in d.get(key) or []:
                    if o["category"] == old:
                        o["category"] = new
                        hit = True
            if hit:
                changes[name] = d
        self.commit(changes, cats=cats)
        # Selected YOLO exports rewrite classes.txt in the new order before the full re-export.
        for fmt in {"yolo_det", "yolo_seg"} & set(self.settings["formats"]):
            folder = self.out / fmt
            if (folder / "classes.txt").is_file():
                write_classes(folder, cats)
        exported, export_error = 0, ""
        if self.annotations():
            try:
                exported = self.export()
            except Exception as ex:
                export_error = str(ex)
        result = dict(changed=len(changes), merged=merged, exported=exported)
        if export_error:
            result["export_error"] = f"类别已更新，但重新导出失败，请修复后点“导出”重试。{export_error}"
        return result

    def import_labels(self, folder, fmt):
        check(not self.docs, "请在空项目中导入标注，避免覆盖当前工作。")
        check(fmt in {"isat", "voc", "yolo_det"}, "请选择 ISAT、YOLO 检测或 VOC。")
        root = Path(folder.strip().strip('"')).resolve() if folder.strip() else self.src
        if (root / fmt).is_dir():
            root = root / fmt
        check(root.is_dir(), "未找到标注目录。")
        cats = []
        if fmt == "yolo_det":
            check((root / "classes.txt").exists(), "缺少 classes.txt，无法安全判断类别编号。")
            cats = yolo_order(root, [])
            check(cats, "classes.txt 为空。")
        if fmt == "isat" and (root / "isat.yaml").exists():
            cats = load_isat_yaml(root)[0]
        ext = {"isat": ".json", "voc": ".xml", "yolo_det": ".txt"}[fmt]
        changes = {}
        for p in self.paths:
            file = root / (p.stem + ext)
            if file.exists():
                changes[p.name] = import_doc(p, file, fmt, cats)
        check(changes, "未找到与图片同名的标注，请确认目录和格式。")
        mode = "segmentation" if fmt == "isat" else "detection"
        self.commit(
            changes,
            cats=cats,
            settings={
                **self.settings,
                "task": mode,
                "formats": [fmt, "vis"],
                "refinement": "grabcut" if fmt == "isat" else "guided",
            },
        )
        return len(changes)

    def annotations(self):
        return [
            to_annotation(self.path(i), self.docs[p.name])
            for i, p in enumerate(self.paths)
            if p.name in self.docs and self.docs[p.name]["state"] != "new"
        ]

    def export(self, names=None):
        """Stage changes first. A failed export can be retried from the database without re-running DINO."""
        fmts = set(self.settings["formats"])
        if fmts & {"yolo_det", "yolo_seg"}:
            check(all(p.stem.casefold() != "classes" for p in self.paths), "图片名 classes 与 YOLO 类别文件冲突。")
        all_anns = self.annotations() if "coco" in fmts or names is None else []
        selected = (
            all_anns
            if names is None
            else [to_annotation(self.path(self.names[n]), self.docs[n]) for n in names]
        )
        check(selected, "尚无可导出的结果，请先确认一张图片或执行自动标注。")
        for fmt in fmts & {"yolo_det", "yolo_seg"}:
            existing = yolo_order(self.out / fmt, [])
            check(existing == self.cats[: len(existing)], f"{fmt}/classes.txt 已被外部改动，请核对后重新导出。")
        colors = build_category_colors(self.cats)
        with tempfile.TemporaryDirectory(dir=self.out, prefix=".export-") as stage:
            stage = Path(stage)
            for n, ann in enumerate(selected):
                vis = (
                    render_annotation_overlay_bgr(read_image(ann.image_path), ann, colors)
                    if "vis" in fmts
                    else None
                )
                use = fmts if n == 0 else fmts - {"coco"}
                if use:
                    sync_single_image_exports(
                        ann,
                        all_anns if "coco" in use else [ann],
                        stage,
                        self.src,
                        False,
                        sorted(use),
                        self.cats,
                        colors,
                        vis,
                    )
            with closing(sqlite3.connect(self.db)) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                check(
                    conn.execute("SELECT version FROM meta WHERE id=1").fetchone()[0] == self.meta_version,
                    "项目已更新，请重新打开后再导出。",
                )
                files = sorted(
                    (f for f in stage.rglob("*") if f.is_file()), key=lambda p: p.name != "classes.txt"
                )
                for f in files:
                    target = self.out / f.relative_to(stage)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    check(target.parent.resolve().parent == self.out, "导出子目录指向外部位置，已停止。")
                    os.replace(f, target)
        return len(selected)

    def progress_report(self):
        """Read-only progress snapshot and handoff checklist derived from current project state."""
        snap = self.snapshot()
        rows = snap["images"]
        counts = {k: 0 for k in STATE_LABELS}
        for r in rows:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
        total = len(rows)
        reviewable = max(0, total - counts["reference"] - counts["stale"])
        pending = counts["auto"] + counts["draft"] + counts["imported"]
        reviewed = counts["confirmed"]
        review_pct = round(reviewed * 100.0 / reviewable, 1) if reviewable > 0 else 0.0
        suspect_rows = [(i, r) for i, r in enumerate(rows) if r.get("suspect")]
        suspect_rows.sort(key=lambda item: (-item[1]["suspect"]["score"], item[0]))
        high_priority = sum(1 for _, r in suspect_rows if r["suspect"]["score"] >= 5)
        cat_counts = snap["counts"]
        cats = list(self.cats)
        for c in cat_counts:
            if c not in cats:
                cats.append(c)
        summary = dict(
            total=total,
            reviewable=reviewable,
            pending=pending,
            reviewed=reviewed,
            review_percent=review_pct,
            suspect_frames=len(suspect_rows),
            suspect_high_priority=high_priority,
            states=counts,
        )
        checklist = [
            dict(
                key="review",
                text=f"复核完成：待复核 {pending} 张（自动 {counts['auto']} / 草稿 {counts['draft']} / 已导入 {counts['imported']}）",
                done=pending == 0,
            ),
            dict(key="new", text=f"无未处理图片（未标注 {counts['new']} 张）", done=counts["new"] == 0),
            dict(
                key="suspect",
                text=f"自动疑点帧已复核清零（当前 {len(suspect_rows)} 张，高优先 {high_priority} 张）",
                done=len(suspect_rows) == 0,
            ),
            dict(key="stale", text=f"无文件已变动帧（当前 {counts['stale']} 张）", done=counts["stale"] == 0),
            dict(
                key="export",
                text="交付前已点击工作台顶部“导出”，同步全部已提交标注（本清单不会修改导出文件）",
                done=False,
            ),
        ]
        s = self.settings
        now = datetime.now().astimezone()
        generated_at = now.isoformat(timespec="seconds")
        task_label = "目标检测" if s.get("task") == "detection" else "实例分割"
        formats = list(s.get("formats") or [])
        suspect_list = [
            dict(
                index=i + 1,
                name=r["name"],
                state=r["state"],
                score=r["suspect"]["score"],
                labels=r["suspect"]["labels"],
                details=r["suspect"]["details"],
            )
            for i, r in suspect_rows
        ]
        frames = [
            dict(
                index=i + 1,
                name=r["name"],
                state=r["state"],
                objects=r["count"],
                score=r["score"],
                suspect=r.get("suspect"),
            )
            for i, r in enumerate(rows)
        ]
        data = dict(
            tool="DINO Labeler 1.3",
            generated_at=generated_at,
            source=str(self.src),
            out=str(self.out),
            task=s.get("task"),
            formats=formats,
            settings=self.settings,
            categories=[dict(name=c, objects=cat_counts.get(c, 0)) for c in cats],
            progress=summary,
            checklist=checklist,
            suspects=suspect_list,
            frames=frames,
        )

        lines = [
            "# DINO Labeler 1.3 · 进度与交接清单",
            "",
            f"- 生成时间：{generated_at}",
            f"- 原图目录：`{self.src}`",
            f"- 工作目录：`{self.out}`",
            f"- 任务类型：{task_label}",
            f"- 模型：`{s.get('model') or '默认'}` · 设备 `{s.get('device', 'auto')}` · 细化 `{s.get('refinement', '')}`",
            f"- 导出格式：{' / '.join(formats) if formats else '（未选择）'}",
            "",
            "## 复核进度",
            "",
            "| 状态 | 数量 |",
            "|---|---:|",
        ]
        for state in ("confirmed", "reference", "auto", "imported", "draft", "new", "stale"):
            lines.append(f"| {STATE_LABELS[state]} | {counts[state]} |")
        lines += [
            f"| **合计** | **{total}** |",
            "",
            f"- 应复核（自动 + 草稿 + 已导入）：**{pending}** 张",
            f"- 已确认：**{reviewed}** / {reviewable} 张（{review_pct:.1f}%，不含参考帧与变动帧）",
            f"- 自动疑点帧：**{len(suspect_rows)}** 张（高优先 score≥5：{high_priority} 张）",
            "",
            "## 交接核对清单",
            "",
        ]
        for item in checklist:
            lines.append(f"- [{'x' if item['done'] else ' '}] {item['text']}")
        lines += ["", "## 类别与目标数（已提交）", "", "| 类别 | 目标数 |", "|---|---:|"]
        if cats:
            for c in cats:
                lines.append(f"| {md_cell(c)} | {cat_counts.get(c, 0)} |")
        else:
            lines.append("| （暂无类别） | 0 |")
        lines += ["", "## 自动疑点帧", ""]
        if suspect_rows:
            lines += ["| 帧号 | 文件 | 状态 | 分数 | 疑点 | 明细 |", "|---:|---|---|---:|---|---|"]
            for i, r in suspect_rows:
                sus = r["suspect"]
                lines.append(
                    f"| {i + 1} | {md_cell(r['name'])} | {STATE_LABELS.get(r['state'], r['state'])} | {sus['score']} | "
                    f"{md_cell('、'.join(sus['labels']))} | {md_cell('；'.join(sus['details']))} |"
                )
        else:
            lines.append("当前没有自动疑点帧。")
        lines += ["", "## 待处理与异常帧", ""]
        attention = [
            (i, r)
            for i, r in enumerate(rows)
            if r["state"] in ("new", "auto", "draft", "imported", "stale")
        ]
        if attention:
            lines += ["| 帧号 | 文件 | 状态 | 目标数 | 置信度 | 疑点 |", "|---:|---|---|---:|---:|---|"]
            for i, r in attention:
                score = "—" if r["score"] is None else f"{r['score']:.2f}"
                sus_txt = "、".join(r["suspect"]["labels"]) if r.get("suspect") else "—"
                lines.append(
                    f"| {i + 1} | {md_cell(r['name'])} | {STATE_LABELS.get(r['state'], r['state'])} | {r['count']} | "
                    f"{score} | {md_cell(sus_txt)} |"
                )
        else:
            lines.append("没有待处理或文件已变动的图片。")
        lines += [
            "",
            "## 逐图状态",
            "",
            "| 帧号 | 文件 | 状态 | 目标数 | 置信度 | 疑点 |",
            "|---:|---|---|---:|---:|---|",
        ]
        for i, r in enumerate(rows):
            score = "—" if r["score"] is None else f"{r['score']:.2f}"
            sus_txt = "、".join(r["suspect"]["labels"]) if r.get("suspect") else "—"
            lines.append(
                f"| {i + 1} | {md_cell(r['name'])} | {STATE_LABELS.get(r['state'], r['state'])} | {r['count']} | "
                f"{score} | {md_cell(sus_txt)} |"
            )
        lines += [
            "",
            "> 本清单由 DINO Labeler 1.3 按当前项目状态只读生成，不会修改标注、草稿、数据库或导出文件。",
            "> 交付前请先在工作台点击一次“导出”，同步全部已提交标注。",
            "",
        ]
        return dict(
            markdown="\n".join(lines),
            data=data,
            json=json.dumps(data, ensure_ascii=False, indent=2),
            summary=summary,
        )

    def export_progress_report(self):
        """Write Markdown/JSON handoff reports under out/reports without touching the project DB."""
        check(self.db.exists(), "请先保存至少一张标注形成项目记录，再导出进度与交接清单。")
        report = self.progress_report()
        folder = self.out / REPORT_DIR
        folder.mkdir(parents=True, exist_ok=True)
        md_path = folder / "handoff_checklist_v13.md"
        json_path = folder / "progress_v13.json"
        for path, text in ((md_path, report["markdown"]), (json_path, report["json"])):
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
        report["paths"] = {"markdown": str(md_path), "json": str(json_path)}
        return report
