"""Annotation format I/O (ISAT, YOLO-Det, YOLO-Seg, LabelMe, COCO) and Windows-safe image utilities."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Default lane-line palette matching D:\front-1014-2\isat.yaml
DEFAULT_ISAT_CATEGORIES: List[Dict[str, str]] = [
    {"name": "__background__", "color": "#000000"},
    {"name": "side_line", "color": "#00ff00"},
    {"name": "front_line", "color": "#0055ff"},
    {"name": "stop_line", "color": "#ff007f"},
    {"name": "exit", "color": "#ff0000"},
]

EXTRA_COLOR_PALETTE: List[str] = [
    "#ffaa00",
    "#00e5ff",
    "#aa55ff",
    "#ffff00",
    "#ff6b6b",
    "#2ecc71",
    "#f39c12",
    "#e84393",
    "#00cec9",
    "#6c5ce7",
]


def _natural_sort_key(path: Path) -> List[object]:
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def list_images_in_dir(image_dir: str | Path) -> List[Path]:
    """List all supported images in a directory using natural filename order."""
    root = Path(image_dir)
    if not root.exists() or not root.is_dir():
        return []
    imgs = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    imgs.sort(key=_natural_sort_key)
    return imgs


def imread_unicode(path: str | Path) -> Optional[np.ndarray]:
    """Read a BGR uint8 image safely even when paths contain non-ASCII (e.g., Chinese) characters."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        raw = np.fromfile(str(p), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: str | Path, image_bgr: np.ndarray, quality: int = 92) -> bool:
    """Write a BGR uint8 image safely to a Unicode path on Windows."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, image_bgr, params)
    if not ok:
        return False
    buf.tofile(str(p))
    return True


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    s = hex_color.strip().lstrip("#")
    if len(s) != 6:
        return (0, 220, 120)
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return (0, 220, 120)


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    r, g, b = hex_to_rgb(hex_color)
    return (b, g, r)


def build_category_colors(
    categories: Sequence[str],
    existing_colors: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Assign deterministic hex colors to all categories (preserving ISAT palette when known)."""
    colors: Dict[str, str] = {item["name"]: item["color"] for item in DEFAULT_ISAT_CATEGORIES}
    if existing_colors:
        colors.update(existing_colors)
    extra_idx = 0
    for name in categories:
        if name not in colors:
            colors[name] = EXTRA_COLOR_PALETTE[extra_idx % len(EXTRA_COLOR_PALETTE)]
            extra_idx += 1
    return colors


def load_isat_yaml(directory: str | Path) -> Tuple[List[str], Dict[str, str]]:
    """Load categories and hex colors from `isat.yaml` if present in `directory`."""
    yaml_path = Path(directory) / "isat.yaml"
    if not yaml_path.exists():
        names = [c["name"] for c in DEFAULT_ISAT_CATEGORIES if c["name"] != "__background__"]
        colors = {c["name"]: c["color"] for c in DEFAULT_ISAT_CATEGORIES}
        return names, colors

    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        labels = data.get("label", [])
        names: List[str] = []
        colors: Dict[str, str] = {"__background__": "#000000"}
        for item in labels:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            color = str(item.get("color", "#00ff00")).strip()
            if not name:
                continue
            colors[name] = color
            if name != "__background__" and name not in names:
                names.append(name)
        if not names:
            names = [c["name"] for c in DEFAULT_ISAT_CATEGORIES if c["name"] != "__background__"]
        return names, colors
    except Exception:
        names = [c["name"] for c in DEFAULT_ISAT_CATEGORIES if c["name"] != "__background__"]
        colors = {c["name"]: c["color"] for c in DEFAULT_ISAT_CATEGORIES}
        return names, colors


def save_isat_yaml(
    out_dir: str | Path,
    categories: Sequence[str],
    color_map: Optional[Dict[str, str]] = None,
) -> Path:
    """Write an ISAT-compatible `isat.yaml` file."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    colors = build_category_colors(categories, color_map)

    entries = [{"color": colors.get("__background__", "#000000"), "name": "__background__"}]
    seen = {"__background__"}
    for name in categories:
        if name and name not in seen:
            seen.add(name)
            entries.append({"color": colors[name], "name": name})

    yaml_path = out / "isat.yaml"
    yaml_text = yaml.safe_dump({"label": entries}, allow_unicode=True, sort_keys=False)
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def load_isat_json(json_path: str | Path) -> Optional[Dict[str, object]]:
    """Load an ISAT JSON annotation file."""
    p = Path(json_path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def polygon_to_mask(segmentation: Sequence[Sequence[float]], height: int, width: int) -> np.ndarray:
    """Rasterize an ISAT polygon `[[x, y], ...]` into a binary uint8 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if not segmentation or len(segmentation) < 3:
        return mask
    pts = np.asarray(segmentation, dtype=np.float32).reshape(-1, 2)
    pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask


def annotation_to_isat_dict(annotation: object, folder_path: str) -> Dict[str, object]:
    """Convert an `ImageAnnotation` object into exact ISAT JSON dictionary schema."""
    objects_out = []
    for idx, obj in enumerate(annotation.objects, start=1):
        seg_pts = [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in obj.segmentation]
        bx1, by1, bx2, by2 = [round(float(v), 2) for v in obj.bbox]
        objects_out.append(
            {
                "category": str(obj.category),
                "group": int(obj.group if obj.group > 0 else idx),
                "segmentation": seg_pts,
                "area": round(float(obj.area), 2),
                "layer": float(obj.layer if obj.layer > 0 else idx),
                "bbox": [bx1, by1, bx2, by2],
                "iscrowd": False,
                "note": f"dino_conf={obj.confidence:.3f}" if getattr(obj, "confidence", None) is not None else "",
            }
        )

    note_str = "auto-labeled by DINO-Labeler"
    if getattr(annotation, "is_manual", False):
        note_str = getattr(annotation, "manual_note", "") or "manual-edited in DINO-Labeler"
    elif getattr(annotation, "is_reference", False):
        note_str = "reference frame in DINO-Labeler"

    return {
        "info": {
            "description": "ISAT",
            "folder": str(folder_path),
            "name": str(annotation.image_name),
            "width": int(annotation.width),
            "height": int(annotation.height),
            "depth": 3,
            "note": note_str,
        },
        "objects": objects_out,
    }


def save_single_isat_annotation(
    annotation: object,
    out_dir: str | Path,
    categories: Sequence[str],
    color_map: Optional[Dict[str, str]] = None,
    source_folder_hint: Optional[str] = None,
) -> Path:
    """Save or overwrite a single image's ISAT `.json` and keep `isat.yaml` up to date."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_cats: List[str] = list(categories)
    for obj in annotation.objects:
        if obj.category not in all_cats:
            all_cats.append(obj.category)
    save_isat_yaml(out, all_cats, color_map)
    stem = Path(annotation.image_name).stem
    payload = annotation_to_isat_dict(annotation, str(source_folder_hint or out))
    json_path = out / f"{stem}.json"
    json_path.write_text(json.dumps(payload, indent=4, ensure_ascii=False), encoding="utf-8")
    return json_path


def save_isat_annotations(
    annotations: Sequence[object],
    out_dir: str | Path,
    categories: Sequence[str],
    color_map: Optional[Dict[str, str]] = None,
    source_folder_hint: Optional[str] = None,
) -> Path:
    """Save per-image ISAT `.json` files plus `isat.yaml` into `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_cats: List[str] = list(categories)
    for ann in annotations:
        for obj in ann.objects:
            if obj.category not in all_cats:
                all_cats.append(obj.category)

    save_isat_yaml(out, all_cats, color_map)
    folder_str = str(source_folder_hint or out)

    for ann in annotations:
        stem = Path(ann.image_name).stem
        payload = annotation_to_isat_dict(ann, folder_str)
        json_path = out / f"{stem}.json"
        json_path.write_text(json.dumps(payload, indent=4, ensure_ascii=False), encoding="utf-8")

    return out


def export_yolo_det(
    annotations: Sequence[object],
    out_dir: str | Path,
    categories: Sequence[str],
) -> Path:
    """Export YOLO object detection `.txt` labels (class cx cy w h normalized) + `classes.txt`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cat_list = [c for c in categories if c != "__background__"]
    for ann in annotations:
        for obj in ann.objects:
            if obj.category not in cat_list:
                cat_list.append(obj.category)
    cat_to_id = {c: i for i, c in enumerate(cat_list)}

    (out / "classes.txt").write_text("\n".join(cat_list) + ("\n" if cat_list else ""), encoding="utf-8")

    for ann in annotations:
        w = max(float(ann.width), 1.0)
        h = max(float(ann.height), 1.0)
        lines: List[str] = []
        for obj in ann.objects:
            cid = cat_to_id[obj.category]
            x1, y1, x2, y2 = obj.bbox
            cx = np.clip(0.5 * (x1 + x2) / w, 0.0, 1.0)
            cy = np.clip(0.5 * (y1 + y2) / h, 0.0, 1.0)
            bw = np.clip((x2 - x1) / w, 0.0, 1.0)
            bh = np.clip((y2 - y1) / h, 0.0, 1.0)
            if bw > 0 and bh > 0:
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        stem = Path(ann.image_name).stem
        (out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return out


def export_yolo_seg(
    annotations: Sequence[object],
    out_dir: str | Path,
    categories: Sequence[str],
) -> Path:
    """Export YOLO-Seg polygon `.txt` labels (class x1 y1 x2 y2 ... normalized) + `classes.txt`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cat_list = [c for c in categories if c != "__background__"]
    for ann in annotations:
        for obj in ann.objects:
            if obj.category not in cat_list:
                cat_list.append(obj.category)
    cat_to_id = {c: i for i, c in enumerate(cat_list)}

    (out / "classes.txt").write_text("\n".join(cat_list) + ("\n" if cat_list else ""), encoding="utf-8")

    for ann in annotations:
        w = max(float(ann.width), 1.0)
        h = max(float(ann.height), 1.0)
        lines: List[str] = []
        for obj in ann.objects:
            if len(obj.segmentation) < 3:
                continue
            cid = cat_to_id[obj.category]
            coords: List[str] = []
            for pt in obj.segmentation:
                nx = float(np.clip(pt[0] / w, 0.0, 1.0))
                ny = float(np.clip(pt[1] / h, 0.0, 1.0))
                coords.append(f"{nx:.6f} {ny:.6f}")
            lines.append(f"{cid} " + " ".join(coords))
        stem = Path(ann.image_name).stem
        (out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return out


def export_labelme(annotations: Sequence[object], out_dir: str | Path) -> Path:
    """Export LabelMe-compatible `.json` files (supports both `polygon` and `rectangle` shapes)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for ann in annotations:
        shapes = []
        for obj in ann.objects:
            stype = getattr(obj, "shape_type", "polygon")
            if stype == "rectangle":
                x1, y1, x2, y2 = [round(float(v), 2) for v in obj.bbox]
                shapes.append(
                    {
                        "label": str(obj.category),
                        "points": [[x1, y1], [x2, y2]],
                        "group_id": int(obj.group) if obj.group > 0 else None,
                        "description": f"dino_conf={obj.confidence:.3f}",
                        "shape_type": "rectangle",
                        "flags": {},
                    }
                )
            else:
                if len(obj.segmentation) < 3:
                    continue
                shapes.append(
                    {
                        "label": str(obj.category),
                        "points": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in obj.segmentation],
                        "group_id": int(obj.group) if obj.group > 0 else None,
                        "description": f"dino_conf={obj.confidence:.3f}",
                        "shape_type": "polygon",
                        "flags": {},
                    }
                )
        payload = {
            "version": "5.4.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": str(ann.image_name),
            "imageData": None,
            "imageHeight": int(ann.height),
            "imageWidth": int(ann.width),
        }
        stem = Path(ann.image_name).stem
        (out / f"{stem}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return out


def save_single_voc_xml(
    annotation: object,
    out_dir: str | Path,
    folder_name: str = "images",
) -> Path:
    """Save a single image's Pascal VOC `.xml` bounding-box annotation (LabelImg compatible)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = str(folder_name)
    ET.SubElement(root, "filename").text = str(annotation.image_name)
    ET.SubElement(root, "path").text = str(annotation.image_path or annotation.image_name)

    src = ET.SubElement(root, "source")
    ET.SubElement(src, "database").text = "DINO-Labeler"

    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(int(annotation.width))
    ET.SubElement(size, "height").text = str(int(annotation.height))
    ET.SubElement(size, "depth").text = "3"
    ET.SubElement(root, "segmented").text = "0"

    for obj in annotation.objects:
        x1, y1, x2, y2 = [float(v) for v in obj.bbox]
        if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
            continue
        ob = ET.SubElement(root, "object")
        ET.SubElement(ob, "name").text = str(obj.category)
        ET.SubElement(ob, "pose").text = "Unspecified"
        ET.SubElement(ob, "truncated").text = "0"
        ET.SubElement(ob, "difficult").text = "0"
        bb = ET.SubElement(ob, "bndbox")
        ET.SubElement(bb, "xmin").text = str(int(round(max(0.0, x1))))
        ET.SubElement(bb, "ymin").text = str(int(round(max(0.0, y1))))
        ET.SubElement(bb, "xmax").text = str(int(round(min(float(annotation.width), x2))))
        ET.SubElement(bb, "ymax").text = str(int(round(min(float(annotation.height), y2))))

    ET.indent(root, space="  ")
    xml_path = out / f"{Path(annotation.image_name).stem}.xml"
    xml_str = ET.tostring(root, encoding="unicode")
    xml_path.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + xml_str + "\n", encoding="utf-8")
    return xml_path


def export_voc_xml(
    annotations: Sequence[object],
    out_dir: str | Path,
    folder_name: str = "images",
) -> Path:
    """Export Pascal VOC `.xml` bounding-box annotation files for all images."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ann in annotations:
        save_single_voc_xml(ann, out, folder_name=folder_name)
    return out


def load_voc_xml(xml_path: str | Path) -> Optional[List[Dict[str, object]]]:
    """Parse bounding-box objects from a Pascal VOC `.xml` file."""
    p = Path(xml_path)
    if not p.exists():
        return None
    try:
        root = ET.fromstring(p.read_text(encoding="utf-8", errors="ignore"))
        out: List[Dict[str, object]] = []
        for ob in root.findall("object"):
            name = (ob.findtext("name") or "").strip()
            bb = ob.find("bndbox")
            if not name or bb is None:
                continue
            xmin = float(bb.findtext("xmin") or 0)
            ymin = float(bb.findtext("ymin") or 0)
            xmax = float(bb.findtext("xmax") or 0)
            ymax = float(bb.findtext("ymax") or 0)
            if xmax > xmin and ymax > ymin:
                out.append({"category": name, "bbox": [xmin, ymin, xmax, ymax]})
        return out
    except Exception:
        return None


def export_coco(
    annotations: Sequence[object],
    out_dir: str | Path,
    categories: Sequence[str],
) -> Path:
    """Export a single COCO JSON file (`annotations_coco.json`)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cat_list = [c for c in categories if c != "__background__"]
    for ann in annotations:
        for obj in ann.objects:
            if obj.category not in cat_list:
                cat_list.append(obj.category)
    cat_to_id = {c: i + 1 for i, c in enumerate(cat_list)}

    images_coco = []
    anns_coco = []
    ann_id = 1

    for img_id, ann in enumerate(annotations, start=1):
        images_coco.append(
            {
                "id": img_id,
                "file_name": str(ann.image_name),
                "width": int(ann.width),
                "height": int(ann.height),
            }
        )
        for obj in ann.objects:
            if len(obj.segmentation) < 3:
                continue
            x1, y1, x2, y2 = obj.bbox
            flat_poly: List[float] = []
            for pt in obj.segmentation:
                flat_poly.append(round(float(pt[0]), 2))
                flat_poly.append(round(float(pt[1]), 2))
            anns_coco.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cat_to_id[obj.category],
                    "segmentation": [flat_poly],
                    "area": round(float(obj.area), 2),
                    "bbox": [round(float(x1), 2), round(float(y1), 2), round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
                    "iscrowd": 0,
                    "score": round(float(obj.confidence), 4),
                }
            )
            ann_id += 1

    coco_payload = {
        "images": images_coco,
        "annotations": anns_coco,
        "categories": [{"id": cid, "name": name, "supercategory": "object"} for name, cid in cat_to_id.items()],
    }
    coco_path = out / "annotations_coco.json"
    coco_path.write_text(json.dumps(coco_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return coco_path


def sync_single_image_exports(
    annotation: object,
    all_annotations: Sequence[object],
    target_out: str | Path,
    src_dir: str | Path,
    in_place: bool,
    export_formats: Sequence[str],
    categories: Sequence[str],
    color_map: Optional[Dict[str, str]] = None,
    vis_overlay_bgr: Optional[np.ndarray] = None,
) -> List[str]:
    """Incrementally write a single manually edited/verified image across all selected export formats."""
    out = Path(target_out)
    out.mkdir(parents=True, exist_ok=True)
    fmts = set(export_formats or ["isat"])

    all_cats = [c for c in categories if c != "__background__"]
    for ann in all_annotations:
        for o in ann.objects:
            if o.category not in all_cats:
                all_cats.append(o.category)
    all_colors = build_category_colors(all_cats, color_map)
    written: List[str] = []

    if "isat" in fmts:
        isat_dir = out if in_place else (out / "isat")
        p = save_single_isat_annotation(annotation, isat_dir, all_cats, all_colors, source_folder_hint=str(src_dir))
        written.append(f"ISAT: {p}")

    if "yolo_seg" in fmts:
        ys_dir = out / "yolo_seg"
        ys_dir.mkdir(parents=True, exist_ok=True)
        cat_to_id = {c: i for i, c in enumerate(all_cats)}
        (ys_dir / "classes.txt").write_text("\n".join(all_cats) + ("\n" if all_cats else ""), encoding="utf-8")
        w, h = max(float(annotation.width), 1.0), max(float(annotation.height), 1.0)
        lines = []
        for obj in annotation.objects:
            if len(obj.segmentation) < 3:
                continue
            cid = cat_to_id[obj.category]
            coords = [f"{float(np.clip(pt[0] / w, 0.0, 1.0)):.6f} {float(np.clip(pt[1] / h, 0.0, 1.0)):.6f}" for pt in obj.segmentation]
            lines.append(f"{cid} " + " ".join(coords))
        p = ys_dir / f"{Path(annotation.image_name).stem}.txt"
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written.append(f"YOLO-Seg: {p}")

    if "yolo_det" in fmts:
        yd_dir = out / "yolo_det"
        yd_dir.mkdir(parents=True, exist_ok=True)
        cat_to_id = {c: i for i, c in enumerate(all_cats)}
        (yd_dir / "classes.txt").write_text("\n".join(all_cats) + ("\n" if all_cats else ""), encoding="utf-8")
        w, h = max(float(annotation.width), 1.0), max(float(annotation.height), 1.0)
        lines = []
        for obj in annotation.objects:
            cid = cat_to_id[obj.category]
            x1, y1, x2, y2 = obj.bbox
            cx = float(np.clip(0.5 * (x1 + x2) / w, 0.0, 1.0))
            cy = float(np.clip(0.5 * (y1 + y2) / h, 0.0, 1.0))
            bw = float(np.clip((x2 - x1) / w, 0.0, 1.0))
            bh = float(np.clip((y2 - y1) / h, 0.0, 1.0))
            if bw > 0 and bh > 0:
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        p = yd_dir / f"{Path(annotation.image_name).stem}.txt"
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written.append(f"YOLO-Det: {p}")

    if "voc" in fmts:
        voc_dir = out / "voc"
        p = save_single_voc_xml(annotation, voc_dir, folder_name=Path(src_dir).name)
        written.append(f"VOC XML: {p}")

    if "labelme" in fmts:
        lm_dir = out / "labelme"
        export_labelme([annotation], lm_dir)
        written.append(f"LabelMe: {lm_dir / (Path(annotation.image_name).stem + '.json')}")

    if "coco" in fmts:
        coco_p = export_coco(all_annotations, out / "coco", all_cats)
        written.append(f"COCO: {coco_p}")

    if "vis" in fmts and vis_overlay_bgr is not None:
        vis_p = out / "vis_preview" / f"{Path(annotation.image_name).stem}_vis.jpg"
        imwrite_unicode(vis_p, vis_overlay_bgr)
        written.append(f"Preview: {vis_p}")

    return written

