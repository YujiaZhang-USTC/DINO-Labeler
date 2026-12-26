"""Quantitative evaluator comparing auto-labeled results against Ground-Truth ISAT JSON files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .engine import ImageAnnotation
from .formats import load_isat_json, polygon_to_mask


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = int(np.logical_and(mask_a > 0, mask_b > 0).sum())
    union = int(np.logical_or(mask_a > 0, mask_b > 0).sum())
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def compute_bbox_iou(b1: Optional[Sequence[float]], b2: Optional[Sequence[float]]) -> float:
    if b1 is None or b2 is None:
        return 0.0
    ix1 = max(float(b1[0]), float(b2[0]))
    iy1 = max(float(b1[1]), float(b2[1]))
    ix2 = min(float(b1[2]), float(b2[2]))
    iy2 = min(float(b1[3]), float(b2[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(0.0, float(b1[2]) - float(b1[0])) * max(0.0, float(b1[3]) - float(b1[1]))
    a2 = max(0.0, float(b2[2]) - float(b2[0])) * max(0.0, float(b2[3]) - float(b2[1]))
    union = a1 + a2 - inter
    return float(inter / union) if union > 0.0 else 0.0


def _bbox_from_mask(mask: np.ndarray) -> Optional[List[float]]:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


@dataclass
class CategoryMetrics:
    category: str
    gt_frames: int = 0
    mask_miou: float = 0.0
    bbox_miou: float = 0.0
    precision_50: float = 0.0
    recall_50: float = 0.0
    f1_50: float = 0.0
    tp: int = 0
    fp: int = 0
    fn: int = 0


@dataclass
class EvaluationReport:
    total_images: int
    evaluated_images: int
    reference_images: int
    avg_infer_ms: float
    avg_total_ms: float
    avg_fps: float
    overall_mask_miou: float
    overall_bbox_miou: float
    overall_f1_50: float
    task: str = "segmentation"
    per_category: Dict[str, CategoryMetrics] = field(default_factory=dict)
    per_image_miou: List[Optional[float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "task": self.task,
            "total_images": self.total_images,
            "evaluated_images": self.evaluated_images,
            "reference_images": self.reference_images,
            "avg_infer_ms": round(self.avg_infer_ms, 2),
            "avg_total_ms": round(self.avg_total_ms, 2),
            "avg_fps": round(self.avg_fps, 2),
            "overall_mask_miou": round(self.overall_mask_miou, 4) if self.task != "detection" else None,
            "overall_bbox_miou": round(self.overall_bbox_miou, 4),
            "overall_f1_50": round(self.overall_f1_50, 4),
            "per_category": {
                k: {
                    "gt_frames": v.gt_frames,
                    "mask_miou": round(v.mask_miou, 4) if self.task != "detection" else None,
                    "bbox_miou": round(v.bbox_miou, 4),
                    "precision_50": round(v.precision_50, 4),
                    "recall_50": round(v.recall_50, 4),
                    "f1_50": round(v.f1_50, 4),
                    "tp": v.tp,
                    "fp": v.fp,
                    "fn": v.fn,
                }
                for k, v in self.per_category.items()
            },
        }

    def to_markdown(self) -> str:
        if self.task == "detection":
            lines = [
                "### 检测评测 · 仅使用外接框匹配",
                f"评测 {self.evaluated_images} 张，类别平均框 IoU {self.overall_bbox_miou:.2%}，F1@0.5 {self.overall_f1_50:.2%}",
                "按置信度降序匹配同类真值，每个真值匹配一次，未匹配的真值 IoU 记 0。",
                "",
                "| 类别 | 框 IoU | Precision | Recall | F1@0.5 |",
                "|---|---:|---:|---:|---:|",
            ]
            for c, m in self.per_category.items():
                lines.append(
                    f"| {c} | {m.bbox_miou:.2%} | {m.precision_50:.2%} | {m.recall_50:.2%} | {m.f1_50:.2%} |"
                )
            return "\n".join(lines)
        lines = [
            "### 自动打标 Ground-Truth 量化评测报告（不含参考帧）",
            f"- **参与评测图片数**：{self.evaluated_images} 张（跳过 {self.reference_images} 张参考帧，共 {self.total_images} 张）",
            f"- **平均推理速度**：**{self.avg_fps:.2f} img/s**（DINO 特征 {self.avg_infer_ms:.1f} ms + 细化总计 {self.avg_total_ms:.1f} ms/张）",
            f"- **综合多边形 Mask mIoU**：**{self.overall_mask_miou * 100:.2f}%** | **外接框 BBox mIoU**：**{self.overall_bbox_miou * 100:.2f}%** | **F1@0.5**：**{self.overall_f1_50 * 100:.2f}%**",
            "",
            "| 类别 | 样本帧数 | Mask mIoU | BBox mIoU | Precision@0.5 | Recall@0.5 | F1@0.5 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for cat, m in self.per_category.items():
            lines.append(
                f"| `{cat}` | {m.gt_frames} | **{m.mask_miou * 100:.2f}%** | **{m.bbox_miou * 100:.2f}%** "
                f"| {m.precision_50 * 100:.2f}% | {m.recall_50 * 100:.2f}% | {m.f1_50 * 100:.2f}% |"
            )
        return "\n".join(lines)


def evaluate_against_isat_dir(
    annotations: Sequence[ImageAnnotation],
    gt_dir: str | Path,
    iou_match_thresh: float = 0.50,
    task: str = "segmentation",
) -> Optional[EvaluationReport]:
    """Evaluate predicted `ImageAnnotation` list against ISAT `.json` files in `gt_dir`.

    Skips reference images (`ann.is_reference == True`) so metrics reflect true unseen generalization.
    """
    gt_root = Path(gt_dir)
    if not gt_root.exists():
        return None

    mask_ious_by_cat: Dict[str, List[float]] = {}
    bbox_ious_by_cat: Dict[str, List[float]] = {}
    counts_by_cat: Dict[str, List[int]] = {}  # [tp, fp, fn]
    per_image_miou: List[Optional[float]] = []

    infer_times: List[float] = []
    total_times: List[float] = []
    eval_count = 0
    ref_count = 0

    gt_frames = {}
    for ann in annotations:
        if ann.is_reference:
            ref_count += 1
            per_image_miou.append(None)
            continue

        if ann.total_ms > 0:
            infer_times.append(ann.infer_ms)
            total_times.append(ann.total_ms)

        stem = Path(ann.image_name).stem
        gt_data = load_isat_json(gt_root / f"{stem}.json")
        if not isinstance(gt_data, dict) or not isinstance(gt_data.get("objects"), list):
            per_image_miou.append(None)
            continue

        eval_count += 1
        h, w = int(ann.height), int(ann.width)

        for cat in {o.get("category") for o in gt_data["objects"]}:
            gt_frames[cat] = gt_frames.get(cat, 0) + 1
        if task == "detection":
            gt_boxes = {}
            for obj in gt_data["objects"]:
                box = obj.get("bbox")
                if not box:
                    pts = np.asarray(obj.get("segmentation", []), dtype=float)
                    if len(pts) < 3:
                        continue
                    box = [*pts.min(axis=0), *pts.max(axis=0)]
                gt_boxes.setdefault(obj["category"], []).append(box)
            for category in set(gt_boxes) | {o.category for o in ann.objects}:
                left = list(gt_boxes.get(category, []))
                detected = sorted(
                    [o for o in ann.objects if o.category == category], key=lambda o: -o.confidence
                )
                counts = counts_by_cat.setdefault(category, [0, 0, 0])
                mask_ious_by_cat.setdefault(category, [])
                scores = bbox_ious_by_cat.setdefault(category, [])
                tp = 0
                pending = []
                for obj in detected:
                    values = [compute_bbox_iou(obj.bbox, g) for g in left]
                    if values and max(values) >= iou_match_thresh:
                        j = int(np.argmax(values))
                        scores.append(values[j])
                        left.pop(j)
                        tp += 1
                    else:
                        pending.append(obj)
                counts[0] += tp
                counts[1] += len(detected) - tp
                counts[2] += len(left)
                for obj in pending:
                    if not left:
                        break
                    values = [compute_bbox_iou(obj.bbox, g) for g in left]
                    j = int(np.argmax(values))
                    scores.append(values[j])
                    left.pop(j)
                scores.extend([0.0] * len(left))
            per_image_miou.append(None)
            continue

        # Group GT masks/bboxes by category
        gt_by_cat: Dict[str, List[Tuple[np.ndarray, List[float]]]] = {}
        for o in gt_data.get("objects", []):
            c = str(o.get("category", "")).strip()
            if not c:
                continue
            m = polygon_to_mask(o.get("segmentation", []), h, w)
            bb = o.get("bbox") or _bbox_from_mask(m) or [0.0, 0.0, 0.0, 0.0]
            gt_by_cat.setdefault(c, []).append((m, [float(v) for v in bb]))

        pred_by_cat: Dict[str, List[Tuple[np.ndarray, List[float]]]] = {}
        for o in ann.objects:
            m = o.mask if o.mask is not None else polygon_to_mask(o.segmentation, h, w)
            pred_by_cat.setdefault(o.category, []).append((m, [float(v) for v in o.bbox]))

        cats_present = sorted(set(gt_by_cat.keys()) | set(pred_by_cat.keys()))
        frame_ious: List[float] = []

        for c in cats_present:
            gt_list = gt_by_cat.get(c, [])
            pr_list = pred_by_cat.get(c, [])
            counts_by_cat.setdefault(c, [0, 0, 0])

            # Union semantic mask & bbox IoU for the category on this frame
            if gt_list or pr_list:
                gt_union = np.zeros((h, w), dtype=np.uint8)
                for m, _ in gt_list:
                    gt_union |= m
                pr_union = np.zeros((h, w), dtype=np.uint8)
                for m, _ in pr_list:
                    pr_union |= m

                miou = compute_mask_iou(pr_union, gt_union)
                biou = compute_bbox_iou(_bbox_from_mask(pr_union), _bbox_from_mask(gt_union))
                mask_ious_by_cat.setdefault(c, []).append(miou)
                bbox_ious_by_cat.setdefault(c, []).append(biou)
                frame_ious.append(miou)

            # Greedy instance matching at mask IoU >= iou_match_thresh
            matched_gt = set()
            for pm, _ in pr_list:
                best_iou = -1.0
                best_gi = -1
                for gi, (gm, _) in enumerate(gt_list):
                    if gi in matched_gt:
                        continue
                    iou_val = compute_mask_iou(pm, gm)
                    if iou_val > best_iou:
                        best_iou = iou_val
                        best_gi = gi
                if best_gi >= 0 and best_iou >= iou_match_thresh:
                    matched_gt.add(best_gi)
                    counts_by_cat[c][0] += 1  # TP
                else:
                    counts_by_cat[c][1] += 1  # FP
            counts_by_cat[c][2] += len(gt_list) - len(matched_gt)  # FN

        per_image_miou.append(float(sum(frame_ious) / len(frame_ious)) if frame_ious else None)

    if eval_count == 0:
        return None

    per_cat_metrics: Dict[str, CategoryMetrics] = {}
    for c in sorted(mask_ious_by_cat.keys()):
        tp, fp, fn = counts_by_cat.get(c, [0, 0, 0])
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_cat_metrics[c] = CategoryMetrics(
            category=c,
            gt_frames=gt_frames.get(c, 0),
            mask_miou=float(np.mean(mask_ious_by_cat[c])) if mask_ious_by_cat[c] else 0.0,
            bbox_miou=float(np.mean(bbox_ious_by_cat[c])) if bbox_ious_by_cat[c] else 0.0,
            precision_50=prec,
            recall_50=rec,
            f1_50=f1,
            tp=tp,
            fp=fp,
            fn=fn,
        )

    avg_infer = float(np.mean(infer_times)) if infer_times else 0.0
    avg_total = float(np.mean(total_times)) if total_times else 0.0
    avg_fps = (1000.0 / avg_total) if avg_total > 0 else 0.0

    overall_mask = (
        float(np.mean([m.mask_miou for m in per_cat_metrics.values()])) if per_cat_metrics else 0.0
    )
    overall_bbox = (
        float(np.mean([m.bbox_miou for m in per_cat_metrics.values()])) if per_cat_metrics else 0.0
    )
    overall_f1 = float(np.mean([m.f1_50 for m in per_cat_metrics.values()])) if per_cat_metrics else 0.0

    return EvaluationReport(
        task=task,
        total_images=len(annotations),
        evaluated_images=eval_count,
        reference_images=ref_count,
        avg_infer_ms=avg_infer,
        avg_total_ms=avg_total,
        avg_fps=avg_fps,
        overall_mask_miou=overall_mask,
        overall_bbox_miou=overall_bbox,
        overall_f1_50=overall_f1,
        per_category=per_cat_metrics,
        per_image_miou=per_image_miou,
    )
