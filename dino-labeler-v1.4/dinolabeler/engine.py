"""Core multi-class, one-shot / few-shot DINO Auto-Labeler engine.

Pipeline:
1. Reference Prompt Purification:
   Given 1 (or more) reference images with user bounding boxes (or existing polygons),
   extract dense DINOv2 / DINOv3 patch features, compute background-contrast saliency
   inside each box, and run Guided Filter + ROI-GrabCut to obtain a clean pixel mask
   (essential for thin, diagonal, or curved lane lines where rectangular boxes contain
   mostly road background).
2. Multi-Class Discriminative Prototype Bank:
   Build a unified L2-normalized token bank combining hard-negative background tokens
   (class 0) and purified foreground tokens for every labeled category (classes 1..K).
3. Batch Directory Propagation:
   For every other image in the directory:
   - Compute joint multi-class temperature-scaled k-NN posterior probabilities
   - Gate by raw cosine similarity to each class's foreground tokens (rejects absent classes)
   - Optionally blend with mild short-term adaptive memory & spatial prior (sequential mode)
   - Refine each active class's probability map via Guided Filter + ROI-GrabCut
   - Resolve multi-class pixel overlaps by highest refined probability
   - Extract filtered multi-instance contours, simplified ISAT polygons, areas, and tight bboxes.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from .backbone import DINOBackbone, DenseFeatureOutput
from .formats import imread_unicode, list_images_in_dir
from .refinement import (
    ExtractedInstance,
    simplify_contour,
    extract_instances_from_mask,
    purify_reference_box_mask,
    refine_target_mask,
)

BBox = Tuple[float, float, float, float]


@dataclass
class PromptBox:
    """Single user prompt on a reference image (box or pre-supplied mask)."""

    category: str
    bbox: BBox  # (x1, y1, x2, y2) in pixels
    mask: Optional[np.ndarray] = None  # Optional pre-supplied binary uint8 mask (H, W)
    refine_box: bool = True


@dataclass
class LabeledObject:
    """Single detected/labeled object instance (supports both polygon segmentation and rectangle detection)."""

    category: str
    segmentation: List[List[float]]
    bbox: List[float]  # [x1, y1, x2, y2]
    area: float
    confidence: float
    raw_sim: float
    group: int = 1
    layer: float = 1.0
    mask: Optional[np.ndarray] = None
    shape_type: str = "polygon"  # "polygon" | "rectangle"


@dataclass
class ImageAnnotation:
    """Complete annotation output for one image."""

    image_path: str
    image_name: str
    width: int
    height: int
    objects: List[LabeledObject] = field(default_factory=list)
    min_confidence: float = 1.0
    mean_confidence: float = 1.0
    refine_iou: float = 1.0
    infer_ms: float = 0.0
    total_ms: float = 0.0
    is_reference: bool = False
    is_manual: bool = False
    manual_note: str = ""
    heatmaps: Optional[Dict[str, np.ndarray]] = None


@dataclass
class LabelerConfig:
    """Hyperparameters for DINOAutoLabeler."""

    task_mode: str = "segmentation"  # "segmentation" | "detection"
    input_size: int = 672
    refinement_mode: str = "grabcut"  # "grabcut" | "guided" | "raw"
    topk: int = 15
    temperature: float = 0.07
    score_threshold: float = 0.40
    min_fg_sim: float = 0.42
    mask_threshold: float = 0.40
    grabcut_fg_thresh: float = 0.72
    grabcut_pr_fg_thresh: float = 0.35
    grabcut_iters: int = 3
    guided_radius: int = 10
    guided_eps: float = 2e-3
    min_area: int = 36
    max_instances_per_class: int = 0  # 0 = unlimited (multi-instance)
    polygon_epsilon: float = 1.2
    morph_close_kernel: int = 3
    box_merge_gap: int = 0  # Detection mode: merge same-class boxes separated by <= gap px
    purify_reference_boxes: bool = True
    sequential_memory: bool = False
    memory_size: int = 4
    preserve_edges: bool = False
    anchor_weight: float = 0.72
    memory_update_threshold: float = 0.62
    spatial_prior_weight: float = 0.0  # 0.0 = fully translation-invariant; >0 for fixed-camera lanes
    max_fg_tokens_per_ref: int = 180
    max_bg_tokens_per_ref: int = 360


def _subsample_tokens(tokens: torch.Tensor, max_tokens: int) -> torch.Tensor:
    n = tokens.shape[0]
    if n <= max_tokens:
        return tokens
    idx = torch.linspace(0, n - 1, steps=max_tokens, device=tokens.device).long()
    return tokens[idx]


def _clamp_bbox(bbox: BBox, width: int, height: int) -> BBox:
    x1, y1, x2, y2 = bbox
    lx1 = max(0.0, min(float(min(x1, x2)), width - 2.0))
    ly1 = max(0.0, min(float(min(y1, y2)), height - 2.0))
    lx2 = max(lx1 + 2.0, min(float(max(x1, x2)), width - 1.0))
    ly2 = max(ly1 + 2.0, min(float(max(y1, y2)), height - 1.0))
    return (lx1, ly1, lx2, ly2)


def _bbox_to_patch_box(bbox: BBox, w: int, h: int, gw: int, gh: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    px1 = max(0, min(gw - 1, int(math.floor(x1 / max(w, 1) * gw))))
    py1 = max(0, min(gh - 1, int(math.floor(y1 / max(h, 1) * gh))))
    px2 = max(px1 + 1, min(gw, int(math.ceil(x2 / max(w, 1) * gw))))
    py2 = max(py1 + 1, min(gh, int(math.ceil(y2 / max(h, 1) * gh))))
    return px1, py1, px2, py2


def _make_rect_labeled_object(
    category: str,
    bbox_xyxy: Sequence[float],
    width: int,
    height: int,
    confidence: float = 1.0,
    raw_sim: float = 1.0,
    group: int = 1,
) -> LabeledObject:
    """Create a crisp rectangular `LabeledObject` (4-corner polygon + tight bbox + binary mask)."""
    x1 = float(np.clip(min(bbox_xyxy[0], bbox_xyxy[2]), 0.0, max(width - 1.0, 0.0)))
    y1 = float(np.clip(min(bbox_xyxy[1], bbox_xyxy[3]), 0.0, max(height - 1.0, 0.0)))
    x2 = float(np.clip(max(bbox_xyxy[0], bbox_xyxy[2]), 0.0, max(width - 1.0, 0.0)))
    y2 = float(np.clip(max(bbox_xyxy[1], bbox_xyxy[3]), 0.0, max(height - 1.0, 0.0)))
    seg = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[int(math.floor(y1)) : int(math.ceil(y2)) + 1, int(math.floor(x1)) : int(math.ceil(x2)) + 1] = 1
    area = float(max(0.0, x2 - x1) * max(0.0, y2 - y1))
    return LabeledObject(
        category=category,
        segmentation=seg,
        bbox=[x1, y1, x2, y2],
        area=area,
        confidence=float(confidence),
        raw_sim=float(raw_sim),
        group=group,
        layer=float(group),
        mask=mask,
        shape_type="rectangle",
    )


def _merge_nearby_rect_objects(
    objs: List[LabeledObject],
    gap_px: int,
    width: int,
    height: int,
) -> List[LabeledObject]:
    """Iteratively merge same-class rectangular detection boxes separated by `<= gap_px` pixels."""
    if gap_px <= 0 or len(objs) <= 1:
        return objs

    merged = list(objs)
    changed = True
    while changed:
        changed = False
        used = [False] * len(merged)
        next_round: List[LabeledObject] = []
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            x1, y1, x2, y2 = cur.bbox
            conf = cur.confidence
            rsim = cur.raw_sim
            used[i] = True

            for j in range(i + 1, len(merged)):
                if used[j] or merged[j].category != cur.category:
                    continue
                ox1, oy1, ox2, oy2 = merged[j].bbox
                if not (ox2 + gap_px < x1 or ox1 - gap_px > x2 or oy2 + gap_px < y1 or oy1 - gap_px > y2):
                    x1 = min(x1, ox1)
                    y1 = min(y1, oy1)
                    x2 = max(x2, ox2)
                    y2 = max(y2, oy2)
                    conf = max(conf, merged[j].confidence)
                    rsim = max(rsim, merged[j].raw_sim)
                    used[j] = True
                    changed = True

            next_round.append(
                _make_rect_labeled_object(cur.category, [x1, y1, x2, y2], width, height, conf, rsim)
            )
        merged = next_round
    return merged


def _mask_to_labeled_objects(
    mask: np.ndarray,
    category: str,
    polygon_epsilon: float = 1.2,
    min_area: int = 16,
    confidence: float = 1.0,
    raw_sim: float = 1.0,
    preserve_edges: bool = False,
) -> List[LabeledObject]:
    """Convert a binary mask (e.g., purified reference prompt mask) to LabeledObject list."""
    h, w = mask.shape[:2]
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[LabeledObject] = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        cnt = simplify_contour(cnt, float(polygon_epsilon), preserve_edges)
        pts = cnt.reshape(-1, 2).astype(np.float32)
        if len(pts) < 3:
            continue
        seg = [[float(p[0]), float(p[1])] for p in pts]
        x1 = float(np.clip(pts[:, 0].min(), 0.0, w - 1.0))
        y1 = float(np.clip(pts[:, 1].min(), 0.0, h - 1.0))
        x2 = float(np.clip(pts[:, 0].max(), 0.0, w - 1.0))
        y2 = float(np.clip(pts[:, 1].max(), 0.0, h - 1.0))
        comp_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(comp_mask, [np.round(pts).astype(np.int32)], 1)
        out.append(
            LabeledObject(
                category=category,
                segmentation=seg,
                bbox=[x1, y1, x2, y2],
                area=area,
                confidence=confidence,
                raw_sim=raw_sim,
                mask=comp_mask,
            )
        )
    return out


class DINOAutoLabeler:
    """Multi-class one-shot / few-shot image directory auto-labeler powered by DINOv2 / DINOv3."""

    def __init__(self, backbone: DINOBackbone, config: Optional[LabelerConfig] = None) -> None:
        self.backbone = backbone
        self.config = config or LabelerConfig()

        self.categories: List[str] = []
        self.anchor_bg: Optional[torch.Tensor] = None
        self.anchor_fg: Dict[str, torch.Tensor] = {}
        self.anchor_bank: Optional[torch.Tensor] = None
        self.anchor_bank_labels: Optional[torch.Tensor] = None
        self.spatial_priors: Dict[str, np.ndarray] = {}

        # Optional short-term sliding memory for sequential frame directories
        self.mem_bg: Deque[torch.Tensor] = deque(maxlen=max(1, self.config.memory_size))
        self.mem_fg: Dict[str, Deque[torch.Tensor]] = {}
        self.fitted: bool = False

    def segment_point(
        self,
        image_bgr: np.ndarray,
        point_xy: Sequence[float],
        category: str,
        feat_out: Optional[DenseFeatureOutput] = None,
    ) -> LabeledObject:
        """Segment the single object clicked at pixel `point_xy` into one LabeledObject.

        Reuses dense DINO features: seed cosine similarity -> adaptive threshold ->
        patch-grid connected component containing the click -> ROI-bounded score map ->
        Guided Filter / GrabCut refinement -> single connected component at the click.
        Raises ValueError with a Chinese hint when the target cannot be isolated.
        """
        h, w = image_bgr.shape[:2]
        px_in, py_in = float(point_xy[0]), float(point_xy[1])
        if not (math.isfinite(px_in) and math.isfinite(py_in)) or not (0.0 <= px_in < w and 0.0 <= py_in < h):
            raise ValueError("点选坐标超出图像范围。")
        if not str(category or "").strip():
            raise ValueError("请先选择类别。")

        if feat_out is None:
            feat_out = self.backbone.extract_dense_features(image_bgr, input_size=self.config.input_size)
        feats = feat_out.features
        gh, gw, _ = feats.shape
        if gh <= 0 or gw <= 0:
            raise ValueError("DINO 特征网格为空，请检查输入分辨率设置。")

        gx = min(gw - 1, max(0, int(px_in / max(w, 1) * gw)))
        gy = min(gh - 1, max(0, int(py_in / max(h, 1) * gh)))

        seed_vec = feats[gy, gx]
        seed_vec = seed_vec / seed_vec.norm().clamp_min(1e-6)
        sim = (feats.reshape(-1, feats.shape[-1]) @ seed_vec).reshape(gh, gw).detach().float().cpu().numpy().astype(np.float32)
        s0 = float(sim[gy, gx])

        bg_q25 = float(np.percentile(sim, 25))
        bg_floor = min(float(np.percentile(sim, 10)), bg_q25 - 0.02)
        contrast = s0 - bg_q25
        if contrast < 0.06:
            raise ValueError("点击位置特征对比度过低，难以自动区分目标；建议点在物体内部或改用 W 框选 / S 智能抠图。")

        base_thr = min(bg_q25 + 0.74 * contrast, s0 - 0.04)
        thr = base_thr
        comp_grid = None
        for attempt in range(6):
            binary = (sim >= thr).astype(np.uint8)
            _, labels = cv2.connectedComponents(binary, connectivity=8)
            lbl = int(labels[gy, gx])
            if lbl > 0:
                comp = labels == lbl
                frac = float(comp.sum()) / float(gh * gw)
                comp_grid = comp
                if frac <= 0.55 or attempt == 5:
                    break
            thr = thr + max(0.04, 0.22 * max(1e-3, s0 - thr))
        if comp_grid is None or not np.any(comp_grid):
            raise ValueError("未能确定点击处的前景区域，请换个位置再点。")
        if float(comp_grid.sum()) / float(gh * gw) > 0.85:
            raise ValueError("点击区域几乎覆盖整幅图像，无法确认单个目标；建议用 W 框选具体目标。")

        bg_floor = min(float(np.percentile(sim, 15)), thr - 0.02)
        span_all = max(1e-4, s0 - bg_floor)
        score_grid = np.clip((sim - bg_floor) / span_all, 0.0, 1.0).astype(np.float32)
        mt = float(np.clip((thr - bg_floor) / span_all, 0.2, 0.9))

        comp_up = cv2.resize(comp_grid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        patch_stride_px = max(w / max(gw, 1), h / max(gh, 1))
        dil_r = max(4, int(round(1.1 * patch_stride_px)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
        support = cv2.dilate(comp_up, kernel)

        score_up = cv2.resize(score_grid, (w, h), interpolation=cv2.INTER_CUBIC)
        score_up = (np.clip(score_up, 0.0, 1.0) * support.astype(np.float32)).astype(np.float32)
        seed_disk = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(
            seed_disk,
            (min(w - 1, max(0, int(round(px_in)))), min(h - 1, max(0, int(round(py_in))))),
            max(1, int(round(0.2 * patch_stride_px))),
            1,
            -1,
        )
        core = (seed_disk > 0) & (comp_up > 0)
        score_up = np.where(core, np.maximum(score_up, min(0.98, mt + 0.15)), score_up).astype(np.float32)

        bx, by, bw_px, bh_px = cv2.boundingRect(comp_up)
        guided_rad = min(int(self.config.guided_radius), max(3, min(bw_px, bh_px) // 3))
        mode = self.config.refinement_mode if self.config.refinement_mode in ("grabcut", "guided", "raw") else "grabcut"
        refined_mask, _ = refine_target_mask(
            image_bgr,
            score_up,
            mode=mode,
            mask_threshold=mt,
            guided_radius=guided_rad,
            guided_eps=self.config.guided_eps,
            grabcut_fg_thresh=self.config.grabcut_fg_thresh,
            grabcut_pr_fg_thresh=self.config.grabcut_pr_fg_thresh,
            grabcut_iters=self.config.grabcut_iters,
            morph_close_kernel=self.config.morph_close_kernel,
        )
        refined_mask = (refined_mask.astype(np.uint8) & support).astype(np.uint8)

        ix = min(w - 1, max(0, int(round(px_in))))
        iy = min(h - 1, max(0, int(round(py_in))))

        def _pick_single(binary_mask: np.ndarray) -> Optional[np.ndarray]:
            num, labels, _, _ = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
            if num <= 1:
                return None
            chosen_lbl = int(labels[iy, ix])
            if chosen_lbl == 0:
                overlaps = np.bincount(labels[comp_up > 0].ravel(), minlength=num)
                overlaps[0] = 0
                if overlaps.max() <= 0:
                    return None
                chosen_lbl = int(overlaps.argmax())
            return (labels == chosen_lbl).astype(np.uint8)

        min_px = max(8, min(int(self.config.min_area), 32))
        chosen = _pick_single(refined_mask)
        if chosen is None or int(chosen.sum()) < min_px:
            fallback = _pick_single(((score_up >= mt) & (support > 0)).astype(np.uint8))
            if fallback is not None and int(fallback.sum()) >= min_px:
                chosen = fallback
        if chosen is None or int(chosen.sum()) < min_px:
            raise ValueError("未能在点击处提取出完整目标，可能点在了背景或边缘上；请点在目标内部再试，或用 W 框选。")

        if self.config.task_mode == "detection":
            ys, xs = np.nonzero(chosen)
            tight_box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            return _make_rect_labeled_object(category, tight_box, w, h, confidence=1.0, raw_sim=s0)

        objs = _mask_to_labeled_objects(
            chosen,
            category=category,
            polygon_epsilon=self.config.polygon_epsilon,
            min_area=max(8, min(self.config.min_area, 16)),
            confidence=1.0,
            raw_sim=s0,
            preserve_edges=self.config.preserve_edges,
        )
        if not objs:
            raise ValueError("未能从点选掩码生成有效多边形，请换个位置再点。")
        return objs[0]

    def _purify_single_reference(
        self,
        image_bgr: np.ndarray,
        prompts: Sequence[PromptBox],
        feat_out: Optional[DenseFeatureOutput] = None,
    ) -> Tuple[DenseFeatureOutput, List[Tuple[PromptBox, np.ndarray]]]:
        """Extract dense features on a reference image and purify each user prompt box into a pixel mask."""
        h, w = image_bgr.shape[:2]
        if feat_out is None:
            feat_out = self.backbone.extract_dense_features(image_bgr, input_size=self.config.input_size)

        feats = feat_out.features  # (gh, gw, C)
        gh, gw, dim = feats.shape

        # Compute union of all prompt boxes in patch coordinates to isolate clean outside-box background
        all_box_patch = np.zeros((gh, gw), dtype=bool)
        clamped_prompts: List[Tuple[PromptBox, BBox, Tuple[int, int, int, int]]] = []
        for p in prompts:
            cb = _clamp_bbox(p.bbox, w, h)
            pbox = _bbox_to_patch_box(cb, w, h, gw, gh)
            px1, py1, px2, py2 = pbox
            all_box_patch[py1:py2, px1:px2] = True
            clamped_prompts.append((p, cb, pbox))

        outside_patch = ~all_box_patch
        if not np.any(outside_patch):
            outside_patch = np.ones((gh, gw), dtype=bool)
        outside_tokens = feats[torch.from_numpy(outside_patch).to(feats.device)]
        outside_tokens_sub = _subsample_tokens(outside_tokens, 512)

        purified_pairs: List[Tuple[PromptBox, np.ndarray]] = []
        for p, cb, (px1, py1, px2, py2) in clamped_prompts:
            if p.mask is not None and p.mask.shape[:2] == (h, w) and int(p.mask.sum()) >= 8:
                purified_pairs.append((p, (p.mask > 0).astype(np.uint8)))
                continue

            if not (self.config.purify_reference_boxes and p.refine_box):
                raw_mask = np.zeros((h, w), dtype=np.uint8)
                raw_mask[int(cb[1]) : int(math.ceil(cb[3])), int(cb[0]) : int(math.ceil(cb[2]))] = 1
                purified_pairs.append((p, raw_mask))
                continue

            # Local surrounding ring outside all boxes for strong contrast against nearby road/floor
            pad_x = max(3, int(round((px2 - px1) * 0.9)))
            pad_y = max(3, int(round((py2 - py1) * 0.9)))
            ring = np.zeros((gh, gw), dtype=bool)
            ring[max(0, py1 - pad_y) : min(gh, py2 + pad_y), max(0, px1 - pad_x) : min(gw, px2 + pad_x)] = True
            ring &= outside_patch
            if int(ring.sum()) >= 6:
                bg_ref = _subsample_tokens(feats[torch.from_numpy(ring).to(feats.device)], 256)
            else:
                bg_ref = outside_tokens_sub

            # Calibrate background self-similarity distribution (handles both sunlit & shadowed road!)
            q_flat = feats.reshape(-1, dim)
            k_bg = min(7, bg_ref.shape[0])
            sim_bg = torch.topk(q_flat @ bg_ref.T, k=k_bg, dim=-1).values.mean(dim=-1)

            if bg_ref.shape[0] >= 4:
                bg_self_mat = bg_ref @ bg_ref.T
                bg_self_mat.fill_diagonal_(-1.0)
                k_self = min(k_bg, bg_ref.shape[0] - 1)
                bg_self_sim = torch.topk(bg_self_mat, k=k_self, dim=-1).values.mean(dim=-1)
                bg_ref_low = float(torch.quantile(bg_self_sim, 0.25).item())
                bg_ref_high = float(torch.quantile(bg_self_sim, 0.75).item())
            else:
                bg_ref_low, bg_ref_high = 0.65, 0.85

            # Any patch whose similarity to outside-box background is well below background self-similarity
            # is strong foreground (preserving BOTH sunlit AND shadowed parts of a lane line!)
            sim_bg_grid = sim_bg.reshape(gh, gw).detach().cpu().numpy()
            denom = max(0.18, bg_ref_high - (bg_ref_low - 0.22))
            fg_prob_grid = np.clip((bg_ref_low + 0.04 - sim_bg_grid) / denom, 0.0, 1.0)

            # Enforce zero foreground outside the user's box when computing pixel-level refinement
            fg_prob_up = cv2.resize(fg_prob_grid.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            fg_prob_up = np.clip(fg_prob_up, 0.0, 1.0)

            purified = purify_reference_box_mask(
                image_bgr=image_bgr,
                bbox_xyxy=cb,
                fg_prob_up=fg_prob_up,
                guided_radius=self.config.guided_radius,
                guided_eps=self.config.guided_eps,
                grabcut_iters=self.config.grabcut_iters,
                enable_grabcut=(self.config.refinement_mode != "raw"),
            )
            purified_pairs.append((p, purified))

        return feat_out, purified_pairs

    def preview_reference_purification(
        self,
        image_bgr: np.ndarray,
        prompts: Sequence[PromptBox],
    ) -> List[LabeledObject]:
        """Run box-to-mask purification on a single reference image for live UI preview."""
        if not prompts:
            return []
        _, purified_pairs = self._purify_single_reference(image_bgr, prompts)
        objects: List[LabeledObject] = []
        gid = 1
        for p, mask in purified_pairs:
            objs = _mask_to_labeled_objects(
                mask,
                category=p.category,
                polygon_epsilon=self.config.polygon_epsilon,
                preserve_edges=self.config.preserve_edges,
                min_area=max(8, min(self.config.min_area, 16)),
                confidence=1.0,
                raw_sim=1.0,
            )
            for o in objs:
                o.group = gid
                o.layer = float(gid)
                objects.append(o)
                gid += 1
        return objects

    def extract_box_objects(
        self,
        image_bgr: np.ndarray,
        prompt: PromptBox,
        existing_prompts: Optional[Sequence[PromptBox]] = None,
    ) -> List[LabeledObject]:
        """Extract refined polygon object(s) from a single user-drawn box during interactive supplement."""
        all_prompts = list(existing_prompts or []) + [prompt]
        _, purified_pairs = self._purify_single_reference(image_bgr, all_prompts)
        _, mask = purified_pairs[-1]
        return _mask_to_labeled_objects(
            mask,
            category=prompt.category,
            polygon_epsilon=self.config.polygon_epsilon,
            preserve_edges=self.config.preserve_edges,
            min_area=max(8, min(self.config.min_area, 16)),
            confidence=1.0,
            raw_sim=1.0,
        )

    def fit_references(
        self,
        references: Sequence[Tuple[np.ndarray, Sequence[PromptBox]]],
    ) -> List[List[LabeledObject]]:
        """Build the multi-class DINO prototype bank from one or more reference images.

        Returns the purified reference `LabeledObject` list for each reference image.
        """
        if not references:
            raise ValueError("至少需要 1 张带标注框的参考图像。")

        fg_buckets: Dict[str, List[torch.Tensor]] = {}
        bg_bucket: List[torch.Tensor] = []
        spatial_accum: Dict[str, List[np.ndarray]] = {}
        cat_order: List[str] = []
        ref_objects_all: List[List[LabeledObject]] = []

        for image_bgr, prompts in references:
            if not prompts:
                ref_objects_all.append([])
                continue

            h, w = image_bgr.shape[:2]
            feat_out, purified_pairs = self._purify_single_reference(image_bgr, prompts)
            feats = feat_out.features
            gh, gw, _ = feats.shape

            # Group purified masks by category on this reference image
            cat_pixel_masks: Dict[str, np.ndarray] = {}
            all_fg_pixel = np.zeros((h, w), dtype=np.uint8)
            all_box_pixel = np.zeros((h, w), dtype=np.uint8)

            ref_objs: List[LabeledObject] = []
            gid = 1
            for p, pmask in purified_pairs:
                cat = p.category.strip()
                if not cat:
                    continue
                if cat not in cat_order:
                    cat_order.append(cat)
                if cat not in cat_pixel_masks:
                    cat_pixel_masks[cat] = np.zeros((h, w), dtype=np.uint8)
                cat_pixel_masks[cat] |= pmask
                all_fg_pixel |= pmask

                cb = _clamp_bbox(p.bbox, w, h)
                all_box_pixel[int(cb[1]) : int(math.ceil(cb[3])), int(cb[0]) : int(math.ceil(cb[2]))] = 1

                if self.config.task_mode == "detection":
                    # In bounding-box detection mode, preserve user's exact drawn box on the reference image
                    ref_objs.append(_make_rect_labeled_object(cat, cb, w, h, confidence=1.0, raw_sim=1.0, group=gid))
                    gid += 1
                else:
                    objs = _mask_to_labeled_objects(
                        pmask,
                        category=cat,
                        polygon_epsilon=self.config.polygon_epsilon,
                        preserve_edges=self.config.preserve_edges,
                        min_area=max(8, min(self.config.min_area, 16)),
                        confidence=1.0,
                        raw_sim=1.0,
                    )
                    for o in objs:
                        o.group = gid
                        o.layer = float(gid)
                        ref_objs.append(o)
                        gid += 1
            ref_objects_all.append(ref_objs)

            # Project purified pixel masks onto DINO patch grid
            all_fg_patch = np.zeros((gh, gw), dtype=bool)
            for cat, pm in cat_pixel_masks.items():
                cov = cv2.resize(pm.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
                patch_mask = cov >= 0.30
                if not np.any(patch_mask):
                    # Fallback for tiny objects smaller than 1 patch
                    max_idx = int(np.argmax(cov))
                    py, px = divmod(max_idx, gw)
                    patch_mask[py, px] = True
                all_fg_patch |= patch_mask
                toks = feats[torch.from_numpy(patch_mask).to(feats.device)]
                fg_buckets.setdefault(cat, []).append(
                    _subsample_tokens(toks, self.config.max_fg_tokens_per_ref)
                )

                # Record blurred normalized spatial footprint (used only when spatial_prior_weight > 0)
                sp = cv2.resize(pm.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
                sp = cv2.GaussianBlur(sp, (15, 15), 5.0)
                if sp.max() > 0:
                    sp = sp / sp.max()
                spatial_accum.setdefault(cat, []).append(sp)

            # Background tokens: strictly OUTSIDE all user prompt boxes (never put inside-box pixels
            # into the negative bank, preventing accidental suppression of shadowed/multi-part targets!).
            box_patch = cv2.resize(all_box_pixel.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.05
            pure_bg_patch = (~box_patch) & (~all_fg_patch)
            if int(pure_bg_patch.sum()) < 8:
                pure_bg_patch = ~all_fg_patch

            # Hard negatives: surrounding ring immediately outside prompt boxes + global background
            dil_box = cv2.dilate(box_patch.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            hard_bg_patch = pure_bg_patch & dil_box
            global_bg_patch = pure_bg_patch & (~hard_bg_patch)

            bg_parts: List[torch.Tensor] = []
            if np.any(hard_bg_patch):
                bg_parts.append(
                    _subsample_tokens(
                        feats[torch.from_numpy(hard_bg_patch).to(feats.device)],
                        int(self.config.max_bg_tokens_per_ref * 0.55),
                    )
                )
            if np.any(global_bg_patch):
                bg_parts.append(
                    _subsample_tokens(
                        feats[torch.from_numpy(global_bg_patch).to(feats.device)],
                        int(self.config.max_bg_tokens_per_ref * 0.45),
                    )
                )
            if not bg_parts and np.any(pure_bg_patch):
                bg_parts.append(
                    _subsample_tokens(
                        feats[torch.from_numpy(pure_bg_patch).to(feats.device)],
                        self.config.max_bg_tokens_per_ref,
                    )
                )
            if bg_parts:
                bg_bucket.append(torch.cat(bg_parts, dim=0))

        if not cat_order:
            raise ValueError("参考图中没有有效的标注框。")

        self.categories = cat_order
        self.anchor_fg = {c: torch.cat(fg_buckets[c], dim=0) for c in self.categories}
        self.anchor_bg = torch.cat(bg_bucket, dim=0) if bg_bucket else torch.empty((0, 1), device=self.backbone.device)

        bank_list = [self.anchor_bg]
        label_list = [torch.zeros(self.anchor_bg.shape[0], dtype=torch.long, device=self.backbone.device)]
        for ci, c in enumerate(self.categories, start=1):
            tok = self.anchor_fg[c]
            bank_list.append(tok)
            label_list.append(torch.full((tok.shape[0],), ci, dtype=torch.long, device=self.backbone.device))

        self.anchor_bank = torch.cat(bank_list, dim=0)
        self.anchor_bank_labels = torch.cat(label_list, dim=0)

        self.spatial_priors = {}
        for c in self.categories:
            maps = spatial_accum.get(c, [])
            if maps:
                merged = np.max(np.stack(maps, axis=0), axis=0)
                self.spatial_priors[c] = merged.astype(np.float32)

        # Reset sequential memory
        self.mem_bg = deque(maxlen=max(1, self.config.memory_size))
        self.mem_fg = {c: deque(maxlen=max(1, self.config.memory_size)) for c in self.categories}
        self.fitted = True
        return ref_objects_all

    def _compute_multiclass_bank_scores(
        self,
        q_flat: torch.Tensor,
        bank: torch.Tensor,
        bank_labels: torch.Tensor,
        fg_dict: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Return (knn_probs [N, 1+K], raw_fg_sim_per_class)."""
        num_classes = len(self.categories) + 1
        sim = q_flat @ bank.T
        k_eff = min(self.config.topk, bank.shape[0])
        top_vals, top_idx = torch.topk(sim, k=k_eff, dim=-1)
        weights = torch.softmax(top_vals / max(self.config.temperature, 1e-3), dim=-1)
        top_lbls = bank_labels[top_idx]

        probs = torch.zeros((q_flat.shape[0], num_classes), device=q_flat.device, dtype=torch.float32)
        probs.scatter_add_(1, top_lbls, weights)

        raw_sims: Dict[str, torch.Tensor] = {}
        for c in self.categories:
            fg_tok = fg_dict.get(c)
            if fg_tok is None or fg_tok.shape[0] == 0:
                raw_sims[c] = torch.zeros(q_flat.shape[0], device=q_flat.device, dtype=torch.float32)
            else:
                k_fg = min(5, fg_tok.shape[0])
                raw_sims[c] = torch.topk(q_flat @ fg_tok.T, k=k_fg, dim=-1).values.mean(dim=-1)
        return probs, raw_sims

    def _update_sequential_memory(
        self,
        feats: torch.Tensor,
        gh: int,
        gw: int,
        cat_masks: Dict[str, np.ndarray],
        cat_best_conf: Dict[str, float],
    ) -> None:
        """Gently append high-confidence tokens into the sliding sequential memory bank."""
        if not self.config.sequential_memory or self.config.memory_size <= 0:
            return

        any_updated = False
        all_fg_patch = np.zeros((gh, gw), dtype=bool)

        for c in self.categories:
            m = cat_masks.get(c)
            conf = cat_best_conf.get(c, 0.0)
            if m is None or int(m.sum()) < self.config.min_area:
                continue
            cov = cv2.resize(m.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
            pm = cov >= 0.40
            all_fg_patch |= pm
            if conf >= self.config.memory_update_threshold and np.any(pm):
                tok = _subsample_tokens(
                    feats[torch.from_numpy(pm).to(feats.device)],
                    max(48, self.config.max_fg_tokens_per_ref // 2),
                )
                self.mem_fg[c].append(tok)
                any_updated = True

        if any_updated:
            bg_pm = ~all_fg_patch
            if np.any(bg_pm):
                bg_tok = _subsample_tokens(
                    feats[torch.from_numpy(bg_pm).to(feats.device)],
                    max(96, self.config.max_bg_tokens_per_ref // 2),
                )
                self.mem_bg.append(bg_tok)

    def predict_image(
        self,
        image_bgr: np.ndarray,
        image_path: str = "",
        return_heatmaps: bool = False,
    ) -> ImageAnnotation:
        """Auto-label a single target image against the fitted multi-class prototype bank."""
        if not self.fitted or self.anchor_bank is None or self.anchor_bank_labels is None:
            raise RuntimeError("请先调用 fit_references() 建立参考原型库。")

        t0 = time.perf_counter()
        h, w = image_bgr.shape[:2]
        feat_out = self.backbone.extract_dense_features(image_bgr, input_size=self.config.input_size)
        feats = feat_out.features
        gh, gw, dim = feats.shape
        q_flat = feats.reshape(gh * gw, dim)

        # 1) Long-term reference anchor matching
        anc_probs, anc_raw = self._compute_multiclass_bank_scores(
            q_flat, self.anchor_bank, self.anchor_bank_labels, self.anchor_fg
        )

        # 2) Optional short-term sequential memory blending
        has_mem = self.config.sequential_memory and len(self.mem_bg) > 0 and any(len(v) > 0 for v in self.mem_fg.values())
        if has_mem:
            mem_bg_cat = torch.cat(list(self.mem_bg), dim=0)
            mem_fg_dict: Dict[str, torch.Tensor] = {}
            mem_bank_list = [mem_bg_cat]
            mem_lbl_list = [torch.zeros(mem_bg_cat.shape[0], dtype=torch.long, device=q_flat.device)]
            for ci, c in enumerate(self.categories, start=1):
                if len(self.mem_fg[c]) > 0:
                    tf = torch.cat(list(self.mem_fg[c]), dim=0)
                else:
                    tf = self.anchor_fg[c]
                mem_fg_dict[c] = tf
                mem_bank_list.append(tf)
                mem_lbl_list.append(torch.full((tf.shape[0],), ci, dtype=torch.long, device=q_flat.device))
            mem_bank = torch.cat(mem_bank_list, dim=0)
            mem_labels = torch.cat(mem_lbl_list, dim=0)
            mem_probs, mem_raw = self._compute_multiclass_bank_scores(q_flat, mem_bank, mem_labels, mem_fg_dict)

            aw = float(np.clip(self.config.anchor_weight, 0.2, 1.0))
            probs = aw * anc_probs + (1.0 - aw) * mem_probs
            raw_sims = {c: aw * anc_raw[c] + (1.0 - aw) * mem_raw[c] for c in self.categories}
        else:
            probs = anc_probs
            raw_sims = anc_raw

        probs_grid = probs.reshape(gh, gw, len(self.categories) + 1).detach().cpu().numpy()

        # 3) Per-class upsampling, gating, and edge-aware refinement
        class_score_up: Dict[str, np.ndarray] = {}
        class_raw_up: Dict[str, np.ndarray] = {}
        class_refined_prob: Dict[str, np.ndarray] = {}
        class_binary_masks: Dict[str, np.ndarray] = {}
        refine_ious: List[float] = []

        sp_w = float(np.clip(self.config.spatial_prior_weight, 0.0, 0.85))

        for ci, c in enumerate(self.categories, start=1):
            p_grid = probs_grid[:, :, ci]
            r_grid = raw_sims[c].reshape(gh, gw).detach().cpu().numpy()

            # Smooth raw-similarity gate suppresses unseen distractors cleanly
            sim_gate = np.clip((r_grid - 0.25) / 0.45, 0.0, 1.0)
            score_grid = np.clip(p_grid * sim_gate, 0.0, 1.0).astype(np.float32)

            if sp_w > 0.0 and c in self.spatial_priors:
                sp = cv2.resize(self.spatial_priors[c], (gw, gh), interpolation=cv2.INTER_LINEAR)
                score_grid = score_grid * ((1.0 - sp_w) + sp_w * sp)

            score_up = cv2.resize(score_grid, (w, h), interpolation=cv2.INTER_CUBIC)
            score_up = np.clip(score_up, 0.0, 1.0).astype(np.float32)
            raw_up = cv2.resize(r_grid.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

            class_score_up[c] = score_up
            class_raw_up[c] = raw_up

            # Fast reject if class is clearly absent from this image
            peak_score = float(score_up.max())
            peak_raw = float(raw_up.max())
            if peak_score < self.config.score_threshold or peak_raw < self.config.min_fg_sim:
                class_binary_masks[c] = np.zeros((h, w), dtype=np.uint8)
                class_refined_prob[c] = score_up
                continue

            is_det = (self.config.task_mode == "detection")
            close_k = max(self.config.morph_close_kernel, 5) if is_det else self.config.morph_close_kernel

            mask_c, prob_c = refine_target_mask(
                image_bgr=image_bgr,
                score_up=score_up,
                mode=self.config.refinement_mode,
                mask_threshold=self.config.mask_threshold,
                guided_radius=self.config.guided_radius,
                guided_eps=self.config.guided_eps,
                grabcut_fg_thresh=self.config.grabcut_fg_thresh,
                grabcut_pr_fg_thresh=self.config.grabcut_pr_fg_thresh,
                grabcut_iters=self.config.grabcut_iters,
                morph_close_kernel=close_k,
            )
            class_binary_masks[c] = mask_c
            class_refined_prob[c] = prob_c
            refined_bool = mask_c > 0
            if refined_bool.any():
                raw_bool = score_up >= self.config.mask_threshold
                union = int(np.logical_or(refined_bool, raw_bool).sum())
                if union > 0:
                    refine_ious.append(float(np.logical_and(refined_bool, raw_bool).sum()) / union)

        # 4) Pixel-level multi-class overlap conflict resolution
        if len(self.categories) > 1:
            prob_stack = np.stack(
                [class_refined_prob[c] * class_binary_masks[c].astype(np.float32) for c in self.categories],
                axis=0,
            )
            winner_idx = np.argmax(prob_stack, axis=0)
            any_claimed = prob_stack.max(axis=0) > 0.0
            for ci_zero, c in enumerate(self.categories):
                class_binary_masks[c] = ((winner_idx == ci_zero) & any_claimed).astype(np.uint8)

        # 5) Connected-instance polygon or bounding-box extraction
        is_det = (self.config.task_mode == "detection")
        labeled_objects: List[LabeledObject] = []
        cat_best_conf: Dict[str, float] = {}
        gid = 1

        for c in self.categories:
            instances: List[ExtractedInstance] = extract_instances_from_mask(
                binary_mask=class_binary_masks[c],
                score_map=class_score_up[c],
                raw_sim_map=class_raw_up[c],
                score_threshold=self.config.score_threshold,
                min_fg_sim=self.config.min_fg_sim,
                min_area=self.config.min_area,
                max_instances=0 if (is_det and self.config.box_merge_gap > 0) else self.config.max_instances_per_class,
                polygon_epsilon=self.config.polygon_epsilon,
                preserve_edges=self.config.preserve_edges,
            )
            if instances:
                cat_best_conf[c] = max(inst.confidence for inst in instances)

            cat_objs: List[LabeledObject] = []
            for inst in instances:
                if is_det:
                    cat_objs.append(
                        _make_rect_labeled_object(
                            category=c,
                            bbox_xyxy=inst.bbox,
                            width=w,
                            height=h,
                            confidence=inst.confidence,
                            raw_sim=inst.raw_sim,
                        )
                    )
                else:
                    cat_objs.append(
                        LabeledObject(
                            category=c,
                            segmentation=inst.segmentation,
                            bbox=inst.bbox,
                            area=inst.area,
                            confidence=inst.confidence,
                            raw_sim=inst.raw_sim,
                            mask=inst.mask,
                            shape_type="polygon",
                        )
                    )

            if is_det and self.config.box_merge_gap > 0 and len(cat_objs) > 1:
                cat_objs = _merge_nearby_rect_objects(cat_objs, self.config.box_merge_gap, w, h)
                cat_objs.sort(key=lambda o: o.confidence * (max(o.area, 1.0) ** 0.25), reverse=True)
                if self.config.max_instances_per_class > 0:
                    cat_objs = cat_objs[: self.config.max_instances_per_class]

            for o in cat_objs:
                o.group = gid
                o.layer = float(gid)
                labeled_objects.append(o)
                gid += 1

        # 6) Optional sequential memory update
        self._update_sequential_memory(feats, gh, gw, class_binary_masks, cat_best_conf)

        if labeled_objects:
            confs = [o.confidence for o in labeled_objects]
            min_conf = float(min(confs))
            mean_conf = float(sum(confs) / len(confs))
        else:
            min_conf = 0.0
            mean_conf = 0.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        img_name = Path(image_path).name if image_path else "image.jpg"

        return ImageAnnotation(
            image_path=str(image_path),
            image_name=img_name,
            width=w,
            height=h,
            objects=labeled_objects,
            min_confidence=min_conf,
            mean_confidence=mean_conf,
            refine_iou=min(refine_ious) if refine_ious else 1.0,
            infer_ms=feat_out.infer_ms,
            total_ms=total_ms,
            is_reference=False,
            heatmaps=class_score_up if return_heatmaps else None,
        )

    def label_directory(
        self,
        image_dir: str | Path,
        reference_prompts_by_name: Dict[str, List[PromptBox]],
        max_images: int = 0,
        progress_cb: Optional[Callable[[int, int, ImageAnnotation], None]] = None,
        locked_annotations_by_name: Optional[Dict[str, ImageAnnotation]] = None,
    ) -> List[ImageAnnotation]:
        """Auto-label all images in `image_dir` given prompts on 1 (or more) reference images.

        Any image present in `locked_annotations_by_name` (e.g., manually re-labeled or verified
        images during QA review) is preserved intact instead of being overwritten.
        """
        img_paths = list_images_in_dir(image_dir)
        if not img_paths:
            raise FileNotFoundError(f"目录中没有找到支持的图片文件: {image_dir}")
        if max_images > 0:
            img_paths = img_paths[:max_images]

        path_by_name = {p.name: p for p in img_paths}
        ref_names = [name for name, plist in reference_prompts_by_name.items() if plist and name in path_by_name]
        if not ref_names:
            raise ValueError("参考帧列表为空，或参考图不在目标图片目录中。")

        # 1) Load reference images and fit prototype bank
        ref_inputs: List[Tuple[np.ndarray, List[PromptBox]]] = []
        ref_shapes: Dict[str, Tuple[int, int]] = {}
        for name in ref_names:
            img = imread_unicode(path_by_name[name])
            if img is None:
                raise RuntimeError(f"无法读取参考图像: {path_by_name[name]}")
            ref_shapes[name] = (img.shape[0], img.shape[1])
            ref_inputs.append((img, reference_prompts_by_name[name]))

        ref_objs_list = self.fit_references(ref_inputs)
        ref_objs_map: Dict[str, List[LabeledObject]] = dict(zip(ref_names, ref_objs_list))
        locked_map = locked_annotations_by_name or {}

        # 2) Iterate through all images in natural order
        annotations: List[ImageAnnotation] = []
        total = len(img_paths)
        for idx, img_path in enumerate(img_paths):
            name = img_path.name
            if name in locked_map:
                ann = locked_map[name]
                if name in ref_objs_map:
                    ann.is_reference = True
            elif name in ref_objs_map:
                rh, rw = ref_shapes[name]
                ann = ImageAnnotation(
                    image_path=str(img_path),
                    image_name=name,
                    width=rw,
                    height=rh,
                    objects=ref_objs_map[name],
                    min_confidence=1.0,
                    mean_confidence=1.0,
                    infer_ms=0.0,
                    total_ms=0.0,
                    is_reference=True,
                )
            else:
                img_bgr = imread_unicode(img_path)
                if img_bgr is None:
                    continue
                ann = self.predict_image(img_bgr, image_path=str(img_path), return_heatmaps=False)

            annotations.append(ann)
            if progress_cb is not None:
                progress_cb(idx + 1, total, ann)

        return annotations
