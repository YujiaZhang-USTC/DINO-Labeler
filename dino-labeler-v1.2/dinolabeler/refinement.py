"""Edge-aware pixel-level mask refinement and polygon extraction for DINO-Labeler.

Bridges coarse ViT/ConvNeXt patch grids (stride 14/16) to crisp, ISAT-grade
pixel boundaries — critical for thin lane lines, shadowed edges, and small markers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ExtractedInstance:
    """Single connected instance extracted from a class binary mask."""

    segmentation: List[List[float]]
    bbox: List[float]  # [x1, y1, x2, y2]
    area: float
    confidence: float
    raw_sim: float
    mask: np.ndarray  # Binary uint8 mask (H, W) in {0, 1}


def guided_filter_color(
    image_bgr: np.ndarray,
    prob_map: np.ndarray,
    radius: int = 10,
    eps: float = 2e-3,
) -> np.ndarray:
    """Fast O(N) closed-form color Guided Filter (He et al., TPAMI 2013).

    Snaps coarse upsampled DINO probability maps cleanly onto RGB image edges
    without requiring `opencv-contrib-python`.
    """
    radius = max(2, int(radius))
    eps = max(1e-6, float(eps))
    I = image_bgr.astype(np.float32) / 255.0
    p = prob_map.astype(np.float32)
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_I = [cv2.boxFilter(I[:, :, c], -1, ksize) for c in range(3)]
    mean_p = cv2.boxFilter(p, -1, ksize)
    mean_Ip = [cv2.boxFilter(I[:, :, c] * p, -1, ksize) for c in range(3)]
    cov_Ip = [mean_Ip[c] - mean_I[c] * mean_p for c in range(3)]

    var_rr = cv2.boxFilter(I[:, :, 0] * I[:, :, 0], -1, ksize) - mean_I[0] * mean_I[0] + eps
    var_rg = cv2.boxFilter(I[:, :, 0] * I[:, :, 1], -1, ksize) - mean_I[0] * mean_I[1]
    var_rb = cv2.boxFilter(I[:, :, 0] * I[:, :, 2], -1, ksize) - mean_I[0] * mean_I[2]
    var_gg = cv2.boxFilter(I[:, :, 1] * I[:, :, 1], -1, ksize) - mean_I[1] * mean_I[1] + eps
    var_gb = cv2.boxFilter(I[:, :, 1] * I[:, :, 2], -1, ksize) - mean_I[1] * mean_I[2]
    var_bb = cv2.boxFilter(I[:, :, 2] * I[:, :, 2], -1, ksize) - mean_I[2] * mean_I[2] + eps

    # Adjugate / inverse of 3x3 symmetric covariance matrix per pixel
    c00 = var_gg * var_bb - var_gb * var_gb
    c01 = var_rb * var_gb - var_rg * var_bb
    c02 = var_rg * var_gb - var_rb * var_gg
    c11 = var_rr * var_bb - var_rb * var_rb
    c12 = var_rg * var_rb - var_rr * var_gb
    c22 = var_rr * var_gg - var_rg * var_rg

    det = var_rr * c00 + var_rg * c01 + var_rb * c02 + 1e-12
    b0, b1, b2 = cov_Ip[0], cov_Ip[1], cov_Ip[2]

    a0 = (c00 * b0 + c01 * b1 + c02 * b2) / det
    a1 = (c01 * b0 + c11 * b1 + c12 * b2) / det
    a2 = (c02 * b0 + c12 * b1 + c22 * b2) / det

    b = mean_p - a0 * mean_I[0] - a1 * mean_I[1] - a2 * mean_I[2]

    mean_a0 = cv2.boxFilter(a0, -1, ksize)
    mean_a1 = cv2.boxFilter(a1, -1, ksize)
    mean_a2 = cv2.boxFilter(a2, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)

    q = mean_a0 * I[:, :, 0] + mean_a1 * I[:, :, 1] + mean_a2 * I[:, :, 2] + mean_b
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def _run_roi_grabcut(
    image_bgr: np.ndarray,
    init_mask: np.ndarray,
    roi_xyxy: Tuple[int, int, int, int],
    iters: int = 3,
    max_roi_side: int = 640,
) -> Optional[np.ndarray]:
    """Run GrabCut strictly inside `roi_xyxy` with optional downscaling for high-res images."""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = roi_xyxy
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    rw, rh = x2 - x1, y2 - y1
    if rw < 6 or rh < 6:
        return None

    crop_img = image_bgr[y1:y2, x1:x2]
    crop_mask = init_mask[y1:y2, x1:x2].copy()

    fg_cnt = int(((crop_mask == cv2.GC_FGD) | (crop_mask == cv2.GC_PR_FGD)).sum())
    bg_cnt = int(((crop_mask == cv2.GC_BGD) | (crop_mask == cv2.GC_PR_BGD)).sum())
    if fg_cnt < 8 or bg_cnt < 8:
        return None

    scale = 1.0
    if max(rw, rh) > max_roi_side:
        scale = max_roi_side / float(max(rw, rh))
        sw = max(8, int(round(rw * scale)))
        sh = max(8, int(round(rh * scale)))
        work_img = cv2.resize(crop_img, (sw, sh), interpolation=cv2.INTER_AREA)
        work_mask = cv2.resize(crop_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        work_img = np.ascontiguousarray(crop_img)
        work_mask = np.ascontiguousarray(crop_mask)

    # Re-check fg/bg counts after optional resize
    if int(((work_mask == cv2.GC_FGD) | (work_mask == cv2.GC_PR_FGD)).sum()) < 4:
        return None
    if int(((work_mask == cv2.GC_BGD) | (work_mask == cv2.GC_PR_BGD)).sum()) < 4:
        return None

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(work_img, work_mask, None, bgd_model, fgd_model, max(1, int(iters)), cv2.GC_INIT_WITH_MASK)
    except Exception:
        return None

    bin_work = np.where((work_mask == cv2.GC_FGD) | (work_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    if scale < 1.0:
        bin_crop = cv2.resize(bin_work, (rw, rh), interpolation=cv2.INTER_LINEAR)
        bin_crop = (bin_crop >= 0.5).astype(np.uint8)
    else:
        bin_crop = bin_work

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = bin_crop
    return full_mask


def purify_reference_box_mask(
    image_bgr: np.ndarray,
    bbox_xyxy: Tuple[float, float, float, float],
    fg_prob_up: np.ndarray,
    guided_radius: int = 10,
    guided_eps: float = 2e-3,
    grabcut_iters: int = 3,
    enable_grabcut: bool = True,
) -> np.ndarray:
    """Convert a user-drawn bounding box + calibrated DINO foreground probability map into a pixel mask.

    `fg_prob_up` is calibrated against outside-box background self-similarity (in [0, 1]),
    so tight boxes (e.g., vertical lane lines crossing shadows) preserve both sunlit and
    shadowed foreground segments, while loose boxes around diagonal/curved lane lines
    cleanly reject road corners.
    """
    h, w = image_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(np.floor(bbox_xyxy[0]))))
    y1 = max(0, min(h - 1, int(np.floor(bbox_xyxy[1]))))
    x2 = max(x1 + 1, min(w, int(np.ceil(bbox_xyxy[2]))))
    y2 = max(y1 + 1, min(h, int(np.ceil(bbox_xyxy[3]))))

    box_binary = np.zeros((h, w), dtype=np.uint8)
    box_binary[y1:y2, x1:x2] = 1
    box_area = int(box_binary.sum())
    if box_area < 25:
        return box_binary

    # Edge-snap the calibrated DINO foreground probability inside an expanded ROI
    pad = max(14, int(round(0.28 * max(x2 - x1, y2 - y1))))
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)

    roi_img = image_bgr[ry1:ry2, rx1:rx2]
    roi_prob = fg_prob_up[ry1:ry2, rx1:rx2]
    rad = min(guided_radius, max(3, min(x2 - x1, y2 - y1) // 2))
    roi_gf = guided_filter_color(roi_img, roi_prob, radius=rad, eps=guided_eps)

    full_gf = np.zeros((h, w), dtype=np.float32)
    full_gf[ry1:ry2, rx1:rx2] = roi_gf

    in_vals = full_gf[y1:y2, x1:x2]
    vmax = float(in_vals.max())
    if vmax < 0.08:
        return box_binary

    # Absolute calibrated thresholds (never force-discard 45% of a tight box!)
    pr_fg_thr = min(0.38, vmax * 0.48)
    sure_fg_thr = min(0.75, max(0.55, vmax * 0.80))

    box_pr_fg = in_vals >= pr_fg_thr
    box_fg = in_vals >= sure_fg_thr

    if not enable_grabcut:
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y1:y2, x1:x2] = box_pr_fg.astype(np.uint8)
        return mask if int(mask.sum()) >= max(8, int(box_area * 0.08)) else box_binary

    gc_init = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)
    gc_init[y1:y2, x1:x2] = cv2.GC_PR_BGD
    gc_init[y1:y2, x1:x2][box_pr_fg] = cv2.GC_PR_FGD
    gc_init[y1:y2, x1:x2][box_fg] = cv2.GC_FGD

    # Guarantee at least a few definite foreground pixels for GMM stability
    if int((gc_init == cv2.GC_FGD).sum()) < 6:
        top_thr = float(np.percentile(in_vals, 85))
        gc_init[y1:y2, x1:x2][in_vals >= top_thr] = cv2.GC_FGD

    gc_roi = (rx1, ry1, rx2, ry2)
    refined = _run_roi_grabcut(image_bgr, gc_init, gc_roi, iters=grabcut_iters)
    if refined is None:
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y1:y2, x1:x2] = box_pr_fg.astype(np.uint8)
        return mask if int(mask.sum()) >= max(8, int(box_area * 0.08)) else box_binary

    # Enforce strict containment inside user's drawn box
    refined = (refined & box_binary).astype(np.uint8)
    if int(refined.sum()) < max(8, int(box_area * 0.06)):
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y1:y2, x1:x2] = box_pr_fg.astype(np.uint8)
        return mask if int(mask.sum()) >= max(8, int(box_area * 0.08)) else box_binary
    return refined


def refine_target_mask(
    image_bgr: np.ndarray,
    score_up: np.ndarray,
    mode: str = "grabcut",
    mask_threshold: float = 0.40,
    guided_radius: int = 10,
    guided_eps: float = 2e-3,
    grabcut_fg_thresh: float = 0.72,
    grabcut_pr_fg_thresh: float = 0.35,
    grabcut_iters: int = 3,
    morph_close_kernel: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Refine an upsampled DINO score map into a clean binary mask + edge-aligned probability map.

    Returns:
        (binary_mask_uint8, refined_prob_float32)
    """
    h, w = image_bgr.shape[:2]
    mode_norm = (mode or "grabcut").strip().lower()

    if mode_norm == "raw":
        mask = (score_up >= mask_threshold).astype(np.uint8)
        prob_out = score_up.astype(np.float32)
    else:
        prob_gf = guided_filter_color(image_bgr, score_up, radius=guided_radius, eps=guided_eps)
        prob_out = prob_gf
        if mode_norm == "guided":
            mask = (prob_gf >= mask_threshold).astype(np.uint8)
        else:
            # DINO + Guided Filter + ROI-cropped GrabCut
            seed_region = (score_up >= max(0.14, mask_threshold * 0.38)).astype(np.uint8)
            if int(seed_region.sum()) < 6:
                return np.zeros((h, w), dtype=np.uint8), prob_gf

            dil_k = max(13, int(round(min(h, w) * 0.06)) | 1)
            dil_region = cv2.dilate(seed_region, np.ones((dil_k, dil_k), dtype=np.uint8))

            # Run per-coarse-region ROI GrabCut so disconnected instances (e.g., left/right lanes)
            # each get sharp local background GMMs without wasting time on empty image area.
            num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(dil_region, connectivity=8)
            mask = np.zeros((h, w), dtype=np.uint8)
            pad = max(10, int(round(min(h, w) * 0.04)))

            for lbl in range(1, num_cc):
                cx = int(stats[lbl, cv2.CC_STAT_LEFT])
                cy = int(stats[lbl, cv2.CC_STAT_TOP])
                cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                rx1 = max(0, cx - pad)
                ry1 = max(0, cy - pad)
                rx2 = min(w, cx + cw + pad)
                ry2 = min(h, cy + ch + pad)

                comp_dil = (cc_labels == lbl)
                gc_init = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)
                gc_init[comp_dil] = cv2.GC_PR_BGD
                gc_init[comp_dil & (prob_gf >= grabcut_pr_fg_thresh)] = cv2.GC_PR_FGD
                gc_init[comp_dil & (prob_gf >= grabcut_fg_thresh)] = cv2.GC_FGD

                # Ensure at least a few definite foreground pixels if peak is moderate
                if int((gc_init == cv2.GC_FGD).sum()) < 4:
                    comp_probs = prob_gf[comp_dil]
                    if comp_probs.size > 0 and float(comp_probs.max()) >= mask_threshold:
                        dyn_thr = max(mask_threshold, float(comp_probs.max()) * 0.85)
                        gc_init[comp_dil & (prob_gf >= dyn_thr)] = cv2.GC_FGD

                gc_res = _run_roi_grabcut(
                    image_bgr,
                    gc_init,
                    (rx1, ry1, rx2, ry2),
                    iters=grabcut_iters,
                )
                if gc_res is not None:
                    mask |= (gc_res & comp_dil.astype(np.uint8))
                else:
                    mask |= ((prob_gf >= mask_threshold) & comp_dil).astype(np.uint8)

    if morph_close_kernel >= 3 and int(mask.sum()) > 0:
        k = int(morph_close_kernel) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask.astype(np.uint8), prob_out


def simplify_contour(contour: np.ndarray, epsilon: float, preserve_edges: bool) -> np.ndarray:
    """Choose the simplest candidate within the pixel-difference budget of the original outline."""
    if epsilon <= 0 or len(contour) <= 3:
        return contour
    if not preserve_edges:
        candidate = cv2.approxPolyDP(contour, epsilon, True)
        return candidate if len(candidate) >= 3 else contour

    x, y, w, h = cv2.boundingRect(contour)
    original = np.zeros((h, w), np.uint8)
    cv2.fillPoly(original, [contour], 1, offset=(-x, -y))
    # On a thin stripe a one-pixel shift may affect many pixels even with a low epsilon.
    budget = int(0.002 * cv2.countNonZero(original))
    trial = np.empty_like(original)
    for _ in range(6):
        candidate = cv2.approxPolyDP(contour, epsilon, True)
        if len(candidate) >= 3:
            trial.fill(0)
            cv2.fillPoly(trial, [candidate], 1, offset=(-x, -y))
            if cv2.countNonZero(cv2.bitwise_xor(trial, original)) <= budget:
                return candidate
        epsilon *= 0.5
    return contour


def extract_instances_from_mask(
    binary_mask: np.ndarray,
    score_map: np.ndarray,
    raw_sim_map: np.ndarray,
    score_threshold: float = 0.40,
    min_fg_sim: float = 0.42,
    min_area: int = 36,
    max_instances: int = 0,
    polygon_epsilon: float = 1.2,
    preserve_edges: bool = False,
) -> List[ExtractedInstance]:
    """Extract filtered connected instances with clean ISAT polygons and tight bounding boxes."""
    if binary_mask is None or int(binary_mask.sum()) < max(4, min_area):
        return []

    h, w = binary_mask.shape[:2]
    num_labels, labels_map, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return []

    candidates: List[Tuple[float, ExtractedInstance]] = []

    for lbl in range(1, num_labels):
        area_px = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_px < min_area:
            continue

        comp_bool = labels_map == lbl
        comp_scores = score_map[comp_bool]
        comp_sims = raw_sim_map[comp_bool]
        if comp_scores.size == 0:
            continue

        peak_score = float(np.percentile(comp_scores, 95))
        mean_score = float(comp_scores.mean())
        peak_sim = float(np.percentile(comp_sims, 95))

        if peak_score < score_threshold or peak_sim < min_fg_sim:
            continue

        comp_mask = comp_bool.astype(np.uint8)
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # Take the largest external contour for this connected component
        cnt = max(contours, key=cv2.contourArea)
        contour_area = float(cv2.contourArea(cnt))
        if contour_area < max(4.0, float(min_area) * 0.5):
            continue

        cnt = simplify_contour(cnt, float(polygon_epsilon), preserve_edges)

        pts = cnt.reshape(-1, 2).astype(np.float32)
        if len(pts) < 3:
            continue

        segmentation = [[float(p[0]), float(p[1])] for p in pts]
        x1 = float(np.clip(pts[:, 0].min(), 0.0, w - 1.0))
        y1 = float(np.clip(pts[:, 1].min(), 0.0, h - 1.0))
        x2 = float(np.clip(pts[:, 0].max(), 0.0, w - 1.0))
        y2 = float(np.clip(pts[:, 1].max(), 0.0, h - 1.0))
        if (x2 - x1) < 1.5 or (y2 - y1) < 1.5:
            continue

        # Confidence combines peak reliability and average interior consistency
        conf = float(np.clip(0.65 * peak_score + 0.35 * mean_score, 0.0, 1.0))
        rank_key = conf * (contour_area ** 0.25)

        candidates.append(
            (
                rank_key,
                ExtractedInstance(
                    segmentation=segmentation,
                    bbox=[x1, y1, x2, y2],
                    area=contour_area,
                    confidence=conf,
                    raw_sim=peak_sim,
                    mask=comp_mask,
                ),
            )
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    if max_instances > 0:
        candidates = candidates[:max_instances]
    return [inst for _, inst in candidates]
