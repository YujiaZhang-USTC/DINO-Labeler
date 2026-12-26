"""Visualization helpers for DINO-Labeler (polygons, boxes, live cutouts, heatmaps, charts)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .engine import ImageAnnotation, LabeledObject, PromptBox
from .formats import build_category_colors, hex_to_bgr, hex_to_rgb


def render_reference_canvas(
    image_rgb: np.ndarray,
    prompts: Sequence[PromptBox],
    color_map: Optional[Dict[str, str]] = None,
    pending_pt: Optional[Tuple[int, int]] = None,
    purified_objects: Optional[Sequence[LabeledObject]] = None,
    active_category: str = "",
) -> np.ndarray:
    """Render reference image with user boxes, optional live purified masks, and pending click crosshair."""
    vis = image_rgb.copy()
    cats = [p.category for p in prompts] + ([active_category] if active_category else [])
    colors = build_category_colors(cats, color_map)

    # 1) Optional semi-transparent purified mask preview underneath boxes
    if purified_objects:
        overlay = vis.copy()
        for obj in purified_objects:
            rgb = hex_to_rgb(colors.get(obj.category, "#00ff00"))
            if len(obj.segmentation) >= 3:
                pts = np.round(np.asarray(obj.segmentation, dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(overlay, [pts], rgb)
                cv2.polylines(vis, [pts], True, rgb, 2, cv2.LINE_AA)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

    # 2) User-drawn prompt boxes
    for idx, p in enumerate(prompts, start=1):
        rgb = hex_to_rgb(colors.get(p.category, "#00ff00"))
        x1, y1, x2, y2 = [int(round(v)) for v in p.bbox]
        cv2.rectangle(vis, (x1, y1), (x2, y2), rgb, 2)
        tag = f"#{idx} {p.category}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), rgb, -1)
        cv2.putText(
            vis,
            tag,
            (x1 + 3, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    # 3) Pending first click crosshair
    if pending_pt is not None:
        px, py = pending_pt
        rgb = hex_to_rgb(colors.get(active_category, "#ffdd33"))
        cv2.drawMarker(vis, (px, py), rgb, cv2.MARKER_CROSS, 20, 2)
        cv2.putText(
            vis,
            f"P1({px},{py}) -> Click P2",
            (max(6, min(px + 8, vis.shape[1] - 150)), max(18, py - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            rgb,
            1,
            cv2.LINE_AA,
        )

    return vis


def render_annotation_overlay_bgr(
    image_bgr: np.ndarray,
    annotation: ImageAnnotation,
    color_map: Optional[Dict[str, str]] = None,
    draw_polygons: bool = True,
    draw_bboxes: bool = True,
    alpha: float = 0.35,
) -> np.ndarray:
    """Render an `ImageAnnotation` onto a BGR image with filled polygons, outlines, boxes, and tags."""
    vis = image_bgr.copy()
    cats = [o.category for o in annotation.objects]
    colors = build_category_colors(cats, color_map)

    if draw_polygons and annotation.objects:
        poly_objs = [
            obj for obj in annotation.objects
            if getattr(obj, "shape_type", "polygon") != "rectangle" and len(obj.segmentation) >= 3
        ]
        if poly_objs:
            overlay = vis.copy()
            for obj in poly_objs:
                bgr = hex_to_bgr(colors.get(obj.category, "#00ff00"))
                pts = np.round(np.asarray(obj.segmentation, dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(overlay, [pts], bgr)
            vis = cv2.addWeighted(overlay, float(alpha), vis, 1.0 - float(alpha), 0)

    for obj in annotation.objects:
        bgr = hex_to_bgr(colors.get(obj.category, "#00ff00"))
        is_rect = getattr(obj, "shape_type", "polygon") == "rectangle"
        if draw_polygons and not is_rect and len(obj.segmentation) >= 3:
            pts = np.round(np.asarray(obj.segmentation, dtype=np.float32)).astype(np.int32)
            cv2.polylines(vis, [pts], True, bgr, 2, cv2.LINE_AA)
        if draw_bboxes or is_rect:
            x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox]
            cv2.rectangle(vis, (x1, y1), (x2, y2), bgr, 2 if is_rect else 1, cv2.LINE_AA)

        x1, y1 = int(round(obj.bbox[0])), int(round(obj.bbox[1]))
        tag = f"{obj.category} {'REF' if annotation.is_reference else f'{obj.confidence:.2f}'}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(th + 24, y1) if y1 < 24 else y1
        tx = max(0, min(x1, vis.shape[1] - tw - 6))
        cv2.rectangle(vis, (tx, ty - th - 4), (tx + tw + 6, ty + 2), bgr, -1)
        cv2.putText(
            vis,
            tag,
            (tx + 3, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    # Compact status badge in top-left (fits nicely even on 320x240 images)
    short_name = annotation.image_name if len(annotation.image_name) <= 22 else "..." + annotation.image_name[-19:]
    if getattr(annotation, "is_manual", False):
        prefix = "[MANUAL] "
        badge_fg = (120, 245, 165)
    elif annotation.is_reference:
        prefix = "[REF] "
        badge_fg = (240, 220, 90)
    else:
        prefix = ""
        badge_fg = (235, 240, 248)
    badge = (
        f"{prefix}{short_name} | objs={len(annotation.objects)}"
        if (annotation.is_reference or getattr(annotation, "is_manual", False))
        else f"{short_name} | objs={len(annotation.objects)} | c={annotation.min_confidence:.2f}"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 19), (20, 22, 28), -1)
    cv2.putText(
        vis,
        badge,
        (5, 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        badge_fg,
        1,
        cv2.LINE_AA,
    )
    return vis


def render_review_editor_canvas(
    image_bgr: np.ndarray,
    annotation: ImageAnnotation,
    color_map: Optional[Dict[str, str]] = None,
    selected_obj_idx: Optional[int] = None,
    draft_points: Optional[Sequence[Tuple[int, int]]] = None,
    edit_mode: str = "polygon",
    active_category: str = "",
) -> np.ndarray:
    """Render interactive QA review & manual re-labeling canvas (returns RGB uint8).

    Features:
    - Shows numbered `#1`, `#2`, ... prefixes matching the object selector dropdown
    - Highlights the currently selected object with a crisp bright halo for safe delete/reclass
    - Renders live in-progress manual polygon vertices & closing guide OR 2-point box crosshair
    """
    vis = image_bgr.copy()
    cats = [o.category for o in annotation.objects] + ([active_category] if active_category else [])
    colors = build_category_colors(cats, color_map)

    if annotation.objects:
        poly_objs = [
            obj for obj in annotation.objects
            if getattr(obj, "shape_type", "polygon") != "rectangle" and len(obj.segmentation) >= 3
        ]
        if poly_objs:
            overlay = vis.copy()
            for obj in poly_objs:
                bgr = hex_to_bgr(colors.get(obj.category, "#00ff00"))
                pts = np.round(np.asarray(obj.segmentation, dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(overlay, [pts], bgr)
            vis = cv2.addWeighted(overlay, 0.34, vis, 0.66, 0)

    for idx0, obj in enumerate(annotation.objects):
        idx = idx0 + 1
        bgr = hex_to_bgr(colors.get(obj.category, "#00ff00"))
        is_sel = selected_obj_idx is not None and idx0 == selected_obj_idx
        is_rect = getattr(obj, "shape_type", "polygon") == "rectangle"

        if not is_rect and len(obj.segmentation) >= 3:
            pts = np.round(np.asarray(obj.segmentation, dtype=np.float32)).astype(np.int32)
            if is_sel:
                cv2.polylines(vis, [pts], True, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.polylines(vis, [pts], True, bgr, 2, cv2.LINE_AA)

        x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox]
        if is_rect:
            if is_sel:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 4, cv2.LINE_AA)
            cv2.rectangle(vis, (x1, y1), (x2, y2), bgr, 2, cv2.LINE_AA)
        else:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255) if is_sel else bgr, 2 if is_sel else 1, cv2.LINE_AA)

        conf_tag = "MAN" if (obj.confidence >= 0.999 and getattr(annotation, "is_manual", False)) else (
            "REF" if annotation.is_reference else f"{obj.confidence:.2f}"
        )
        tag = f"#{idx} {obj.category} {conf_tag}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        ty = max(th + 24, y1) if y1 < 24 else y1
        tx = max(0, min(x1, vis.shape[1] - tw - 6))
        bg_col = (255, 255, 255) if is_sel else bgr
        cv2.rectangle(vis, (tx, ty - th - 4), (tx + tw + 6, ty + 2), bg_col, -1)
        cv2.putText(vis, tag, (tx + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (15, 15, 15), 1, cv2.LINE_AA)

    # Render in-progress manual drawing (polygon vertices OR first corner of a box)
    pts_list = list(draft_points or [])
    if pts_list:
        draw_bgr = hex_to_bgr(colors.get(active_category, "#ffdd33"))
        if edit_mode == "polygon":
            arr = np.array(pts_list, dtype=np.int32)
            if len(arr) >= 2:
                cv2.polylines(vis, [arr], False, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.polylines(vis, [arr], False, draw_bgr, 2, cv2.LINE_AA)
            if len(arr) >= 3:
                # Dotted guide line back to start point
                p_start, p_end = tuple(arr[0]), tuple(arr[-1])
                cv2.line(vis, p_end, p_start, (240, 240, 120), 1, cv2.LINE_AA)
            for vi, (px, py) in enumerate(pts_list, start=1):
                cv2.circle(vis, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(vis, (px, py), 3, draw_bgr, -1, cv2.LINE_AA)
                if vi == 1:
                    cv2.putText(vis, "P1", (min(px + 5, vis.shape[1] - 24), max(28, py - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 120), 1, cv2.LINE_AA)
        elif edit_mode in ("dino_box", "raw_box", "replace_box"):
            px, py = pts_list[0]
            cv2.drawMarker(vis, (px, py), (255, 255, 255), cv2.MARKER_CROSS, 22, 3)
            cv2.drawMarker(vis, (px, py), draw_bgr, cv2.MARKER_CROSS, 20, 2)
            hint_tail = " [Replace]" if edit_mode == "replace_box" else ""
            cv2.putText(
                vis,
                f"P1({px},{py}) -> Click P2{hint_tail}",
                (max(5, min(px + 6, vis.shape[1] - 165)), max(30, py - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (255, 255, 120),
                1,
                cv2.LINE_AA,
            )

    # Top status banner
    short_name = annotation.image_name if len(annotation.image_name) <= 22 else "..." + annotation.image_name[-19:]
    if getattr(annotation, "is_manual", False):
        prefix = "[MANUAL] "
        badge_fg = (120, 245, 165)
    elif annotation.is_reference:
        prefix = "[REF] "
        badge_fg = (240, 220, 90)
    else:
        prefix = ""
        badge_fg = (235, 240, 248)
    draft_info = f" | drawing={len(pts_list)}pt" if pts_list else ""
    badge = f"{prefix}{short_name} | objs={len(annotation.objects)}{draft_info}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 19), (20, 22, 28), -1)
    cv2.putText(vis, badge, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, badge_fg, 1, cv2.LINE_AA)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def render_confidence_chart_rgb(
    annotations: Sequence[ImageAnnotation],
    per_image_miou: Optional[Sequence[Optional[float]]] = None,
    threshold: float = 0.40,
) -> np.ndarray:
    """Render a clean per-image confidence & optional GT mIoU chart using pure OpenCV."""
    w, h = 920, 240
    pad_l, pad_r, pad_t, pad_b = 54, 22, 32, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    canvas = np.full((h, w, 3), 24, dtype=np.uint8)
    cv2.rectangle(canvas, (pad_l, pad_t), (w - pad_r, h - pad_b), (36, 40, 48), -1)

    for val in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = int(round(pad_t + plot_h * (1.0 - val)))
        cv2.line(canvas, (pad_l, y), (w - pad_r, y), (56, 62, 72), 1)
        cv2.putText(canvas, f"{val:.2f}", (8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 188, 200), 1, cv2.LINE_AA)

    n = len(annotations)
    if n < 2:
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    def x_pos(i: int) -> int:
        return int(round(pad_l + (i / float(n - 1)) * plot_w))

    def y_pos(v: float) -> int:
        return int(round(pad_t + plot_h * (1.0 - max(0.0, min(1.0, v)))))

    # Highlight reference frames (cyan) and manually edited/verified frames (magenta)
    for i, ann in enumerate(annotations):
        if ann.is_reference:
            x = x_pos(i)
            cv2.line(canvas, (x, pad_t), (x, h - pad_b), (220, 200, 60), 2)
        elif getattr(ann, "is_manual", False):
            x = x_pos(i)
            cv2.line(canvas, (x, pad_t), (x, h - pad_b), (210, 120, 255), 2)

    # Threshold dashed orange line
    ty = y_pos(threshold)
    for x in range(pad_l, w - pad_r, 14):
        cv2.line(canvas, (x, ty), (min(x + 7, w - pad_r), ty), (60, 165, 255), 1)

    # Confidence curve (bright green)
    pts_conf = np.array([[x_pos(i), y_pos(a.min_confidence)] for i, a in enumerate(annotations)], dtype=np.int32)
    cv2.polylines(canvas, [pts_conf], False, (95, 235, 145), 2, cv2.LINE_AA)

    # Optional GT Mask mIoU curve (gold)
    has_miou = per_image_miou is not None and any(v is not None for v in per_image_miou)
    if has_miou and per_image_miou is not None:
        seg: List[List[int]] = []
        for i, v in enumerate(per_image_miou):
            if v is not None:
                seg.append([x_pos(i), y_pos(v)])
            elif len(seg) >= 2:
                cv2.polylines(canvas, [np.array(seg, dtype=np.int32)], False, (255, 210, 60), 2, cv2.LINE_AA)
                seg = []
        if len(seg) >= 2:
            cv2.polylines(canvas, [np.array(seg, dtype=np.int32)], False, (255, 210, 60), 2, cv2.LINE_AA)

    cv2.putText(canvas, "Min Conf", (pad_l + 6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (95, 235, 145), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Thresh ({threshold:.2f})", (pad_l + 95, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 165, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Ref", (pad_l + 225, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 200, 60), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Manual", (pad_l + 275, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 120, 255), 1, cv2.LINE_AA)
    if has_miou:
        cv2.putText(canvas, "GT Mask mIoU", (pad_l + 355, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 210, 60), 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"Image Index (0 .. {n - 1})",
        (w // 2 - 75, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (185, 192, 204),
        1,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
