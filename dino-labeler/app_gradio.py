"""Interactive Gradio Auto-Labeling & Human-in-the-Loop Manual Correction Workbench for DINO-Labeler.

Workflow:
1. Load an image directory (defaults to D:\\front-1014-2 if present).
2. Box 1 (or more) reference image(s) with category labels and click "开始全目录自动打标".
3. In the right-hand QA & Human-in-the-Loop Editor (sorted lowest-confidence first):
   - Directly RE-LABEL or SUPPLEMENT any imperfect image right in place:
     * Manual polygon drawing (click vertices -> close polygon, ISAT-style precision)
     * 2-click DINO box-assisted cutout supplement (auto-extracts lane polygon inside box)
     * 2-click raw rectangle drawing
     * Click/select any existing object to change its category or delete it
     * Clear all objects on the image to re-label from scratch, or revert to initial auto-label
   - Save & immediately sync the corrected image to disk (ISAT/YOLO/LabelMe/COCO/vis_preview)
   - Optionally inject the manually corrected exact polygon(s) into the DINO reference bank
     and re-label all remaining unverified images while preserving all manually fixed/locked images!
"""

from __future__ import annotations

import copy
import os
import socket
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import gradio as gr
import numpy as np

from dinolabeler import (
    DINOAutoLabeler,
    DINOBackbone,
    ImageAnnotation,
    LabelerConfig,
    LabeledObject,
    MODEL_PRESETS,
    PromptBox,
    bootstrap_runtime_env,
    build_category_colors,
    build_model_ui_choices,
    clear_saved_hf_token,
    download_model_to_cache,
    evaluate_against_isat_dir,
    export_coco,
    export_labelme,
    export_voc_xml,
    export_yolo_det,
    export_yolo_seg,
    find_local_cached_snapshot,
    get_active_hf_token,
    get_cached_models_summary,
    get_default_model,
    get_hf_auth_status,
    imread_unicode,
    imwrite_unicode,
    is_auto_preload_enabled,
    is_gated_model_id,
    list_images_in_dir,
    load_isat_json,
    load_isat_yaml,
    load_voc_xml,
    polygon_to_mask,
    render_annotation_overlay_bgr,
    render_confidence_chart_rgb,
    render_reference_canvas,
    render_review_editor_canvas,
    resolve_model_id,
    save_hf_token_permanently,
    save_isat_annotations,
    set_default_model,
    set_runtime_preferences,
    sync_single_image_exports,
)

# Automatically load persisted `.env`, Hugging Face login cache, and mirror on startup
bootstrap_runtime_env(auto_mirror=True)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SAMPLE_DIR = r"D:\front-1014-2" if Path(r"D:\front-1014-2").exists() else ""

# Thread-safe GPU backbone cache shared between startup auto-preload and UI actions
_BACKBONE_LOCK = threading.Lock()
_BACKBONE_CACHE: Dict[Tuple[str, str, bool], DINOBackbone] = {}
_PRELOAD_STATE: Dict[str, str] = {
    "status": "idle",  # idle | loading | ready | skipped | error
    "model": "",
    "message": "",
}

TASK_MODE_CHOICES = [
    ("🎨 实例分割（多边形轮廓 + 外接框，适合车道线 / ISAT）", "segmentation"),
    ("📦 目标检测拉框（纯矩形框，适合车辆 / 行人 / 标识 / YOLO & VOC）", "detection"),
]

REFINEMENT_CHOICES = [
    ("DINO + Guided Filter + GrabCut（像素级精细边缘·推荐车道线/单色目标）", "grabcut"),
    ("DINO + Guided Filter（语义边缘对齐·推荐多色物体拉框/更快速度）", "guided"),
    ("纯 DINO 密集特征（最快·粗框检测）", "raw"),
]

EXPORT_FORMAT_CHOICES = [
    ("ISAT JSON + isat.yaml（与 front-1014-2 格式完全一致）", "isat"),
    ("YOLO 目标检测框 (.txt + classes.txt)", "yolo_det"),
    ("Pascal VOC 矩形框 (.xml，LabelImg 格式)", "voc"),
    ("YOLO-Seg 多边形分割 (.txt + classes.txt)", "yolo_seg"),
    ("LabelMe (.json，自动按分割/拉框输出 polygon 或 rectangle)", "labelme"),
    ("COCO JSON (annotations_coco.json)", "coco"),
    ("保存可视化叠加预览图 (vis_preview/*.jpg)", "vis"),
]

QA_EDIT_MODE_CHOICES = [
    ("✏️ 手绘多边形（逐点勾勒轮廓，精准分割重标/补标）", "polygon"),
    ("📦 直接拉矩形框（点 2 下：左上角→右下角，新增拉框）", "raw_box"),
    ("🔄 重拉选中框（点 2 下直接替换当前选中目标的框）", "replace_box"),
    ("🪄 画框自动抠图（点 2 下，DINO 抠出框内分割多边形）", "dino_box"),
    ("👆 仅查看 / 点击选中已有目标", "view"),
]


def _get_backbone(model_name: str, device: str, use_fp16: bool, hf_token: str = "") -> DINOBackbone:
    token_clean = (hf_token or "").strip()
    resolved_id = resolve_model_id(model_name.strip())
    cache_key = (resolved_id, device, bool(use_fp16))
    with _BACKBONE_LOCK:
        if cache_key not in _BACKBONE_CACHE:
            _BACKBONE_CACHE.clear()
            bb = DINOBackbone(
                model_name=model_name.strip(),
                device=device,
                use_fp16=use_fp16,
                hf_token=token_clean or None,
            )
            _BACKBONE_CACHE[cache_key] = bb
            _PRELOAD_STATE["status"] = "ready"
            _PRELOAD_STATE["model"] = model_name.strip()
            src_lbl = "本地缓存离线加载" if bb.loaded_from_cache else "在线下载并缓存"
            _PRELOAD_STATE["message"] = f"`{model_name.strip()}` 已就绪（{bb.device}, FP16={bb.use_fp16}, {src_lbl}）"
        return _BACKBONE_CACHE[cache_key]


def start_startup_preload(
    model_name: Optional[str] = None,
    device: str = "auto",
    use_fp16: bool = True,
) -> Optional[threading.Thread]:
    """Asynchronously preload the configured default DINO model on startup so inference is instant."""
    bootstrap_runtime_env(auto_mirror=True)
    target = (model_name or get_default_model()).strip()
    if not is_auto_preload_enabled():
        _PRELOAD_STATE.update(status="skipped", model=target, message="已关闭启动自动预加载（可在设置中重新开启）。")
        return None

    cached = find_local_cached_snapshot(target)
    has_tok = bool(get_active_hf_token())
    if cached is None and is_gated_model_id(target) and not has_tok:
        _PRELOAD_STATE.update(
            status="skipped",
            model=target,
            message=f"默认模型 `{target}` 尚未缓存且未绑定 HF Token；请在界面一次性绑定 Token 后即可自动下载加载。",
        )
        print(f"[预加载] 跳过 `{target}`：尚未绑定 HF Token。请先在页面绑定 1 次 Token。")
        return None

    _PRELOAD_STATE.update(
        status="loading",
        model=target,
        message=f"正在启动自动预加载 `{target}` 到设备（{'本地缓存秒开' if cached else '首次下载并缓存'}）...",
    )
    print(f"[预加载] 后台正在自动加载默认模型 `{target}` ...")

    def _worker() -> None:
        t0 = time.perf_counter()
        try:
            bb = _get_backbone(target, device=device, use_fp16=use_fp16)
            dt = time.perf_counter() - t0
            src_lbl = "本地缓存秒开" if bb.loaded_from_cache else "已自动下载并缓存"
            msg = f"`{target}` 已自动加载到 `{bb.device}`（{src_lbl}，耗时 {dt:.1f}s）"
            _PRELOAD_STATE.update(status="ready", model=target, message=msg)
            print(f"[预加载] 完成: {msg}")
        except Exception as exc:
            _PRELOAD_STATE.update(status="error", model=target, message=str(exc))
            print(f"[预加载] 失败 ({target}): {exc}")

    th = threading.Thread(target=_worker, name="dino-startup-preload", daemon=True)
    th.start()
    return th


def _render_model_status_md(extra_notice: str = "") -> str:
    """Format concise live status of HF auth, default startup model, cached models, and GPU preload."""
    auth = get_hf_auth_status(verify_online=False)
    default_m = get_default_model()
    cached = get_cached_models_summary()
    cached_dinov3 = [alias for alias, rid in MODEL_PRESETS.items() if "dinov3" in alias and rid in cached]

    lines: List[str] = []
    if extra_notice:
        lines.append(f"> {extra_notice}\n")

    st = _PRELOAD_STATE.get("status", "idle")
    msg = _PRELOAD_STATE.get("message", "")
    if st == "ready":
        lines.append(f"- **显存就绪**：🚀 {msg}")
    elif st == "loading":
        lines.append(f"- **显存状态**：⏳ {msg}（点击「🔄 刷新状态」查看完成情况）")
    elif st == "error":
        lines.append(f"- **预加载提示**：⚠️ {msg}")
    else:
        lines.append(f"- **启动默认模型**：`{default_m}`（自动预加载：`{'开启' if is_auto_preload_enabled() else '关闭'}`）")

    if auth["has_token"]:
        lines.append(
            f"- **Hugging Face 授权**：✅ **已永久绑定**（`{auth['masked_token']}`，来源：`{auth['source']}`，镜像：`{auth['endpoint']}`）"
            + (f" — 已缓存 DINOv3：`{', '.join(cached_dinov3)}`" if cached_dinov3 else " — 选中任意已 Agree 的 DINOv3 模型点「⬇️ 下载并加载」即可直接下载！")
        )
    else:
        lines.append(
            f"- **Hugging Face 授权**：ℹ️ 未绑定（DINOv2 已缓存免 Token 直接用；**如需直接下载 DINOv3，展开下方「🔑 DINOv3 一次性授权绑定」保存 1 次 Token 即可永久生效**）"
        )
    return "\n".join(lines)


def _pick_available_port(preferred: int = 7862) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 0


def _read_rgb(path: str) -> Optional[np.ndarray]:
    bgr = imread_unicode(path)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resolve_output_dir(dir_str: str, out_dir_str: str, in_place: bool) -> Path:
    src_dir = Path(dir_str)
    if in_place:
        return src_dir
    if out_dir_str and out_dir_str.strip():
        return Path(out_dir_str.strip())
    return src_dir.parent / f"{src_dir.name}_autolabeled"


def _renumber_objects(objects: List[LabeledObject]) -> None:
    for idx, o in enumerate(objects, start=1):
        o.group = idx
        o.layer = float(idx)


def _make_manual_polygon_object(
    points: Sequence[Tuple[int, int]],
    category: str,
    width: int,
    height: int,
) -> Optional[LabeledObject]:
    if len(points) < 3:
        return None
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    pts[:, 0] = np.clip(pts[:, 0], 0.0, max(width - 1.0, 0.0))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, max(height - 1.0, 0.0))
    area = float(cv2.contourArea(pts))
    if area < 4.0:
        return None
    x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
    seg = [[float(p[0]), float(p[1])] for p in pts]
    mask = polygon_to_mask(seg, height, width)
    return LabeledObject(
        category=category.strip() or "object",
        segmentation=seg,
        bbox=[x1, y1, x2, y2],
        area=area,
        confidence=1.0,
        raw_sim=1.0,
        mask=mask,
        shape_type="polygon",
    )


def _make_raw_box_object(
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    category: str,
    width: int,
    height: int,
) -> Optional[LabeledObject]:
    x1 = float(np.clip(min(p1[0], p2[0]), 0, width - 1))
    y1 = float(np.clip(min(p1[1], p2[1]), 0, height - 1))
    x2 = float(np.clip(max(p1[0], p2[0]), 0, width - 1))
    y2 = float(np.clip(max(p1[1], p2[1]), 0, height - 1))
    if (x2 - x1) < 3.0 or (y2 - y1) < 3.0:
        return None
    seg = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    mask = polygon_to_mask(seg, height, width)
    return LabeledObject(
        category=category.strip() or "object",
        segmentation=seg,
        bbox=[x1, y1, x2, y2],
        area=float((x2 - x1) * (y2 - y1)),
        confidence=1.0,
        raw_sim=1.0,
        mask=mask,
        shape_type="rectangle",
    )


def _hit_test_object(ann: ImageAnnotation, x: int, y: int) -> Optional[int]:
    """Return the index of the smallest object containing `(x, y)` (polygon first, bbox fallback)."""
    hits: List[Tuple[float, int]] = []
    for idx, obj in enumerate(ann.objects):
        if len(obj.segmentation) >= 3:
            pts = np.asarray(obj.segmentation, dtype=np.float32).reshape(-1, 2)
            inside = cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0
            if inside:
                hits.append((obj.area, idx))
                continue
        x1, y1, x2, y2 = obj.bbox
        if x1 <= x <= x2 and y1 <= y <= y2:
            hits.append((max(obj.area, (x2 - x1) * (y2 - y1)) + 1e6, idx))
    if not hits:
        return None
    hits.sort(key=lambda item: item[0])
    return hits[0][1]


def _annotation_to_exact_prompts(ann: ImageAnnotation) -> List[PromptBox]:
    """Convert an edited/manual `ImageAnnotation` into `PromptBox`es for DINO.

    Exact polygon masks are passed as-is (`refine_box=False`), while manually drawn
    rectangles still undergo box purification (`refine_box=True`) so background corners
    never pollute DINO foreground prototypes.
    """
    prompts: List[PromptBox] = []
    for obj in ann.objects:
        bx1, by1, bx2, by2 = [float(v) for v in obj.bbox]
        if getattr(obj, "shape_type", "polygon") == "rectangle":
            if (bx2 - bx1) < 3.0 or (by2 - by1) < 3.0:
                continue
            prompts.append(
                PromptBox(
                    category=obj.category,
                    bbox=(bx1, by1, bx2, by2),
                    mask=None,
                    refine_box=True,
                )
            )
        else:
            mask = (
                obj.mask
                if (obj.mask is not None and obj.mask.shape[:2] == (ann.height, ann.width))
                else polygon_to_mask(obj.segmentation, ann.height, ann.width)
            )
            if int(mask.sum()) < 8:
                continue
            prompts.append(
                PromptBox(
                    category=obj.category,
                    bbox=(bx1, by1, bx2, by2),
                    mask=mask,
                    refine_box=False,
                )
            )
    return prompts


def _format_ref_summary(ref_map: Dict[str, List[PromptBox]], current_name: str) -> str:
    active_refs = [(k, v) for k, v in ref_map.items() if v]
    if not active_refs:
        return (
            "**当前尚未绘制任何参考框。**\n\n"
            "请在上方预览图上**点击两次（左上角 → 右下角）**框选目标，支持在同一张图上框选多个类别/多个目标；"
            "如果目录已有 ISAT 标注，也可点击「导入当前图 ISAT 选框」快速体验。"
        )
    lines = [f"**已配置 {len(active_refs)} 张参考帧**（自动打标将融合以下所有参考帧特征）："]
    for fname, plist in active_refs:
        counts: Dict[str, int] = {}
        has_exact_mask = any(p.mask is not None for p in plist)
        for p in plist:
            counts[p.category] = counts.get(p.category, 0) + 1
        detail = ", ".join(f"`{c}`×{n}" for c, n in counts.items())
        tag = " *(含人工精标掩码)*" if has_exact_mask else ""
        marker = " *(当前查看)*" if fname == current_name else ""
        lines.append(f"- `{fname}`{tag}{marker}：{detail}")

    cur_list = ref_map.get(current_name, [])
    if cur_list:
        lines.append("\n**当前图选框明细**：")
        for idx, p in enumerate(cur_list, start=1):
            bx1, by1, bx2, by2 = [int(round(v)) for v in p.bbox]
            src_lbl = "精标掩码" if p.mask is not None else "矩形框"
            lines.append(f"  {idx}. `{p.category}` [{src_lbl}] — `[{bx1}, {by1}, {bx2}, {by2}]` ({bx2 - bx1}×{by2 - by1}px)")
    return "\n".join(lines)


def _format_obj_choices(ann: ImageAnnotation) -> List[Tuple[str, int]]:
    choices: List[Tuple[str, int]] = []
    for idx0, o in enumerate(ann.objects):
        label = f"#{idx0 + 1} {o.category} (面积 {o.area:.0f}px², 置信度 {o.confidence:.2f})"
        choices.append((label, idx0))
    return choices


def _load_directory_state(dir_str: str) -> Tuple[List[str], List[str], Dict[str, str], str, bool]:
    p = Path((dir_str or "").strip())
    default_cats = ["front_line", "side_line", "stop_line", "exit"]
    if not dir_str or not p.exists() or not p.is_dir():
        return [], default_cats, build_category_colors(default_cats), "", False

    imgs = list_images_in_dir(p)
    img_strs = [str(x) for x in imgs]
    cats, colors = load_isat_yaml(p)
    has_gt = any((x.with_suffix(".json")).exists() for x in imgs[: min(10, len(imgs))])
    default_out = str(p.parent / f"{p.name}_autolabeled")
    return img_strs, cats, colors, default_out, has_gt


def _load_existing_isat_annotations(
    img_paths: List[str],
    ann_dir: Path,
) -> Tuple[List[ImageAnnotation], List[str]]:
    """Load existing ISAT JSON files into `ImageAnnotation` list so user can resume QA editing anytime."""
    anns: List[ImageAnnotation] = []
    found_cats: List[str] = []
    for p_str in img_paths:
        ip = Path(p_str)
        bgr = imread_unicode(ip)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        jdata = load_isat_json(ann_dir / f"{ip.stem}.json")
        objs: List[LabeledObject] = []
        is_manual = False
        is_ref = False
        note = ""
        if jdata:
            note = str((jdata.get("info") or {}).get("note", ""))
            is_manual = "manual" in note.lower()
            is_ref = "reference" in note.lower()
            for idx, o in enumerate(jdata.get("objects", []), start=1):
                c = str(o.get("category", "")).strip()
                seg = o.get("segmentation", [])
                if not c or len(seg) < 3:
                    continue
                if c not in found_cats:
                    found_cats.append(c)
                mask = polygon_to_mask(seg, h, w)
                bb = o.get("bbox")
                if not bb or len(bb) != 4:
                    pts = np.asarray(seg, dtype=np.float32).reshape(-1, 2)
                    bb = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]
                area = float(o.get("area") or cv2.contourArea(np.asarray(seg, dtype=np.float32).reshape(-1, 2)))
                conf = 1.0
                onote = str(o.get("note", ""))
                if "dino_conf=" in onote:
                    try:
                        conf = float(onote.split("dino_conf=", 1)[1].split()[0])
                    except ValueError:
                        conf = 1.0
                objs.append(
                    LabeledObject(
                        category=c,
                        segmentation=[[float(pt[0]), float(pt[1])] for pt in seg],
                        bbox=[float(v) for v in bb],
                        area=area,
                        confidence=conf,
                        raw_sim=conf,
                        group=int(o.get("group") or idx),
                        layer=float(o.get("layer") or idx),
                        mask=mask,
                    )
                )
        min_c = min((o.confidence for o in objs), default=0.0) if not (is_manual or is_ref) else 1.0
        mean_c = (sum(o.confidence for o in objs) / len(objs)) if objs else 0.0
        if is_manual or is_ref:
            mean_c = 1.0
        anns.append(
            ImageAnnotation(
                image_path=str(ip),
                image_name=ip.name,
                width=w,
                height=h,
                objects=objs,
                min_confidence=min_c,
                mean_confidence=mean_c,
                is_reference=is_ref,
                is_manual=is_manual,
                manual_note=note if is_manual else "",
            )
        )
    return anns, found_cats


def _load_existing_yolo_det_annotations(
    img_paths: List[str],
    yolo_dir: Path,
    fallback_cats: Sequence[str],
) -> Tuple[List[ImageAnnotation], List[str]]:
    """Load existing YOLO-Det `.txt` labels into `ImageAnnotation` list (rectangle mode)."""
    cls_file = yolo_dir / "classes.txt"
    if cls_file.exists():
        cat_names = [line.strip() for line in cls_file.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
    else:
        cat_names = [c for c in fallback_cats if c != "__background__"]

    anns: List[ImageAnnotation] = []
    found_cats: List[str] = list(cat_names)
    for p_str in img_paths:
        ip = Path(p_str)
        bgr = imread_unicode(ip)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        txt_p = yolo_dir / f"{ip.stem}.txt"
        objs: List[LabeledObject] = []
        if txt_p.exists():
            for idx, raw_line in enumerate(txt_p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                parts = raw_line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    cid = int(float(parts[0]))
                    cx, cy, bw, bh = [float(x) for x in parts[1:5]]
                except ValueError:
                    continue
                cname = cat_names[cid] if 0 <= cid < len(cat_names) else f"class_{cid}"
                if cname not in found_cats:
                    found_cats.append(cname)
                x1 = float(np.clip((cx - 0.5 * bw) * w, 0.0, w - 1.0))
                y1 = float(np.clip((cy - 0.5 * bh) * h, 0.0, h - 1.0))
                x2 = float(np.clip((cx + 0.5 * bw) * w, 0.0, w - 1.0))
                y2 = float(np.clip((cy + 0.5 * bh) * h, 0.0, h - 1.0))
                if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
                    continue
                seg = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                objs.append(
                    LabeledObject(
                        category=cname,
                        segmentation=seg,
                        bbox=[x1, y1, x2, y2],
                        area=float((x2 - x1) * (y2 - y1)),
                        confidence=1.0,
                        raw_sim=1.0,
                        group=idx,
                        layer=float(idx),
                        mask=polygon_to_mask(seg, h, w),
                        shape_type="rectangle",
                    )
                )
        anns.append(
            ImageAnnotation(
                image_path=str(ip),
                image_name=ip.name,
                width=w,
                height=h,
                objects=objs,
                min_confidence=1.0 if objs else 0.0,
                mean_confidence=1.0 if objs else 0.0,
            )
        )
    return anns, found_cats


def _load_existing_voc_annotations(
    img_paths: List[str],
    voc_dir: Path,
) -> Tuple[List[ImageAnnotation], List[str]]:
    """Load existing Pascal VOC `.xml` labels into `ImageAnnotation` list (rectangle mode)."""
    anns: List[ImageAnnotation] = []
    found_cats: List[str] = []
    for p_str in img_paths:
        ip = Path(p_str)
        bgr = imread_unicode(ip)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        parsed = load_voc_xml(voc_dir / f"{ip.stem}.xml") or []
        objs: List[LabeledObject] = []
        for idx, item in enumerate(parsed, start=1):
            c = str(item["category"])
            if c not in found_cats:
                found_cats.append(c)
            x1, y1, x2, y2 = [float(v) for v in item["bbox"]]
            seg = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            objs.append(
                LabeledObject(
                    category=c,
                    segmentation=seg,
                    bbox=[x1, y1, x2, y2],
                    area=float((x2 - x1) * (y2 - y1)),
                    confidence=1.0,
                    raw_sim=1.0,
                    group=idx,
                    layer=float(idx),
                    mask=polygon_to_mask(seg, h, w),
                    shape_type="rectangle",
                )
            )
        anns.append(
            ImageAnnotation(
                image_path=str(ip),
                image_name=ip.name,
                width=w,
                height=h,
                objects=objs,
                min_confidence=1.0 if objs else 0.0,
                mean_confidence=1.0 if objs else 0.0,
            )
        )
    return anns, found_cats


def _compute_review_order(anns: List[ImageAnnotation], sort_mode: str) -> List[int]:
    if not anns:
        return []
    if sort_mode == "low_conf":
        # Unverified auto-labeled images FIRST (empty -> lowest confidence), then manual/reference at the end
        return sorted(
            range(len(anns)),
            key=lambda i: (
                1 if (anns[i].is_reference or anns[i].is_manual) else 0,
                1 if len(anns[i].objects) > 0 else 0,
                anns[i].min_confidence,
                i,
            ),
        )
    return list(range(len(anns)))


def _build_gallery_items(
    anns: List[ImageAnnotation],
    order: List[int],
    colors: Dict[str, str],
) -> List[Tuple[np.ndarray, str]]:
    gallery_items: List[Tuple[np.ndarray, str]] = []
    if not anns:
        return gallery_items
    sample_indices = list(order[:12]) + list(np.linspace(0, len(anns) - 1, min(12, len(anns)), dtype=int))
    seen_g = set()
    for gi in sample_indices:
        gi = int(gi)
        if gi in seen_g:
            continue
        seen_g.add(gi)
        ann = anns[gi]
        b = imread_unicode(ann.image_path)
        if b is not None:
            ov = render_annotation_overlay_bgr(b, ann, color_map=colors)
            tag = "[MANUAL] " if ann.is_manual else ("[REF] " if ann.is_reference else "")
            gallery_items.append(
                (
                    cv2.cvtColor(ov, cv2.COLOR_BGR2RGB),
                    f"{tag}{ann.image_name} (objs={len(ann.objects)}, c={ann.min_confidence:.2f})",
                )
            )
    return gallery_items


def _export_full_batch(
    annotations: Sequence[ImageAnnotation],
    target_out: Path,
    src_dir: Path,
    in_place: bool,
    exp_formats: Sequence[str],
    used_cats: Sequence[str],
    all_colors: Dict[str, str],
) -> List[str]:
    target_out.mkdir(parents=True, exist_ok=True)
    exported_notes: List[str] = []
    fmts = set(exp_formats or ["isat"])
    if "isat" in fmts:
        isat_dir = target_out if in_place else (target_out / "isat")
        save_isat_annotations(
            annotations,
            isat_dir,
            categories=used_cats,
            color_map=all_colors,
            source_folder_hint=str(src_dir),
        )
        exported_notes.append(f"- **ISAT (JSON + isat.yaml)**：`{isat_dir}`")
    if "yolo_seg" in fmts:
        ys_dir = target_out / "yolo_seg"
        export_yolo_seg(annotations, ys_dir, used_cats)
        exported_notes.append(f"- **YOLO-Seg**：`{ys_dir}`")
    if "yolo_det" in fmts:
        yd_dir = target_out / "yolo_det"
        export_yolo_det(annotations, yd_dir, used_cats)
        exported_notes.append(f"- **YOLO-Det**：`{yd_dir}`")
    if "voc" in fmts:
        voc_dir = target_out / "voc"
        export_voc_xml(annotations, voc_dir, folder_name=src_dir.name)
        exported_notes.append(f"- **Pascal VOC XML (LabelImg)**：`{voc_dir}`")
    if "labelme" in fmts:
        lm_dir = target_out / "labelme"
        export_labelme(annotations, lm_dir)
        exported_notes.append(f"- **LabelMe**：`{lm_dir}`")
    if "coco" in fmts:
        coco_path = export_coco(annotations, target_out / "coco", used_cats)
        exported_notes.append(f"- **COCO JSON**：`{coco_path}`")
    if "vis" in fmts:
        vis_dir = target_out / "vis_preview"
        vis_dir.mkdir(parents=True, exist_ok=True)
        for ann in annotations:
            b = imread_unicode(ann.image_path)
            if b is not None:
                ov = render_annotation_overlay_bgr(b, ann, color_map=all_colors)
                imwrite_unicode(vis_dir / f"{Path(ann.image_name).stem}_vis.jpg", ov)
        exported_notes.append(f"- **可视化预览图**：`{vis_dir}`")
    return exported_notes


def build_app() -> gr.Blocks:
    init_imgs, init_cats, init_colors, init_out_dir, init_has_gt = _load_directory_state(DEFAULT_SAMPLE_DIR)
    init_rgb = _read_rgb(init_imgs[0]) if init_imgs else None
    init_name = Path(init_imgs[0]).name if init_imgs else ""
    init_default_model = get_default_model()
    init_preset_val = init_default_model if init_default_model in MODEL_PRESETS else "dinov2-small-reg"
    init_custom_val = "" if init_default_model in MODEL_PRESETS else init_default_model
    init_model_choices = build_model_ui_choices()
    init_auth = get_hf_auth_status(verify_online=False)
    init_token_placeholder = (
        f"已永久绑定 ({init_auth['masked_token']})，留空自动使用；如需更换可重新粘贴"
        if init_auth["has_token"]
        else "粘贴 hf_xxxxxxxxxxxxxxxxxxxx 后点击下方「保存授权（永久生效）」"
    )
    init_status = (
        f"已自动加载目录 `{DEFAULT_SAMPLE_DIR}`：共 **{len(init_imgs)}** 张图片"
        + ("（检测到已有 ISAT JSON，可一键导入首帧选框并开启 GT 自动跑分）" if init_has_gt else "")
        if init_imgs
        else "请输入包含待打标图片的本地目录路径，然后点击「加载图片目录」。"
    )
    init_slider_max = max(1, len(init_imgs) - 1)

    with gr.Blocks(title="DINO-Labeler 单图框选全目录自动打标与人工协同补标工作台") as demo:
        gr.Markdown(
            """
            # DINO-Labeler：单图框选全目录自动打标 & 人机协同补标工作台
            **1 张图画框 → 全目录自动标注 → 右侧质检台直接人工重标/补标/删改 → 即时同步导出或加入参考帧二次传播**。
            原生兼容 **ISAT 多边形+外接框**（与 `D:\\front-1014-2` 一致）以及 **YOLO-Seg / YOLO-Det / LabelMe / COCO**。
            """
        )

        # Session states
        image_paths_state = gr.State(init_imgs)
        categories_state = gr.State(init_cats)
        color_map_state = gr.State(init_colors)
        ref_prompts_state = gr.State({})  # Dict[filename, List[PromptBox]]
        current_idx_state = gr.State(0)
        current_rgb_state = gr.State(init_rgb)
        pending_pt_state = gr.State(None)
        purified_preview_state = gr.State([])

        # QA Review & In-Place Manual Editing states
        annotations_state = gr.State([])  # List[ImageAnnotation]
        orig_backup_state = gr.State({})  # Dict[filename, List[LabeledObject]]
        review_order_state = gr.State([])  # List[int]
        review_pos_state = gr.State(0)
        review_draft_pts_state = gr.State([])  # List[Tuple[int, int]]
        review_sel_obj_state = gr.State(None)  # Optional[int]

        with gr.Row():
            # ==================== LEFT COLUMN: Directory & Reference Prompting ====================
            with gr.Column(scale=5):
                with gr.Group():
                    gr.Markdown("### 1. 加载图片目录与输出设置")
                    with gr.Row():
                        dir_input = gr.Textbox(
                            label="待标注图片目录路径",
                            value=DEFAULT_SAMPLE_DIR,
                            placeholder=r"例如: D:\front-1014-2 或 D:\datasets\lane_images",
                            scale=4,
                        )
                        btn_load_dir = gr.Button("加载图片目录", variant="secondary", scale=1)
                    dir_status_md = gr.Markdown(init_status)

                    with gr.Row():
                        out_dir_input = gr.Textbox(
                            label="标注输出目录（默认独立新目录，安全不覆盖原标注）",
                            value=init_out_dir,
                            placeholder=r"例如: D:\front-1014-2_autolabeled",
                            scale=4,
                        )
                        write_in_place = gr.Checkbox(
                            label="直接写入原图目录（ISAT 原地保存）",
                            value=False,
                            scale=2,
                        )

                with gr.Group():
                    gr.Markdown("### 2. 框选参考图（点击两次：左上角 → 右下角，可框多类/多框）")
                    with gr.Row():
                        btn_prev_img = gr.Button("◀ 上一张", scale=1)
                        img_idx_slider = gr.Slider(
                            minimum=0,
                            maximum=init_slider_max,
                            value=0,
                            step=1,
                            label=f"切换参考图索引（当前：{init_name or '无'}）",
                            scale=4,
                        )
                        btn_next_img = gr.Button("下一张 ▶", scale=1)

                    with gr.Row():
                        cat_dropdown = gr.Dropdown(
                            label="当前画框类别",
                            choices=init_cats,
                            value=init_cats[0] if init_cats else "front_line",
                            scale=2,
                        )
                        new_cat_input = gr.Textbox(
                            label="新增自定义类别名",
                            placeholder="例如: zebra_line",
                            scale=2,
                        )
                        btn_add_cat = gr.Button("添加类别", scale=1)

                    ref_canvas = gr.Image(
                        label="参考图标注画布（点击第1点定左上角，点击第2点定右下角完成画框）",
                        value=init_rgb,
                        type="numpy",
                        interactive=False,
                    )

                    with gr.Row():
                        btn_undo_box = gr.Button("撤销上一个框")
                        btn_clear_cur = gr.Button("清空当前图选框")
                        btn_clear_all = gr.Button("清空全部参考帧")
                    with gr.Row():
                        btn_preview_cutout = gr.Button("🔍 预览框内精准抠图", variant="secondary")
                        btn_import_isat = gr.Button("📥 导入当前图已有 ISAT 选框", variant="secondary")

                    ref_summary_md = gr.Markdown(_format_ref_summary({}, init_name))

                with gr.Group():
                    gr.Markdown("### 3. 标注任务模式（分割 / 拉框）、模型与导出格式")
                    task_mode = gr.Radio(
                        label="选择标注任务类型（切换后自动推荐对应导出格式与质检画笔）",
                        choices=TASK_MODE_CHOICES,
                        value="segmentation",
                    )
                    model_preset = gr.Dropdown(
                        label="DINO 视觉骨干模型（实时显示本地缓存与授权状态）",
                        choices=init_model_choices,
                        value=init_preset_val,
                    )
                    model_status_md = gr.Markdown(_render_model_status_md())
                    with gr.Row():
                        btn_download_load = gr.Button("⬇️ 下载并加载当前模型", variant="secondary", scale=2)
                        btn_set_default_model = gr.Button("⭐ 设为启动默认（下次自动加载）", variant="secondary", scale=2)
                        btn_refresh_model_status = gr.Button("🔄 刷新状态", scale=1)

                    with gr.Accordion("🔑 DINOv3 一次性授权绑定（配 1 次永久免填）/ 本地路径 / 镜像与设备", open=False):
                        gr.Markdown(
                            "Meta 官方 DINOv3 只需绑定 **1 次** Hugging Face Read Token，就会自动保存到本机 `.env` 与全局 HF 缓存，"
                            "以后每次启动自动加载，选任意已 Agree 的 DINOv3 模型均可一键直接下载（`D:\\dino-tracker` 也会同步生效）。"
                        )
                        hf_token_input = gr.Textbox(
                            label="Hugging Face Read Token（保存 1 次后永久自动加载）",
                            type="password",
                            value="",
                            placeholder=init_token_placeholder,
                        )
                        with gr.Row():
                            hf_endpoint_input = gr.Textbox(
                                label="可选镜像站 HF_ENDPOINT（留空则自动检测；国内常用 https://hf-mirror.com）",
                                value=os.environ.get("HF_ENDPOINT", ""),
                                placeholder="https://hf-mirror.com",
                                scale=3,
                            )
                            auto_preload_chk = gr.Checkbox(
                                label="启动时自动预加载默认模型到显卡",
                                value=is_auto_preload_enabled(),
                                scale=2,
                            )
                        with gr.Row():
                            btn_save_hf_token = gr.Button("💾 保存授权与配置（永久生效）", variant="primary", scale=2)
                            btn_clear_hf_token = gr.Button("🗑️ 清除已保存 Token", scale=1)

                        custom_model_id = gr.Textbox(
                            label="自定义本地模型目录或 HF Repo ID（留空则使用上方下拉选择）",
                            placeholder=r"例如: D:\models\dinov3-vits16 或 facebook/dinov3-vitb16-pretrain-lvd1689m",
                            value=init_custom_val,
                        )
                        with gr.Row():
                            device_choice = gr.Dropdown(label="推理设备", choices=["auto", "cuda", "cpu"], value="auto")
                            use_fp16 = gr.Checkbox(label="CUDA 半精度加速 (BF16/FP16)", value=True)

                    refinement_mode = gr.Radio(
                        label="掩码与多边形边缘细化算法",
                        choices=REFINEMENT_CHOICES,
                        value="grabcut",
                    )
                    export_formats = gr.CheckboxGroup(
                        label="导出标注格式（自动打标与人工修正保存均同步写入）",
                        choices=EXPORT_FORMAT_CHOICES,
                        value=["isat", "vis"],
                    )

                    with gr.Accordion("⚙️ 分割/拉框超参数（分辨率 / 阈值 / 合并碎片框 / 序列记忆 / GT 评测）", open=False):
                        with gr.Row():
                            input_size = gr.Slider(336, 896, value=672, step=28, label="DINO 输入分辨率（长边）")
                            score_thresh = gr.Slider(0.15, 0.80, value=0.40, step=0.02, label="检出综合置信度阈值")
                        with gr.Row():
                            min_fg_sim = gr.Slider(0.20, 0.80, value=0.42, step=0.02, label="最低前景相似度阈值")
                            mask_thresh = gr.Slider(0.15, 0.75, value=0.40, step=0.02, label="掩码二值化阈值")
                        with gr.Row():
                            min_area = gr.Slider(10, 500, value=36, step=6, label="最小目标像素面积")
                            max_instances = gr.Slider(0, 10, value=0, step=1, label="每类最多实例数（0=不限）")
                        with gr.Row():
                            poly_eps = gr.Slider(0.0, 4.0, value=1.2, step=0.2, label="分割模式：多边形简化精度 (epsilon px)")
                            box_merge_gap = gr.Slider(0, 40, value=0, step=2, label="拉框模式：相邻同类碎片框合并距离 (px)")
                        with gr.Row():
                            purify_ref = gr.Checkbox(label="参考框内自动精准抠图（提纯前景特征，强烈推荐）", value=True)
                            seq_memory = gr.Checkbox(label="启用连续帧自适应记忆库", value=False)
                        with gr.Row():
                            spatial_weight = gr.Slider(0.0, 0.60, value=0.0, step=0.05, label="固定机位空间位置先验")
                            max_images = gr.Slider(0, 2000, value=0, step=10, label="最多处理图片数（0=全目录）")
                        auto_eval_gt = gr.Checkbox(label="若原目录含 GT ISAT JSON，自动计算 mIoU 评测报告", value=True)

                    btn_run_all = gr.Button("🚀 开始全目录自动打标", variant="primary", size="lg")

            # ==================== RIGHT COLUMN: Results, QA & Direct Manual Re-Label / Supplement ====================
            with gr.Column(scale=6):
                gr.Markdown("### 4. 质检抽查 & 人机协同直接重标 / 补标工作台")
                run_summary_md = gr.Markdown(
                    "在左侧框选 **1 张参考图** 并点击 **「🚀 开始全目录自动打标」**；"
                    "若已有上次自动打标结果，也可直接点击下方「📂 加载已有 ISAT 标注进入质检补标」继续人工精修。"
                )

                with gr.Group():
                    with gr.Row():
                        review_sort = gr.Radio(
                            label="抽检排序方式",
                            choices=[
                                ("按置信度从低到高（未校对难例优先）", "low_conf"),
                                ("按文件原顺序浏览", "index"),
                            ],
                            value="low_conf",
                            scale=3,
                        )
                        btn_load_existing_qa = gr.Button("📂 加载已有标注 (ISAT/YOLO/VOC) 进质检", variant="secondary", scale=2)

                    with gr.Row():
                        btn_rev_prev = gr.Button("◀ 上一张", scale=1)
                        review_slider = gr.Slider(
                            minimum=0,
                            maximum=1,
                            value=0,
                            step=1,
                            label="当前抽检图序号",
                            scale=4,
                        )
                        btn_rev_next = gr.Button("下一张 ▶", scale=1)
                        btn_confirm_ok = gr.Button("✅ 无误锁定→下张", variant="secondary", scale=2)

                    # Interactive canvas: click directly to draw polygon / DINO box / raw box / select object!
                    review_image = gr.Image(
                        label="人机协同交互画布（支持直接点击画多边形/画框补标/选中删改）",
                        type="numpy",
                        interactive=False,
                    )

                    # Direct Manual Re-Labeling & Supplementing Toolbar
                    with gr.Group():
                        gr.Markdown("#### ✏️ 直接人工重标 / 补标工具条")
                        with gr.Row():
                            qa_edit_mode = gr.Radio(
                                label="点击画布操作模式",
                                choices=QA_EDIT_MODE_CHOICES,
                                value="polygon",
                                scale=4,
                            )
                            qa_cat_dropdown = gr.Dropdown(
                                label="补标 / 改类目标类别",
                                choices=init_cats,
                                value=init_cats[0] if init_cats else "front_line",
                                scale=2,
                            )

                        with gr.Row():
                            btn_finish_poly = gr.Button("✅ 闭合完成当前多边形", variant="primary", scale=2)
                            btn_undo_pt = gr.Button("↩️ 撤销上一点", scale=1)
                            btn_cancel_draw = gr.Button("✖️ 取消当前绘制", scale=1)

                        with gr.Row():
                            qa_obj_dropdown = gr.Dropdown(
                                label="管理当前图已有目标（选中后可改类或删除）",
                                choices=[],
                                value=None,
                                scale=3,
                            )
                            btn_reclass_obj = gr.Button("🔄 改为所选类别", scale=1)
                            btn_delete_obj = gr.Button("🗑️ 删除选中目标", scale=1)

                        with gr.Row():
                            btn_clear_img_objs = gr.Button("🧹 清空本图全部标注（人工重标）")
                            btn_revert_auto = gr.Button("↩️ 还原自动打标初始结果")

                        with gr.Row():
                            btn_save_cur = gr.Button("💾 保存本图修改并同步导出", variant="secondary", scale=2)
                            btn_save_next = gr.Button("💾 保存并跳至下一张待查图 ⏭", variant="primary", scale=2)

                        with gr.Row():
                            btn_reprop_with_manual = gr.Button(
                                "🧠 将当前人工标注加入参考帧，并重标其余未锁定图片",
                                variant="secondary",
                            )

                    review_detail_md = gr.Markdown("运行自动打标或加载已有标注后，可直接在此画多边形/画框完成补标与重标。")

                telemetry_chart = gr.Image(
                    label="全目录逐图最低置信度 / 人工校对进度 / GT Mask mIoU 曲线",
                    type="numpy",
                    interactive=False,
                )
                review_gallery = gr.Gallery(
                    label="抽样缩略图总览（点击可放大查看）",
                    columns=4,
                    height=280,
                    object_fit="contain",
                )
                run_log_box = gr.Textbox(label="运行日志与同步导出记录", lines=5, interactive=False)

        # ==================== Helper Rendering Functions ====================
        def _render_cur_ref_canvas(
            img_paths: List[str],
            idx: int,
            ref_map: Dict[str, List[PromptBox]],
            colors: Dict[str, str],
            pending_pt: Optional[Tuple[int, int]],
            purified_objs: List[LabeledObject],
            active_cat: str,
        ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str, str]:
            if not img_paths:
                return None, None, "无图片", _format_ref_summary(ref_map, "")
            idx = max(0, min(int(idx), len(img_paths) - 1))
            path = img_paths[idx]
            name = Path(path).name
            rgb = _read_rgb(path)
            if rgb is None:
                return None, None, name, f"无法读取图片：`{path}`"
            vis = render_reference_canvas(
                rgb,
                prompts=ref_map.get(name, []),
                color_map=colors,
                pending_pt=pending_pt,
                purified_objects=purified_objs,
                active_category=active_cat,
            )
            return rgb, vis, name, _format_ref_summary(ref_map, name)

        def _render_qa_view(
            anns: List[ImageAnnotation],
            order: List[int],
            pos: int,
            colors: Dict[str, str],
            sel_obj: Optional[int],
            draft_pts: List[Tuple[int, int]],
            edit_mode: str,
            active_cat: str,
            status_banner: str = "",
        ):
            if not anns or not order:
                return (
                    0,
                    None,
                    "暂无自动打标结果。请先点击左侧「🚀 开始全目录自动打标」或点击「📂 加载已有 ISAT 标注进入质检」。",
                    gr.update(maximum=1, value=0, label="当前抽检图序号"),
                    gr.update(choices=[], value=None),
                    None,
                )

            pos = max(0, min(int(pos), len(order) - 1))
            ann = anns[order[pos]]
            if sel_obj is not None and (sel_obj < 0 or sel_obj >= len(ann.objects)):
                sel_obj = 0 if ann.objects else None

            bgr = imread_unicode(ann.image_path)
            if bgr is None:
                return (
                    pos,
                    None,
                    f"无法读取原图：`{ann.image_path}`",
                    gr.update(maximum=max(1, len(order) - 1), value=pos),
                    gr.update(choices=[], value=None),
                    None,
                )

            vis_rgb = render_review_editor_canvas(
                bgr,
                ann,
                color_map=colors,
                selected_obj_idx=sel_obj,
                draft_points=draft_pts,
                edit_mode=edit_mode,
                active_category=active_cat,
            )

            manual_cnt = sum(1 for a in anns if a.is_manual)
            state_badge = (
                "🟢 **[人工已修/锁定]**"
                if ann.is_manual
                else ("🔵 **[参考帧]**" if ann.is_reference else f"🟡 **[待核查 · 最低置信度 `{ann.min_confidence:.3f}`]**")
            )
            lines = []
            if status_banner:
                lines.append(f"> {status_banner}\n")
            lines.append(
                f"**图片**：`{ann.image_name}` ({ann.width}×{ann.height}) — {state_badge} | "
                f"当前目标数：**{len(ann.objects)}** | 已人工校对：**{manual_cnt}/{len(anns)}**"
            )
            if draft_pts:
                if edit_mode == "polygon":
                    lines.append(
                        f"- ✏️ *正在手绘 `{active_cat}` 多边形：已点 **{len(draft_pts)}** 个顶点*"
                        + ("（点击「✅ 闭合完成当前多边形」保存）" if len(draft_pts) >= 3 else "（至少需要 3 个顶点）")
                    )
                else:
                    lines.append(f"- ✏️ *正在为 `{active_cat}` 画框：已定左上角 `P1{draft_pts[0]}`，请点击第 2 点完成*")

            if ann.objects:
                for idx0, o in enumerate(ann.objects):
                    mark = "👉 " if (sel_obj is not None and idx0 == sel_obj) else "- "
                    bx1, by1, bx2, by2 = [int(round(v)) for v in o.bbox]
                    lines.append(
                        f"{mark}**#{idx0 + 1}** `{o.category}` | 置信度 `{o.confidence:.3f}` | "
                        f"面积 `{o.area:.0f}px²` | 顶点数 `{len(o.segmentation)}` | 框 `[{bx1},{by1},{bx2},{by2}]`"
                    )
            else:
                lines.append("- *当前图无标注目标。可直接在画布上点击手绘多边形或画框补标！*")

            obj_choices = _format_obj_choices(ann)
            slider_upd = gr.update(
                maximum=max(1, len(order) - 1),
                value=pos,
                label=f"当前抽检图序号（{pos + 1}/{len(order)}：{ann.image_name}）",
            )
            obj_dd_upd = gr.update(choices=obj_choices, value=sel_obj)
            return pos, vis_rgb, "\n".join(lines), slider_upd, obj_dd_upd, sel_obj

        # ==================== Left-side Directory & Reference Handlers ====================
        def on_load_dir(dir_str: str):
            imgs, cats, colors, out_dir, has_gt = _load_directory_state(dir_str)
            if not imgs:
                return (
                    [],
                    cats,
                    colors,
                    {},
                    0,
                    None,
                    None,
                    None,
                    [],
                    gr.update(maximum=1, value=0, label="切换参考图索引（无）"),
                    gr.update(choices=cats, value=cats[0] if cats else "front_line"),
                    gr.update(choices=cats, value=cats[0] if cats else "front_line"),
                    out_dir,
                    f"错误：目录 `{dir_str}` 不存在或未找到支持的图片文件（.jpg/.png/.bmp/.webp）。",
                    _format_ref_summary({}, ""),
                )
            rgb0 = _read_rgb(imgs[0])
            name0 = Path(imgs[0]).name
            status = (
                f"已加载目录 `{dir_str}`：共 **{len(imgs)}** 张图片（首个文件 `{name0}`）"
                + ("；检测到已有 ISAT `.json` 标注，可导入首帧选框或直接加载进入右侧质检台。" if has_gt else "。")
            )
            return (
                imgs,
                cats,
                colors,
                {},
                0,
                rgb0,
                rgb0,
                None,
                [],
                gr.update(maximum=max(1, len(imgs) - 1), value=0, label=f"切换参考图索引（1/{len(imgs)}：{name0}）"),
                gr.update(choices=cats, value=cats[0] if cats else "front_line"),
                gr.update(choices=cats, value=cats[0] if cats else "front_line"),
                out_dir,
                status,
                _format_ref_summary({}, name0),
            )

        def on_jump_image(target_idx, img_paths, ref_map, colors, active_cat):
            if not img_paths:
                return 0, None, None, None, [], gr.update(), _format_ref_summary(ref_map, "")
            idx = max(0, min(int(target_idx), len(img_paths) - 1))
            rgb, vis, name, summary = _render_cur_ref_canvas(img_paths, idx, ref_map, colors, None, [], active_cat)
            return (
                idx,
                rgb,
                vis,
                None,
                [],
                gr.update(value=idx, label=f"切换参考图索引（{idx + 1}/{len(img_paths)}：{name}）"),
                summary,
            )

        def on_step_image(delta, cur_idx, img_paths, ref_map, colors, active_cat):
            return on_jump_image(int(cur_idx) + delta, img_paths, ref_map, colors, active_cat)

        def on_add_category(new_name, cats, colors):
            name = (new_name or "").strip()
            if not name or name == "__background__":
                return cats, colors, gr.update(), gr.update(), ""
            new_cats = list(cats)
            if name not in new_cats:
                new_cats.append(name)
            new_colors = build_category_colors(new_cats, colors)
            return (
                new_cats,
                new_colors,
                gr.update(choices=new_cats, value=name),
                gr.update(choices=new_cats, value=name),
                "",
            )

        def on_click_ref_canvas(raw_rgb, img_paths, cur_idx, ref_map, colors, pending_pt, active_cat, evt: gr.SelectData):
            if raw_rgb is None or not img_paths or evt is None or evt.index is None:
                return raw_rgb, ref_map, pending_pt, [], _format_ref_summary(ref_map, "")
            cx, cy = int(evt.index[0]), int(evt.index[1])
            name = Path(img_paths[cur_idx]).name
            cat = (active_cat or "object").strip()
            updated_map = {k: list(v) for k, v in ref_map.items()}

            if pending_pt is None:
                vis = render_reference_canvas(
                    raw_rgb, prompts=updated_map.get(name, []), color_map=colors, pending_pt=(cx, cy), active_category=cat
                )
                return vis, updated_map, (cx, cy), [], _format_ref_summary(updated_map, name)

            px, py = pending_pt
            x1, y1 = float(min(px, cx)), float(min(py, cy))
            x2, y2 = float(max(px, cx)), float(max(py, cy))
            if (x2 - x1) >= 4.0 and (y2 - y1) >= 4.0:
                updated_map.setdefault(name, []).append(PromptBox(category=cat, bbox=(x1, y1, x2, y2)))

            vis = render_reference_canvas(
                raw_rgb, prompts=updated_map.get(name, []), color_map=colors, pending_pt=None, active_category=cat
            )
            return vis, updated_map, None, [], _format_ref_summary(updated_map, name)

        def on_undo_box(raw_rgb, img_paths, cur_idx, ref_map, colors, active_cat):
            if not img_paths or raw_rgb is None:
                return raw_rgb, ref_map, None, [], _format_ref_summary(ref_map, "")
            name = Path(img_paths[cur_idx]).name
            updated_map = {k: list(v) for k, v in ref_map.items()}
            if updated_map.get(name):
                updated_map[name].pop()
                if not updated_map[name]:
                    updated_map.pop(name, None)
            vis = render_reference_canvas(raw_rgb, updated_map.get(name, []), colors, active_category=active_cat)
            return vis, updated_map, None, [], _format_ref_summary(updated_map, name)

        def on_clear_cur(raw_rgb, img_paths, cur_idx, ref_map, colors, active_cat):
            if not img_paths or raw_rgb is None:
                return raw_rgb, ref_map, None, [], _format_ref_summary(ref_map, "")
            name = Path(img_paths[cur_idx]).name
            updated_map = {k: list(v) for k, v in ref_map.items()}
            updated_map.pop(name, None)
            vis = render_reference_canvas(raw_rgb, [], colors, active_category=active_cat)
            return vis, updated_map, None, [], _format_ref_summary(updated_map, name)

        def on_clear_all(raw_rgb, img_paths, cur_idx, colors, active_cat):
            name = Path(img_paths[cur_idx]).name if img_paths else ""
            vis = render_reference_canvas(raw_rgb, [], colors, active_category=active_cat) if raw_rgb is not None else None
            return vis, {}, None, [], _format_ref_summary({}, name)

        def on_import_isat_cur(raw_rgb, img_paths, cur_idx, ref_map, cats, colors, active_cat):
            if not img_paths or raw_rgb is None:
                return raw_rgb, ref_map, cats, colors, gr.update(), gr.update(), None, [], "未加载图片目录。"
            img_path = Path(img_paths[cur_idx])
            json_path = img_path.with_suffix(".json")
            data = load_isat_json(json_path)
            if data is None or not data.get("objects"):
                return (
                    render_reference_canvas(raw_rgb, ref_map.get(img_path.name, []), colors, active_category=active_cat),
                    ref_map,
                    cats,
                    colors,
                    gr.update(),
                    gr.update(),
                    None,
                    [],
                    f"当前图同目录下未找到有效 ISAT 标注：`{json_path.name}`\n\n" + _format_ref_summary(ref_map, img_path.name),
                )

            updated_map = {k: list(v) for k, v in ref_map.items()}
            new_cats = list(cats)
            imported: List[PromptBox] = []
            for o in data.get("objects", []):
                c = str(o.get("category", "")).strip()
                bb = o.get("bbox")
                if not c or not bb or len(bb) != 4:
                    continue
                if c not in new_cats:
                    new_cats.append(c)
                imported.append(PromptBox(category=c, bbox=(float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))))

            if imported:
                updated_map[img_path.name] = imported
            new_colors = build_category_colors(new_cats, colors)
            vis = render_reference_canvas(raw_rgb, updated_map.get(img_path.name, []), new_colors, active_category=active_cat)
            msg = (
                f"已从 `{json_path.name}` 仅导入 **{len(imported)}** 个外接框作为单图框选提示。\n\n"
                + _format_ref_summary(updated_map, img_path.name)
            )
            return vis, updated_map, new_cats, new_colors, gr.update(choices=new_cats), gr.update(choices=new_cats), None, [], msg

        def on_preview_cutout(
            raw_rgb, img_paths, cur_idx, ref_map, colors, active_cat,
            preset, custom_id, hf_token, device, fp16, inp_size, ref_mode, poly_e, purify_flag,
        ):
            if raw_rgb is None or not img_paths:
                return raw_rgb, [], "请先加载图片目录并画框。"
            name = Path(img_paths[cur_idx]).name
            prompts = ref_map.get(name, [])
            if not prompts:
                return raw_rgb, [], "当前图还没有选框，请先点击两次画框。"
            model_target = custom_id.strip() if custom_id and custom_id.strip() else preset
            try:
                backbone = _get_backbone(model_target, device, fp16, hf_token or "")
                cfg = LabelerConfig(
                    input_size=int(inp_size),
                    refinement_mode=ref_mode,
                    polygon_epsilon=float(poly_e),
                    purify_reference_boxes=bool(purify_flag),
                )
                labeler = DINOAutoLabeler(backbone, cfg)
                bgr = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
                purified = labeler.preview_reference_purification(bgr, prompts)
                vis = render_reference_canvas(
                    raw_rgb, prompts=prompts, color_map=colors, purified_objects=purified, active_category=active_cat
                )
                return vis, purified, f"已完成框内精准抠图预览（提取 {len(purified)} 个多边形轮廓）。\n\n" + _format_ref_summary(ref_map, name)
            except Exception as exc:
                return raw_rgb, [], f"预览失败：`{exc}`"

        # ==================== Model Auth, Download & Startup Preload Handlers ====================
        def on_refresh_model_status(cur_preset: str):
            choices = build_model_ui_choices()
            val = cur_preset if cur_preset in MODEL_PRESETS else get_default_model()
            if val not in MODEL_PRESETS:
                val = "dinov2-small-reg"
            return gr.update(choices=choices, value=val), _render_model_status_md()

        def on_save_hf_config(token_val: str, endpoint_val: str, auto_preload_val: bool, cur_preset: str):
            notices: List[str] = []
            tok = (token_val or "").strip()
            pref_msg = set_runtime_preferences(endpoint_val or "", bool(auto_preload_val))
            notices.append(pref_msg)

            if tok:
                ok, msg = save_hf_token_permanently(tok, hf_endpoint=endpoint_val or None, verify=True)
                notices.insert(0, msg)
                new_tok_box = gr.update(
                    value="",
                    placeholder=f"已永久绑定 ({get_hf_auth_status()['masked_token']})，留空自动使用" if ok else "请重新粘贴有效的 hf_xxx Token",
                )
            else:
                new_tok_box = gr.update()

            choices = build_model_ui_choices()
            val = cur_preset if cur_preset in MODEL_PRESETS else "dinov2-small-reg"
            return gr.update(choices=choices, value=val), _render_model_status_md("\n\n".join(notices)), new_tok_box

        def on_clear_hf_config(cur_preset: str):
            msg = clear_saved_hf_token()
            choices = build_model_ui_choices()
            val = cur_preset if cur_preset in MODEL_PRESETS else "dinov2-small-reg"
            return (
                gr.update(choices=choices, value=val),
                _render_model_status_md(msg),
                gr.update(value="", placeholder="粘贴 hf_xxxxxxxxxxxxxxxxxxxx 后点击「保存授权（永久生效）」"),
            )

        def on_download_and_load_model(
            preset: str,
            custom_id: str,
            hf_token: str,
            device: str,
            fp16: bool,
            progress=gr.Progress(),
        ):
            target = custom_id.strip() if (custom_id and custom_id.strip()) else preset
            try:
                progress(0.10, desc=f"正在检查/下载模型 {target} ...")
                download_model_to_cache(target, hf_token=hf_token or None)
                progress(0.65, desc=f"正在将 {target} 加载到推理设备 ...")
                bb = _get_backbone(target, device, fp16, hf_token or "")
                progress(1.0, desc="模型加载完成！")
                choices = build_model_ui_choices()
                val = preset if preset in MODEL_PRESETS else "dinov2-small-reg"
                notice = f"✅ 模型 **`{target}`** 已下载并加载到 `{bb.device}`（FP16={bb.use_fp16}），后续离线秒开！"
                return gr.update(choices=choices, value=val), _render_model_status_md(notice), notice
            except Exception as exc:
                choices = build_model_ui_choices()
                val = preset if preset in MODEL_PRESETS else "dinov2-small-reg"
                err_txt = f"❌ {exc}"
                return gr.update(choices=choices, value=val), _render_model_status_md(err_txt), err_txt

        def on_set_default_startup_model(
            preset: str,
            custom_id: str,
            hf_token: str,
            device: str,
            fp16: bool,
            auto_preload_val: bool,
            progress=gr.Progress(),
        ):
            target = custom_id.strip() if (custom_id and custom_id.strip()) else preset
            _, saved_msg = set_default_model(target, auto_preload=bool(auto_preload_val))
            # Also immediately download & load into GPU so user can start right away
            try:
                progress(0.12, desc=f"正在下载并预加载默认模型 {target} ...")
                download_model_to_cache(target, hf_token=hf_token or None)
                progress(0.70, desc=f"正在将 {target} 加载到显卡 ...")
                bb = _get_backbone(target, device, fp16, hf_token or "")
                progress(1.0, desc="默认模型设置并加载完成！")
                notice = f"{saved_msg}\n\n🚀 当前也已将 `{target}` 加载到 `{bb.device}`，现在就能直接开始打标！"
            except Exception as exc:
                notice = f"{saved_msg}\n\n⚠️ 本次立即加载未完成（{exc}）。完成授权后下次启动会自动下载并加载。"

            choices = build_model_ui_choices()
            val = preset if preset in MODEL_PRESETS else "dinov2-small-reg"
            return gr.update(choices=choices, value=val), _render_model_status_md(notice), notice

        # ==================== Task Mode Switch Handler ====================
        def on_change_task_mode(tmode: str):
            if tmode == "detection":
                return (
                    gr.update(value=["yolo_det", "voc", "vis"]),
                    gr.update(value="raw_box"),
                    gr.update(value="guided"),
                )
            return (
                gr.update(value=["isat", "vis"]),
                gr.update(value="polygon"),
                gr.update(value="grabcut"),
            )

        # ==================== Batch Auto-Labeling Core Runner ====================
        def _execute_batch_labeling(
            dir_str: str,
            out_dir_str: str,
            in_place: bool,
            img_paths: List[str],
            ref_map: Dict[str, List[PromptBox]],
            cats: List[str],
            colors: Dict[str, str],
            tmode: str,
            preset: str,
            custom_id: str,
            hf_token: str,
            device: str,
            fp16: bool,
            ref_mode: str,
            exp_formats: List[str],
            inp_size: int,
            s_thresh: float,
            fg_min: float,
            m_thresh: float,
            m_area: int,
            max_inst: int,
            p_eps: float,
            merge_gap: int,
            purify_flag: bool,
            use_seq_mem: bool,
            sp_w: float,
            m_imgs: int,
            do_eval_gt: bool,
            sort_mode: str,
            edit_mode: str,
            qa_cat: str,
            locked_map: Optional[Dict[str, ImageAnnotation]],
            progress,
        ):
            active_refs = {k: v for k, v in ref_map.items() if v}
            if not img_paths or not dir_str:
                raise RuntimeError("请先加载有效的图片目录。")
            if not active_refs:
                raise RuntimeError("请至少在 1 张参考图上框选 1 个目标后再启动自动打标。")

            model_target = custom_id.strip() if custom_id and custom_id.strip() else preset
            progress(0.02, desc=f"正在加载 DINO 模型 {model_target} ...")
            backbone = _get_backbone(model_target, device, fp16, hf_token or "")

            cfg = LabelerConfig(
                task_mode=tmode or "segmentation",
                input_size=int(inp_size),
                refinement_mode=ref_mode,
                score_threshold=float(s_thresh),
                min_fg_sim=float(fg_min),
                mask_threshold=float(m_thresh),
                min_area=int(m_area),
                max_instances_per_class=int(max_inst),
                polygon_epsilon=float(p_eps),
                box_merge_gap=int(merge_gap),
                purify_reference_boxes=bool(purify_flag),
                sequential_memory=bool(use_seq_mem),
                spatial_prior_weight=float(sp_w),
            )
            labeler = DINOAutoLabeler(backbone, cfg)
            t_all0 = time.perf_counter()

            def _cb(done: int, total: int, ann: ImageAnnotation) -> None:
                if done == 1 or done % 4 == 0 or done == total:
                    progress(
                        0.05 + 0.85 * (done / float(max(total, 1))),
                        desc=f"自动打标中：{done}/{total} | {ann.image_name} | 目标={len(ann.objects)} | Conf={ann.min_confidence:.2f}",
                    )

            annotations = labeler.label_directory(
                image_dir=dir_str,
                reference_prompts_by_name=active_refs,
                max_images=int(m_imgs),
                progress_cb=_cb,
                locked_annotations_by_name=locked_map,
            )
            elapsed = time.perf_counter() - t_all0
            progress(0.92, desc="正在导出标注文件并生成质检报告...")

            src_dir = Path(dir_str)
            target_out = _resolve_output_dir(dir_str, out_dir_str, in_place)

            used_cats = list(cats)
            for c in labeler.categories:
                if c not in used_cats:
                    used_cats.append(c)
            for ann in annotations:
                for o in ann.objects:
                    if o.category not in used_cats:
                        used_cats.append(o.category)
            all_colors = build_category_colors(used_cats, colors)

            exported_notes = _export_full_batch(
                annotations, target_out, src_dir, in_place, exp_formats, used_cats, all_colors
            )

            eval_report = None
            if do_eval_gt and not in_place:
                eval_report = evaluate_against_isat_dir(annotations, src_dir)

            obj_counts: Dict[str, int] = {}
            empty_imgs = 0
            manual_cnt = 0
            for ann in annotations:
                if ann.is_manual:
                    manual_cnt += 1
                if not ann.objects:
                    empty_imgs += 1
                for o in ann.objects:
                    obj_counts[o.category] = obj_counts.get(o.category, 0) + 1

            auto_cnt = sum(1 for a in annotations if not a.is_reference and not a.is_manual)
            fps = auto_cnt / max(elapsed, 1e-3)
            mode_cn = "目标检测拉框" if cfg.task_mode == "detection" else "实例分割"
            summary_lines = [
                f"### ✅ {mode_cn}自动打标完成（共 **{len(annotations)}** 张 | 参考帧 {len(active_refs)} | 人工锁定 {manual_cnt} | 耗时 **{elapsed:.2f}s**，约 **{fps:.1f} img/s**）",
                f"- **检出统计**：" + (", ".join(f"`{k}`: **{v}**" for k, v in obj_counts.items()) or "无检出") + f" | 空图数：{empty_imgs}",
                "- **导出位置**：",
                *exported_notes,
            ]
            if eval_report is not None:
                summary_lines.append("")
                summary_lines.append(eval_report.to_markdown())

            chart_rgb = render_confidence_chart_rgb(
                annotations,
                per_image_miou=eval_report.per_image_miou if eval_report else None,
                threshold=cfg.score_threshold,
            )
            order = _compute_review_order(annotations, sort_mode)
            backup = {a.image_name: copy.deepcopy(a.objects) for a in annotations}
            pos, rev_img, rev_md, rev_sl, obj_dd, sel_o = _render_qa_view(
                annotations, order, 0, all_colors, 0 if (order and annotations[order[0]].objects) else None, [], edit_mode, qa_cat
            )
            gallery_items = _build_gallery_items(annotations, order, all_colors)
            log_text = (
                f"模式: {mode_cn} | 模型: {backbone.model_id} | 设备: {backbone.device} (FP16={backbone.use_fp16}) | 细化: {ref_mode}\n"
                f"参考帧({len(active_refs)}): {list(active_refs.keys())} | 保留人工锁定: {manual_cnt} 张\n"
                f"总图片数: {len(annotations)} | 总耗时: {elapsed:.2f}s | 输出目录: {target_out}"
            )
            progress(1.0, desc="全部完成！")
            return (
                annotations,
                backup,
                order,
                pos,
                [],
                sel_o,
                used_cats,
                all_colors,
                "\n".join(summary_lines),
                chart_rgb,
                rev_img,
                rev_md,
                rev_sl,
                obj_dd,
                gallery_items,
                log_text,
            )

        def on_run_autolabel(
            dir_str, out_dir_str, in_place, img_paths, ref_map, cats, colors,
            tmode, preset, custom_id, hf_token, device, fp16, ref_mode, exp_formats,
            inp_size, s_thresh, fg_min, m_thresh, m_area, max_inst, p_eps, merge_gap,
            purify_flag, use_seq_mem, sp_w, m_imgs, do_eval_gt, sort_mode, edit_mode, qa_cat,
            existing_anns,
            progress=gr.Progress(),
        ):
            # Preserve any previously manually corrected/locked images in this session
            locked = {a.image_name: a for a in (existing_anns or []) if a.is_manual}
            try:
                return _execute_batch_labeling(
                    dir_str, out_dir_str, in_place, img_paths, ref_map, cats, colors,
                    tmode, preset, custom_id, hf_token, device, fp16, ref_mode, exp_formats,
                    inp_size, s_thresh, fg_min, m_thresh, m_area, max_inst, p_eps, merge_gap,
                    purify_flag, use_seq_mem, sp_w, m_imgs, do_eval_gt, sort_mode, edit_mode, qa_cat,
                    locked_map=locked,
                    progress=progress,
                )
            except Exception as exc:
                return (
                    existing_anns or [],
                    {},
                    [],
                    0,
                    [],
                    None,
                    cats,
                    colors,
                    f"### 运行失败\n```\n{exc}\n```",
                    None,
                    None,
                    f"错误：`{exc}`",
                    gr.update(),
                    gr.update(),
                    [],
                    str(exc),
                )

        # ==================== QA Review & Direct Manual Re-Labeling / Supplementing Handlers ====================
        def on_load_existing_qa(dir_str, out_dir_str, in_place, img_paths, cats, colors, sort_mode, edit_mode, qa_cat, s_thresh):
            if not img_paths or not dir_str:
                return [], {}, [], 0, [], None, cats, colors, gr.update(), gr.update(), "请先加载图片目录。", None, None, "未加载目录。", gr.update(), gr.update(), [], "未加载目录。"
            src_dir = Path(dir_str)
            target_out = _resolve_output_dir(dir_str, out_dir_str, in_place)

            # Auto-discover existing annotations in priority order: ISAT -> YOLO-Det -> VOC XML -> source dir
            candidates: List[Tuple[str, Path]] = []
            if in_place:
                candidates = [("isat", src_dir), ("voc", src_dir), ("yolo_det", src_dir)]
            else:
                candidates = [
                    ("isat", target_out / "isat"),
                    ("yolo_det", target_out / "yolo_det"),
                    ("voc", target_out / "voc"),
                    ("isat", target_out),
                    ("isat", src_dir),
                    ("voc", src_dir),
                    ("yolo_det", src_dir),
                ]

            chosen_fmt: Optional[str] = None
            chosen_dir: Optional[Path] = None
            for fmt_tag, cd in candidates:
                if not cd.exists():
                    continue
                if fmt_tag == "isat" and any(cd.glob("*.json")):
                    chosen_fmt, chosen_dir = fmt_tag, cd
                    break
                if fmt_tag == "voc" and any(cd.glob("*.xml")):
                    chosen_fmt, chosen_dir = fmt_tag, cd
                    break
                if fmt_tag == "yolo_det" and any(p.name != "classes.txt" for p in cd.glob("*.txt")):
                    chosen_fmt, chosen_dir = fmt_tag, cd
                    break

            if chosen_dir is None or chosen_fmt is None:
                return [], {}, [], 0, [], None, cats, colors, gr.update(), gr.update(), f"在 `{target_out}` 和 `{src_dir}` 中未找到已有 ISAT / YOLO-Det / VOC 标注文件。", None, None, "未找到已有标注。", gr.update(), gr.update(), [], "未找到已有标注。"

            if chosen_fmt == "isat":
                anns, found_cats = _load_existing_isat_annotations(img_paths, chosen_dir)
                fmt_label = "ISAT"
            elif chosen_fmt == "voc":
                anns, found_cats = _load_existing_voc_annotations(img_paths, chosen_dir)
                fmt_label = "Pascal VOC XML"
            else:
                anns, found_cats = _load_existing_yolo_det_annotations(img_paths, chosen_dir, cats)
                fmt_label = "YOLO-Det"

            new_cats = list(cats)
            for c in found_cats:
                if c not in new_cats:
                    new_cats.append(c)
            new_colors = build_category_colors(new_cats, colors)
            backup = {a.image_name: copy.deepcopy(a.objects) for a in anns}
            order = _compute_review_order(anns, sort_mode)
            pos, vis, md, sl, dd, sel_o = _render_qa_view(
                anns, order, 0, new_colors, 0 if (order and anns[order[0]].objects) else None, [], edit_mode, qa_cat,
                status_banner=f"已从 `{chosen_dir}` 加载 **{len(anns)}** 张图的已有 **{fmt_label}** 标注，可直接人工重标/补标。",
            )
            chart = render_confidence_chart_rgb(anns, threshold=float(s_thresh))
            gallery = _build_gallery_items(anns, order, new_colors)
            summary = f"### 📂 已加载已有 **{fmt_label}** 标注进入质检补标台（来源：`{chosen_dir}`，共 **{len(anns)}** 张）"
            return (
                anns, backup, order, pos, [], sel_o, new_cats, new_colors,
                gr.update(choices=new_cats), gr.update(choices=new_cats),
                summary, chart, vis, md, sl, dd, gallery, f"已加载已有 {fmt_label} 标注目录: {chosen_dir} ({len(anns)} 张)",
            )

        def on_change_sort(sort_mode, anns, colors, edit_mode, qa_cat):
            order = _compute_review_order(anns, sort_mode)
            sel0 = 0 if (anns and order and anns[order[0]].objects) else None
            pos, vis, md, sl, dd, sel_o = _render_qa_view(anns, order, 0, colors, sel0, [], edit_mode, qa_cat)
            return order, pos, [], sel_o, vis, md, sl, dd

        def on_jump_review(target_pos, anns, order, colors, edit_mode, qa_cat):
            if not anns or not order:
                return 0, [], None, None, "暂无结果。", gr.update(), gr.update()
            tpos = max(0, min(int(target_pos), len(order) - 1))
            sel0 = 0 if anns[order[tpos]].objects else None
            pos, vis, md, sl, dd, sel_o = _render_qa_view(anns, order, tpos, colors, sel0, [], edit_mode, qa_cat)
            return pos, [], sel_o, vis, md, sl, dd

        def on_step_review(delta, cur_pos, anns, order, colors, edit_mode, qa_cat):
            return on_jump_review(int(cur_pos) + delta, anns, order, colors, edit_mode, qa_cat)

        def on_select_obj_dd(sel_val, anns, order, pos, colors, draft_pts, edit_mode, qa_cat):
            sel_idx = int(sel_val) if (sel_val is not None and sel_val != "") else None
            _, vis, md, sl, dd, sel_o = _render_qa_view(anns, order, pos, colors, sel_idx, draft_pts, edit_mode, qa_cat)
            return sel_o, vis, md

        def on_change_edit_mode(edit_mode, anns, order, pos, colors, sel_obj, qa_cat):
            # Clear unfinished draft points when switching drawing tool
            _, vis, md, _, _, _ = _render_qa_view(anns, order, pos, colors, sel_obj, [], edit_mode, qa_cat)
            return [], vis, md

        def on_click_review_canvas(
            anns, order, pos, colors, draft_pts, sel_obj, edit_mode, qa_cat,
            preset, custom_id, hf_token, device, fp16, inp_size, ref_mode, poly_e,
            evt: gr.SelectData,
        ):
            if not anns or not order or evt is None or evt.index is None:
                return anns, draft_pts, sel_obj, None, "请先加载标注结果。", gr.update()

            cx, cy = int(evt.index[0]), int(evt.index[1])
            ann = anns[order[pos]]
            pts = list(draft_pts or [])
            cat = (qa_cat or "object").strip()

            # Mode 1: View / click-to-select existing object
            if edit_mode == "view":
                hit = _hit_test_object(ann, cx, cy)
                _, vis, md, _, dd, sel_o = _render_qa_view(
                    anns, order, pos, colors, hit, [], edit_mode, cat,
                    status_banner=f"已选中目标 **#{hit + 1} `{ann.objects[hit].category}`**" if hit is not None else "点击处无目标。",
                )
                return anns, [], sel_o, vis, md, dd

            # Mode 2: Manual polygon vertex drawing
            if edit_mode == "polygon":
                pts.append((cx, cy))
                _, vis, md, _, dd, sel_o = _render_qa_view(anns, order, pos, colors, sel_obj, pts, edit_mode, cat)
                return anns, pts, sel_o, vis, md, dd

            # Mode 3, 4 & 5: 2-click box (raw rectangle / replace selected box / DINO cutout)
            if not pts:
                pts = [(cx, cy)]
                _, vis, md, _, dd, sel_o = _render_qa_view(anns, order, pos, colors, sel_obj, pts, edit_mode, cat)
                return anns, pts, sel_o, vis, md, dd

            p1, p2 = pts[0], (cx, cy)
            new_objs: List[LabeledObject] = []
            banner = ""
            replaced_idx: Optional[int] = None

            if edit_mode == "replace_box":
                keep_cat = (
                    ann.objects[sel_obj].category
                    if (sel_obj is not None and 0 <= sel_obj < len(ann.objects))
                    else cat
                )
                obj = _make_raw_box_object(p1, p2, keep_cat, ann.width, ann.height)
                if obj is None:
                    banner = "重拉矩形框太小（需 ≥ 3×3 px），请重新点击两点。"
                elif sel_obj is not None and 0 <= sel_obj < len(ann.objects):
                    ann.objects[sel_obj] = obj
                    _renumber_objects(ann.objects)
                    ann.is_manual = True
                    ann.manual_note = "manual-edited in DINO-Labeler"
                    ann.min_confidence = 1.0
                    ann.mean_confidence = 1.0
                    replaced_idx = sel_obj
                    banner = f"已重拉替换目标 **#{sel_obj + 1} `{keep_cat}`** 的矩形框（记得点击「💾 保存」同步导出）。"
                else:
                    new_objs = [obj]
                    banner = f"当前无选中目标，已直接新增矩形框 `{keep_cat}`（记得点击「💾 保存」同步导出）。"
            elif edit_mode == "raw_box":
                obj = _make_raw_box_object(p1, p2, cat, ann.width, ann.height)
                if obj is not None:
                    new_objs = [obj]
                    banner = f"已手动补标矩形框 `{cat}`（点击「💾 保存」同步写入文件）。"
                else:
                    banner = "矩形框太小（需 ≥ 3×3 px），请重新点击两点。"
            elif edit_mode == "dino_box":
                x1, y1 = float(min(p1[0], p2[0])), float(min(p1[1], p2[1]))
                x2, y2 = float(max(p1[0], p2[0])), float(max(p1[1], p2[1]))
                if (x2 - x1) < 4.0 or (y2 - y1) < 4.0:
                    banner = "选框太小（需 ≥ 4×4 px），请重新点击两点。"
                else:
                    try:
                        bgr = imread_unicode(ann.image_path)
                        model_target = custom_id.strip() if custom_id and custom_id.strip() else preset
                        backbone = _get_backbone(model_target, device, fp16, hf_token or "")
                        cfg = LabelerConfig(
                            input_size=int(inp_size),
                            refinement_mode=ref_mode,
                            polygon_epsilon=float(poly_e),
                            purify_reference_boxes=True,
                        )
                        labeler = DINOAutoLabeler(backbone, cfg)
                        existing_ps = [PromptBox(category=o.category, bbox=tuple(o.bbox), refine_box=False) for o in ann.objects]
                        new_objs = labeler.extract_box_objects(
                            bgr, PromptBox(category=cat, bbox=(x1, y1, x2, y2), refine_box=True), existing_prompts=existing_ps
                        )
                        banner = f"已通过 DINO 自动抠图补标 `{cat}`（提取 {len(new_objs)} 个多边形；记得点击「💾 保存」同步导出）。"
                    except Exception as exc:
                        banner = f"DINO 抠图补标失败：`{exc}`"

            if new_objs:
                ann.objects.extend(new_objs)
                _renumber_objects(ann.objects)
                ann.is_manual = True
                ann.manual_note = "manual-edited in DINO-Labeler"
                ann.min_confidence = 1.0
                ann.mean_confidence = 1.0
                sel_obj = len(ann.objects) - 1
            elif replaced_idx is not None:
                sel_obj = replaced_idx

            _, vis, md, _, dd, sel_o = _render_qa_view(
                anns, order, pos, colors, sel_obj, [], edit_mode, cat, status_banner=banner
            )
            return anns, [], sel_o, vis, md, dd

        def on_finish_polygon(anns, order, pos, colors, draft_pts, sel_obj, edit_mode, qa_cat):
            if not anns or not order:
                return anns, [], sel_obj, None, "暂无结果。", gr.update()
            ann = anns[order[pos]]
            cat = (qa_cat or "object").strip()
            if len(draft_pts or []) < 3:
                _, vis, md, _, dd, sel_o = _render_qa_view(
                    anns, order, pos, colors, sel_obj, draft_pts, edit_mode, cat,
                    status_banner="至少需要在画布上点击 **3 个顶点** 才能闭合多边形。",
                )
                return anns, draft_pts, sel_o, vis, md, dd

            obj = _make_manual_polygon_object(draft_pts, cat, ann.width, ann.height)
            if obj is None:
                _, vis, md, _, dd, sel_o = _render_qa_view(
                    anns, order, pos, colors, sel_obj, [], edit_mode, cat,
                    status_banner="多边形面积过小，已取消，请重新勾勒。",
                )
                return anns, [], sel_o, vis, md, dd

            ann.objects.append(obj)
            _renumber_objects(ann.objects)
            ann.is_manual = True
            ann.manual_note = "manual-edited in DINO-Labeler"
            ann.min_confidence = 1.0
            ann.mean_confidence = 1.0
            new_sel = len(ann.objects) - 1
            _, vis, md, _, dd, sel_o = _render_qa_view(
                anns, order, pos, colors, new_sel, [], edit_mode, cat,
                status_banner=f"已添加手绘多边形 **#{new_sel + 1} `{cat}`**（{len(obj.segmentation)} 顶点，面积 {obj.area:.0f}px²）。点击「💾 保存」同步写入文件。",
            )
            return anns, [], sel_o, vis, md, dd

        def on_undo_draft_pt(anns, order, pos, colors, draft_pts, sel_obj, edit_mode, qa_cat):
            pts = list(draft_pts or [])
            if pts:
                pts.pop()
            _, vis, md, _, dd, sel_o = _render_qa_view(anns, order, pos, colors, sel_obj, pts, edit_mode, qa_cat)
            return pts, vis, md

        def on_cancel_draft(anns, order, pos, colors, sel_obj, edit_mode, qa_cat):
            _, vis, md, _, dd, sel_o = _render_qa_view(
                anns, order, pos, colors, sel_obj, [], edit_mode, qa_cat, status_banner="已取消当前未完成的绘制。"
            )
            return [], vis, md

        def on_reclass_obj(anns, order, pos, colors, sel_obj, edit_mode, qa_cat):
            if not anns or not order or sel_obj is None:
                return anns, sel_obj, None, "请先选择要改类的目标。", gr.update()
            ann = anns[order[pos]]
            if 0 <= sel_obj < len(ann.objects):
                old_cat = ann.objects[sel_obj].category
                new_cat = (qa_cat or old_cat).strip()
                ann.objects[sel_obj].category = new_cat
                ann.objects[sel_obj].confidence = 1.0
                ann.is_manual = True
                ann.manual_note = "manual-edited in DINO-Labeler"
                ann.min_confidence = 1.0
                ann.mean_confidence = 1.0
                banner = f"已将目标 **#{sel_obj + 1}** 类别由 `{old_cat}` 修改为 `{new_cat}`（记得点击「💾 保存」同步导出）。"
            else:
                banner = "目标索引无效。"
            _, vis, md, _, dd, sel_o = _render_qa_view(
                anns, order, pos, colors, sel_obj, [], edit_mode, qa_cat, status_banner=banner
            )
            return anns, sel_o, vis, md, dd

        def on_delete_obj(anns, order, pos, colors, sel_obj, edit_mode, qa_cat):
            if not anns or not order or sel_obj is None:
                return anns, sel_obj, None, "请先选择要删除的目标。", gr.update()
            ann = anns[order[pos]]
            if 0 <= sel_obj < len(ann.objects):
                removed = ann.objects.pop(sel_obj)
                _renumber_objects(ann.objects)
                ann.is_manual = True
                ann.manual_note = "manual-edited in DINO-Labeler"
                ann.min_confidence = 1.0
                ann.mean_confidence = 1.0
                new_sel = min(sel_obj, len(ann.objects) - 1) if ann.objects else None
                banner = f"已删除误检/冗余目标 `{removed.category}`（剩余 {len(ann.objects)} 个目标；记得点击「💾 保存」）。"
            else:
                new_sel = None
                banner = "目标索引无效。"
            _, vis, md, _, dd, sel_o = _render_qa_view(
                anns, order, pos, colors, new_sel, [], edit_mode, qa_cat, status_banner=banner
            )
            return anns, sel_o, vis, md, dd

        def on_clear_img_objs(anns, order, pos, colors, edit_mode, qa_cat):
            if not anns or not order:
                return anns, [], None, None, "暂无结果。", gr.update()
            ann = anns[order[pos]]
            ann.objects = []
            ann.is_manual = True
            ann.manual_note = "manual-edited in DINO-Labeler"
            ann.min_confidence = 1.0
            ann.mean_confidence = 1.0
            _, vis, md, _, dd, sel_o = _render_qa_view(
                anns, order, pos, colors, None, [], edit_mode, qa_cat,
                status_banner="已清空本图所有标注，现在可直接在画布上人工重标（手绘多边形或画框自动抠图）。",
            )
            return anns, [], sel_o, vis, md, dd

        def on_revert_auto(anns, backup, order, pos, colors, edit_mode, qa_cat):
            if not anns or not order:
                return anns, [], None, None, "暂无结果。", gr.update()
            ann = anns[order[pos]]
            if ann.image_name in (backup or {}):
                ann.objects = copy.deepcopy(backup[ann.image_name])
                ann.is_manual = False
                ann.manual_note = ""
                ann.min_confidence = min((o.confidence for o in ann.objects), default=0.0) if not ann.is_reference else 1.0
                ann.mean_confidence = (sum(o.confidence for o in ann.objects) / len(ann.objects)) if ann.objects else 0.0
                banner = "已还原为本图最初的自动打标结果。"
            else:
                banner = "没有可还原的初始备份。"
            sel0 = 0 if ann.objects else None
            _, vis, md, _, dd, sel_o = _render_qa_view(
                anns, order, pos, colors, sel0, [], edit_mode, qa_cat, status_banner=banner
            )
            return anns, [], sel_o, vis, md, dd

        def _save_current_and_maybe_advance(
            anns, order, pos, dir_str, out_dir_str, in_place, exp_formats, cats, colors,
            sort_mode, edit_mode, qa_cat, s_thresh, do_eval_gt, advance: bool, verified_only: bool,
        ):
            if not anns or not order:
                return anns, order, pos, [], None, None, "暂无结果可保存。", gr.update(), gr.update(), None, "未保存。"

            ann = anns[order[pos]]
            ann.is_manual = True
            ann.manual_note = "manual-verified in DINO-Labeler" if verified_only else "manual-edited in DINO-Labeler"
            ann.min_confidence = 1.0
            ann.mean_confidence = 1.0
            _renumber_objects(ann.objects)

            src_dir = Path(dir_str)
            target_out = _resolve_output_dir(dir_str, out_dir_str, in_place)
            bgr = imread_unicode(ann.image_path)
            ov = render_annotation_overlay_bgr(bgr, ann, color_map=colors) if bgr is not None else None
            written = sync_single_image_exports(
                annotation=ann,
                all_annotations=anns,
                target_out=target_out,
                src_dir=src_dir,
                in_place=in_place,
                export_formats=exp_formats,
                categories=cats,
                color_map=colors,
                vis_overlay_bgr=ov,
            )

            eval_report = evaluate_against_isat_dir(anns, src_dir) if (do_eval_gt and not in_place) else None
            chart = render_confidence_chart_rgb(
                anns,
                per_image_miou=eval_report.per_image_miou if eval_report else None,
                threshold=float(s_thresh),
            )

            saved_name = ann.image_name
            new_order = _compute_review_order(anns, sort_mode)
            if advance:
                if sort_mode == "low_conf":
                    # After locking current image it moves to the end, so index 0 is now the next unverified lowest-conf image!
                    next_pos = 0
                else:
                    next_pos = min(pos + 1, len(new_order) - 1)
            else:
                # Stay on the exact same image even if sort order changed
                next_pos = next((i for i, ai in enumerate(new_order) if anns[ai].image_name == saved_name), pos)

            next_sel = 0 if anns[new_order[next_pos]].objects else None
            action_txt = "确认锁定" if verified_only else "人工修改已保存"
            banner = f"✅ `{saved_name}` {action_txt}并已同步写入导出文件" + ("，已自动切换至下一张待核查图。" if advance else "。")
            new_pos, vis, md, sl, dd, sel_o = _render_qa_view(
                anns, new_order, next_pos, colors, next_sel, [], edit_mode, qa_cat, status_banner=banner
            )
            log_msg = f"[{time.strftime('%H:%M:%S')}] 已同步保存 {saved_name} (objs={len(ann.objects)}):\n" + "\n".join("  " + w for w in written)
            return anns, new_order, new_pos, [], sel_o, vis, md, sl, dd, chart, log_msg

        def on_save_cur(
            anns, order, pos, dir_str, out_dir_str, in_place, exp_formats, cats, colors,
            sort_mode, edit_mode, qa_cat, s_thresh, do_eval_gt,
        ):
            return _save_current_and_maybe_advance(
                anns, order, pos, dir_str, out_dir_str, in_place, exp_formats, cats, colors,
                sort_mode, edit_mode, qa_cat, s_thresh, do_eval_gt, advance=False, verified_only=False,
            )

        def on_save_next(
            anns, order, pos, dir_str, out_dir_str, in_place, exp_formats, cats, colors,
            sort_mode, edit_mode, qa_cat, s_thresh, do_eval_gt,
        ):
            return _save_current_and_maybe_advance(
                anns, order, pos, dir_str, out_dir_str, in_place, exp_formats, cats, colors,
                sort_mode, edit_mode, qa_cat, s_thresh, do_eval_gt, advance=True, verified_only=False,
            )

        def on_confirm_ok(
            anns, order, pos, dir_str, out_dir_str, in_place, exp_formats, cats, colors,
            sort_mode, edit_mode, qa_cat, s_thresh, do_eval_gt,
        ):
            return _save_current_and_maybe_advance(
                anns, order, pos, dir_str, out_dir_str, in_place, exp_formats, cats, colors,
                sort_mode, edit_mode, qa_cat, s_thresh, do_eval_gt, advance=True, verified_only=True,
            )

        def on_reprop_with_manual(
            anns, order, pos, ref_map, dir_str, out_dir_str, in_place, img_paths, cats, colors,
            tmode, preset, custom_id, hf_token, device, fp16, ref_mode, exp_formats,
            inp_size, s_thresh, fg_min, m_thresh, m_area, max_inst, p_eps, merge_gap,
            purify_flag, use_seq_mem, sp_w, m_imgs, do_eval_gt, sort_mode, edit_mode, qa_cat,
            cur_ref_idx,
            progress=gr.Progress(),
        ):
            if not anns or not order:
                return (
                    anns, {}, order, pos, [], None, ref_map, cats, colors,
                    "请先运行自动打标或加载已有标注。", None, None, "无数据。", gr.update(), gr.update(), [], _format_ref_summary(ref_map, ""), "无数据。",
                )

            cur_ann = anns[order[pos]]
            exact_prompts = _annotation_to_exact_prompts(cur_ann)
            if not exact_prompts:
                return (
                    anns, {}, order, pos, [], None, ref_map, cats, colors,
                    f"### 提示\n当前图 `{cur_ann.image_name}` 中没有任何有效目标，无法作为参考帧加入特征库。请先在画布上补标至少 1 个目标。",
                    None, None, "当前图无目标，未重新传播。", gr.update(), gr.update(), [], _format_ref_summary(ref_map, Path(img_paths[cur_ref_idx]).name if img_paths else ""), "当前图无目标。",
                )

            # Mark current image as manual + reference and inject ALL manual images into locked_map
            cur_ann.is_manual = True
            cur_ann.is_reference = True
            cur_ann.manual_note = "manual-edited reference in DINO-Labeler"
            cur_ann.min_confidence = 1.0
            cur_ann.mean_confidence = 1.0

            updated_ref_map = {k: list(v) for k, v in (ref_map or {}).items()}
            updated_ref_map[cur_ann.image_name] = exact_prompts
            locked_map = {a.image_name: a for a in anns if a.is_manual}

            try:
                res = _execute_batch_labeling(
                    dir_str, out_dir_str, in_place, img_paths, updated_ref_map, cats, colors,
                    tmode, preset, custom_id, hf_token, device, fp16, ref_mode, exp_formats,
                    inp_size, s_thresh, fg_min, m_thresh, m_area, max_inst, p_eps, merge_gap,
                    purify_flag, use_seq_mem, sp_w, m_imgs, do_eval_gt, sort_mode, edit_mode, qa_cat,
                    locked_map=locked_map,
                    progress=progress,
                )
                cur_ref_name = Path(img_paths[cur_ref_idx]).name if img_paths else ""
                return (
                    res[0], res[1], res[2], res[3], res[4], res[5],
                    updated_ref_map,
                    res[6], res[7],
                    res[8], res[9], res[10], res[11], res[12], res[13], res[14],
                    _format_ref_summary(updated_ref_map, cur_ref_name),
                    res[15],
                )
            except Exception as exc:
                cur_ref_name = Path(img_paths[cur_ref_idx]).name if img_paths else ""
                return (
                    anns, {}, order, pos, [], None, updated_ref_map, cats, colors,
                    f"### 重新传播失败\n```\n{exc}\n```",
                    None, None, f"失败：`{exc}`", gr.update(), gr.update(), [], _format_ref_summary(updated_ref_map, cur_ref_name), str(exc),
                )

        # ==================== Wire Events ====================
        btn_load_dir.click(
            fn=on_load_dir,
            inputs=[dir_input],
            outputs=[
                image_paths_state, categories_state, color_map_state, ref_prompts_state,
                current_idx_state, current_rgb_state, ref_canvas, pending_pt_state, purified_preview_state,
                img_idx_slider, cat_dropdown, qa_cat_dropdown, out_dir_input, dir_status_md, ref_summary_md,
            ],
        )

        img_idx_slider.release(
            fn=on_jump_image,
            inputs=[img_idx_slider, image_paths_state, ref_prompts_state, color_map_state, cat_dropdown],
            outputs=[current_idx_state, current_rgb_state, ref_canvas, pending_pt_state, purified_preview_state, img_idx_slider, ref_summary_md],
        )
        btn_prev_img.click(
            fn=lambda idx, paths, rmap, cols, cat: on_step_image(-1, idx, paths, rmap, cols, cat),
            inputs=[current_idx_state, image_paths_state, ref_prompts_state, color_map_state, cat_dropdown],
            outputs=[current_idx_state, current_rgb_state, ref_canvas, pending_pt_state, purified_preview_state, img_idx_slider, ref_summary_md],
        )
        btn_next_img.click(
            fn=lambda idx, paths, rmap, cols, cat: on_step_image(1, idx, paths, rmap, cols, cat),
            inputs=[current_idx_state, image_paths_state, ref_prompts_state, color_map_state, cat_dropdown],
            outputs=[current_idx_state, current_rgb_state, ref_canvas, pending_pt_state, purified_preview_state, img_idx_slider, ref_summary_md],
        )

        btn_add_cat.click(
            fn=on_add_category,
            inputs=[new_cat_input, categories_state, color_map_state],
            outputs=[categories_state, color_map_state, cat_dropdown, qa_cat_dropdown, new_cat_input],
        )

        ref_canvas.select(
            fn=on_click_ref_canvas,
            inputs=[current_rgb_state, image_paths_state, current_idx_state, ref_prompts_state, color_map_state, pending_pt_state, cat_dropdown],
            outputs=[ref_canvas, ref_prompts_state, pending_pt_state, purified_preview_state, ref_summary_md],
        )
        btn_undo_box.click(
            fn=on_undo_box,
            inputs=[current_rgb_state, image_paths_state, current_idx_state, ref_prompts_state, color_map_state, cat_dropdown],
            outputs=[ref_canvas, ref_prompts_state, pending_pt_state, purified_preview_state, ref_summary_md],
        )
        btn_clear_cur.click(
            fn=on_clear_cur,
            inputs=[current_rgb_state, image_paths_state, current_idx_state, ref_prompts_state, color_map_state, cat_dropdown],
            outputs=[ref_canvas, ref_prompts_state, pending_pt_state, purified_preview_state, ref_summary_md],
        )
        btn_clear_all.click(
            fn=on_clear_all,
            inputs=[current_rgb_state, image_paths_state, current_idx_state, color_map_state, cat_dropdown],
            outputs=[ref_canvas, ref_prompts_state, pending_pt_state, purified_preview_state, ref_summary_md],
        )
        btn_import_isat.click(
            fn=on_import_isat_cur,
            inputs=[current_rgb_state, image_paths_state, current_idx_state, ref_prompts_state, categories_state, color_map_state, cat_dropdown],
            outputs=[ref_canvas, ref_prompts_state, categories_state, color_map_state, cat_dropdown, qa_cat_dropdown, pending_pt_state, purified_preview_state, ref_summary_md],
        )
        btn_preview_cutout.click(
            fn=on_preview_cutout,
            inputs=[
                current_rgb_state, image_paths_state, current_idx_state, ref_prompts_state, color_map_state, cat_dropdown,
                model_preset, custom_model_id, hf_token_input, device_choice, use_fp16, input_size, refinement_mode, poly_eps, purify_ref,
            ],
            outputs=[ref_canvas, purified_preview_state, ref_summary_md],
        )

        # Model Auth, Cache & Startup Default Events
        demo.load(
            fn=on_refresh_model_status,
            inputs=[model_preset],
            outputs=[model_preset, model_status_md],
        )
        btn_refresh_model_status.click(
            fn=on_refresh_model_status,
            inputs=[model_preset],
            outputs=[model_preset, model_status_md],
        )
        btn_save_hf_token.click(
            fn=on_save_hf_config,
            inputs=[hf_token_input, hf_endpoint_input, auto_preload_chk, model_preset],
            outputs=[model_preset, model_status_md, hf_token_input],
        )
        btn_clear_hf_token.click(
            fn=on_clear_hf_config,
            inputs=[model_preset],
            outputs=[model_preset, model_status_md, hf_token_input],
        )
        btn_download_load.click(
            fn=on_download_and_load_model,
            inputs=[model_preset, custom_model_id, hf_token_input, device_choice, use_fp16],
            outputs=[model_preset, model_status_md, run_log_box],
        )
        btn_set_default_model.click(
            fn=on_set_default_startup_model,
            inputs=[model_preset, custom_model_id, hf_token_input, device_choice, use_fp16, auto_preload_chk],
            outputs=[model_preset, model_status_md, run_log_box],
        )

        task_mode.input(
            fn=on_change_task_mode,
            inputs=[task_mode],
            outputs=[export_formats, qa_edit_mode, refinement_mode],
        )

        btn_run_all.click(
            fn=on_run_autolabel,
            inputs=[
                dir_input, out_dir_input, write_in_place, image_paths_state, ref_prompts_state, categories_state, color_map_state,
                task_mode, model_preset, custom_model_id, hf_token_input, device_choice, use_fp16, refinement_mode, export_formats,
                input_size, score_thresh, min_fg_sim, mask_thresh, min_area, max_instances, poly_eps, box_merge_gap,
                purify_ref, seq_memory, spatial_weight, max_images, auto_eval_gt, review_sort, qa_edit_mode, qa_cat_dropdown,
                annotations_state,
            ],
            outputs=[
                annotations_state, orig_backup_state, review_order_state, review_pos_state, review_draft_pts_state, review_sel_obj_state,
                categories_state, color_map_state, run_summary_md, telemetry_chart, review_image, review_detail_md,
                review_slider, qa_obj_dropdown, review_gallery, run_log_box,
            ],
        )

        # QA Review & Manual Editor Events
        btn_load_existing_qa.click(
            fn=on_load_existing_qa,
            inputs=[dir_input, out_dir_input, write_in_place, image_paths_state, categories_state, color_map_state, review_sort, qa_edit_mode, qa_cat_dropdown, score_thresh],
            outputs=[
                annotations_state, orig_backup_state, review_order_state, review_pos_state, review_draft_pts_state, review_sel_obj_state,
                categories_state, color_map_state, cat_dropdown, qa_cat_dropdown,
                run_summary_md, telemetry_chart, review_image, review_detail_md, review_slider, qa_obj_dropdown, review_gallery, run_log_box,
            ],
        )
        review_sort.input(
            fn=on_change_sort,
            inputs=[review_sort, annotations_state, color_map_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[review_order_state, review_pos_state, review_draft_pts_state, review_sel_obj_state, review_image, review_detail_md, review_slider, qa_obj_dropdown],
        )
        review_slider.release(
            fn=on_jump_review,
            inputs=[review_slider, annotations_state, review_order_state, color_map_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[review_pos_state, review_draft_pts_state, review_sel_obj_state, review_image, review_detail_md, review_slider, qa_obj_dropdown],
        )
        btn_rev_prev.click(
            fn=lambda p, anns, ord_, cols, em, cat: on_step_review(-1, p, anns, ord_, cols, em, cat),
            inputs=[review_pos_state, annotations_state, review_order_state, color_map_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[review_pos_state, review_draft_pts_state, review_sel_obj_state, review_image, review_detail_md, review_slider, qa_obj_dropdown],
        )
        btn_rev_next.click(
            fn=lambda p, anns, ord_, cols, em, cat: on_step_review(1, p, anns, ord_, cols, em, cat),
            inputs=[review_pos_state, annotations_state, review_order_state, color_map_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[review_pos_state, review_draft_pts_state, review_sel_obj_state, review_image, review_detail_md, review_slider, qa_obj_dropdown],
        )

        qa_obj_dropdown.input(
            fn=on_select_obj_dd,
            inputs=[qa_obj_dropdown, annotations_state, review_order_state, review_pos_state, color_map_state, review_draft_pts_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[review_sel_obj_state, review_image, review_detail_md],
        )
        qa_edit_mode.input(
            fn=on_change_edit_mode,
            inputs=[qa_edit_mode, annotations_state, review_order_state, review_pos_state, color_map_state, review_sel_obj_state, qa_cat_dropdown],
            outputs=[review_draft_pts_state, review_image, review_detail_md],
        )
        review_image.select(
            fn=on_click_review_canvas,
            inputs=[
                annotations_state, review_order_state, review_pos_state, color_map_state, review_draft_pts_state, review_sel_obj_state,
                qa_edit_mode, qa_cat_dropdown, model_preset, custom_model_id, hf_token_input, device_choice, use_fp16, input_size, refinement_mode, poly_eps,
            ],
            outputs=[annotations_state, review_draft_pts_state, review_sel_obj_state, review_image, review_detail_md, qa_obj_dropdown],
        )
        btn_finish_poly.click(
            fn=on_finish_polygon,
            inputs=[annotations_state, review_order_state, review_pos_state, color_map_state, review_draft_pts_state, review_sel_obj_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[annotations_state, review_draft_pts_state, review_sel_obj_state, review_image, review_detail_md, qa_obj_dropdown],
        )
        btn_undo_pt.click(
            fn=on_undo_draft_pt,
            inputs=[annotations_state, review_order_state, review_pos_state, color_map_state, review_draft_pts_state, review_sel_obj_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[review_draft_pts_state, review_image, review_detail_md],
        )
        btn_cancel_draw.click(
            fn=on_cancel_draft,
            inputs=[annotations_state, review_order_state, review_pos_state, color_map_state, review_sel_obj_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[review_draft_pts_state, review_image, review_detail_md],
        )
        btn_reclass_obj.click(
            fn=on_reclass_obj,
            inputs=[annotations_state, review_order_state, review_pos_state, color_map_state, review_sel_obj_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[annotations_state, review_sel_obj_state, review_image, review_detail_md, qa_obj_dropdown],
        )
        btn_delete_obj.click(
            fn=on_delete_obj,
            inputs=[annotations_state, review_order_state, review_pos_state, color_map_state, review_sel_obj_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[annotations_state, review_sel_obj_state, review_image, review_detail_md, qa_obj_dropdown],
        )
        btn_clear_img_objs.click(
            fn=on_clear_img_objs,
            inputs=[annotations_state, review_order_state, review_pos_state, color_map_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[annotations_state, review_draft_pts_state, review_sel_obj_state, review_image, review_detail_md, qa_obj_dropdown],
        )
        btn_revert_auto.click(
            fn=on_revert_auto,
            inputs=[annotations_state, orig_backup_state, review_order_state, review_pos_state, color_map_state, qa_edit_mode, qa_cat_dropdown],
            outputs=[annotations_state, review_draft_pts_state, review_sel_obj_state, review_image, review_detail_md, qa_obj_dropdown],
        )

        save_inputs = [
            annotations_state, review_order_state, review_pos_state, dir_input, out_dir_input, write_in_place,
            export_formats, categories_state, color_map_state, review_sort, qa_edit_mode, qa_cat_dropdown, score_thresh, auto_eval_gt,
        ]
        save_outputs = [
            annotations_state, review_order_state, review_pos_state, review_draft_pts_state, review_sel_obj_state,
            review_image, review_detail_md, review_slider, qa_obj_dropdown, telemetry_chart, run_log_box,
        ]
        btn_save_cur.click(fn=on_save_cur, inputs=save_inputs, outputs=save_outputs)
        btn_save_next.click(fn=on_save_next, inputs=save_inputs, outputs=save_outputs)
        btn_confirm_ok.click(fn=on_confirm_ok, inputs=save_inputs, outputs=save_outputs)

        btn_reprop_with_manual.click(
            fn=on_reprop_with_manual,
            inputs=[
                annotations_state, review_order_state, review_pos_state, ref_prompts_state,
                dir_input, out_dir_input, write_in_place, image_paths_state, categories_state, color_map_state,
                task_mode, model_preset, custom_model_id, hf_token_input, device_choice, use_fp16, refinement_mode, export_formats,
                input_size, score_thresh, min_fg_sim, mask_thresh, min_area, max_instances, poly_eps, box_merge_gap,
                purify_ref, seq_memory, spatial_weight, max_images, auto_eval_gt, review_sort, qa_edit_mode, qa_cat_dropdown,
                current_idx_state,
            ],
            outputs=[
                annotations_state, orig_backup_state, review_order_state, review_pos_state, review_draft_pts_state, review_sel_obj_state,
                ref_prompts_state, categories_state, color_map_state,
                run_summary_md, telemetry_chart, review_image, review_detail_md, review_slider, qa_obj_dropdown, review_gallery,
                ref_summary_md, run_log_box,
            ],
        )

    return demo


if __name__ == "__main__":
    start_startup_preload()
    app = build_app()
    port = _pick_available_port(7862)
    print(f"[Web] DINO-Labeler 自动打标与人机协同补标工作台已启动: http://127.0.0.1:{port}")
    app.launch(server_name="127.0.0.1", server_port=port if port > 0 else None, inbrowser=True)
