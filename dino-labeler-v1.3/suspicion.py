"""Heuristic suspicion hints for the human review queue (deterministic, no model calls)."""
from __future__ import annotations

import math
from statistics import median
from typing import Dict, List, Mapping, Sequence

LOW_CONF_THRESHOLD = 0.55
REFINE_MIN_IOU = 0.70
WIDTH_MIN_SAMPLES = 4
WIDTH_HIGH_RATIO = 1.75
WIDTH_LOW_RATIO = 0.55
WIDTH_MIN_NORM_DIFF = 0.012
WIDTH_MAD_MULT = 3.0
JUMP_MIN_FRAME_FRAC = 0.12
JUMP_SIZE_RATIO = 2.2
JUMP_SIZE_MIN_DIFF = 20.0
JUMP_MIN_DIST = 24.0

FLAG_ORDER = ("empty", "low", "refine", "missing", "jump", "width")
FLAG_LABELS = {
    "empty": "空结果",
    "low": "低置信度",
    "refine": "细化分歧",
    "missing": "相邻帧目标消失",
    "jump": "边界突变",
    "width": "同类宽度异常",
}
FLAG_WEIGHTS = {"empty": 5, "low": 3, "refine": 3, "missing": 2, "jump": 3, "width": 2}


def _bbox_size(obj):
    try:
        x1, y1, x2, y2 = [float(v) for v in obj["bbox"]]
    except (KeyError, TypeError, ValueError):
        return 0.0, 0.0
    return max(0.0, x2 - x1), max(0.0, y2 - y1)


def _center(obj):
    x1, y1, x2, y2 = [float(v) for v in obj["bbox"]]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def analyze_suspicions(
    names: Sequence[str],
    docs: Mapping[str, dict],
    stale: Sequence[str] = (),
) -> Dict[str, dict]:
    """Return flagged frames only: {name: {flags, labels, details, score}}.

    Only pending frames (auto / imported / draft) are flagged. Confirmed and reference
    frames stay unflagged but still contribute width baselines and adjacent-frame context.
    """
    stale = set(stale or ())
    order: List[str] = []
    eff: Dict[str, list] = {}
    frame_size: Dict[str, tuple] = {}
    pending = set()
    fresh = set()

    for name in names:
        if name in stale:
            continue
        doc = docs.get(name) or {}
        draft = doc.get("draft")
        state = doc.get("state", "new")
        eff[name] = draft if draft is not None else (doc.get("objects") or [])
        frame_size[name] = (float(doc.get("width") or 0), float(doc.get("height") or 0))
        if state == "new" and draft is None:
            continue
        order.append(name)
        if draft is not None or state in ("auto", "imported"):
            pending.add(name)
        if draft is None and state in ("auto", "imported"):
            fresh.add(name)

    hits: Dict[str, dict] = {}

    def add(name, kind, detail):
        if name not in pending:
            return
        rec = hits.setdefault(name, {"flags": set(), "details": []})
        rec["flags"].add(kind)
        if detail not in rec["details"]:
            rec["details"].append(detail)

    # Empty results, low confidence and refinement disagreement only apply to untouched model output.
    for name in order:
        if name not in fresh:
            continue
        doc = docs.get(name) or {}
        state = doc.get("state", "auto")
        objs = eff[name]
        if not objs:
            add(name, "empty", "自动标注结果为空" if state == "auto" else "导入结果为空")
        if state != "auto":
            continue
        confs = [float(o["confidence"]) for o in objs if o.get("confidence") is not None]
        if doc.get("score") is not None:
            confs.append(float(doc["score"]))
        if confs:
            low = min(confs)
            if low < LOW_CONF_THRESHOLD:
                add(name, "low", f"最低置信度 {low:.2f}（阈值 {LOW_CONF_THRESHOLD:.2f}）")
        iou = doc.get("refine_iou")
        if iou is not None:
            try:
                iou = float(iou)
            except (TypeError, ValueError):
                iou = None
            if iou is not None and math.isfinite(iou) and iou < REFINE_MIN_IOU:
                add(name, "refine", f"细化前后掩码 IoU {iou:.2f}（低于 {REFINE_MIN_IOU:.2f}）")

    # Same-category width outliers, normalized by image width so mixed resolutions stay comparable.
    samples: Dict[str, list] = {}
    for name in order:
        fw, _ = frame_size[name]
        if fw <= 0:
            continue
        for obj in eff[name]:
            w, _h = _bbox_size(obj)
            if w <= 4:
                continue
            samples.setdefault(obj["category"], []).append((name, w / fw))
    width_stats = {}
    for cat, vals in samples.items():
        if len(vals) < WIDTH_MIN_SAMPLES or len({n for n, _ in vals}) < 2:
            continue
        xs = [v for _, v in vals]
        med = median(xs)
        if med <= 0:
            continue
        mad = median([abs(x - med) for x in xs])
        width_stats[cat] = (med, 1.4826 * mad, len(vals))
    for name in order:
        if name not in pending:
            continue
        fw = frame_size[name][0]
        if fw <= 0:
            continue
        for obj in eff[name]:
            cat = obj["category"]
            stat = width_stats.get(cat)
            if not stat:
                continue
            med, sigma, count = stat
            w_px, _h = _bbox_size(obj)
            w = w_px / fw
            tol = max(WIDTH_MIN_NORM_DIFF, WIDTH_MAD_MULT * sigma)
            high = w > med * WIDTH_HIGH_RATIO and (w - med) > tol
            low = w < med * WIDTH_LOW_RATIO and (med - w) > tol
            if high or low:
                add(
                    name,
                    "width",
                    f"{cat} 宽度 {w_px:.0f}px，偏离同类中位 {med * fw:.0f}px（{count} 个样本）",
                )

    # Adjacent processed frames: center/size jumps and disappearing objects of a class.
    for prev_name, name in zip(order, order[1:]):
        if name not in pending:
            continue
        prev_objs = eff[prev_name]
        cur_objs = eff[name]
        if not prev_objs:
            continue
        fw, fh = frame_size[name]
        pfw, pfh = frame_size[prev_name]
        if fw <= 0 or fh <= 0:
            continue
        if pfw <= 0 or pfh <= 0:
            pfw, pfh = fw, fh
        prev_by_cat: Dict[str, list] = {}
        cur_by_cat: Dict[str, list] = {}
        for obj in prev_objs:
            prev_by_cat.setdefault(obj["category"], []).append(obj)
        for obj in cur_objs:
            cur_by_cat.setdefault(obj["category"], []).append(obj)

        for cat in sorted(set(prev_by_cat) | set(cur_by_cat)):
            ps = prev_by_cat.get(cat, [])
            cs = cur_by_cat.get(cat, [])
            if not ps:
                continue
            if not cs:
                add(name, "missing", f"{cat}：上一帧有 {len(ps)} 个，本帧消失")
                continue
            pn = [(cx / pfw, cy / pfh) for cx, cy in (_center(o) for o in ps)]
            cn = [(cx / fw, cy / fh) for cx, cy in (_center(o) for o in cs)]
            dists = []
            for ci, (cx, cy) in enumerate(cn):
                for pi, (px, py) in enumerate(pn):
                    d = math.hypot((cx - px) * fw, (cy - py) * fh)
                    dists.append((d, ci, pi))
            dists.sort(key=lambda t: t[0])
            used_cur, used_prev, matched = set(), set(), []
            for d, ci, pi in dists:
                if ci in used_cur or pi in used_prev:
                    continue
                used_cur.add(ci)
                used_prev.add(pi)
                matched.append((ci, pi, d))
            if len(ps) - len(used_prev) > 0:
                add(name, "missing", f"{cat}：上一帧 {len(ps)} 个，本帧 {len(cs)} 个（有目标消失）")
            for ci, pi, dist in matched:
                cur_obj, prev_obj = cs[ci], ps[pi]
                cw, ch = _bbox_size(cur_obj)
                pw, ph = _bbox_size(prev_obj)
                jump_limit = max(JUMP_MIN_FRAME_FRAC * max(fw, fh), 2.0 * max(cw, pw), JUMP_MIN_DIST)
                if dist > jump_limit:
                    add(name, "jump", f"{cat} 相对上一帧中心偏移 {dist:.0f}px")
                if cw > 0 and ch > 0 and pw > 0 and ph > 0:
                    ratio = max(cw / pw, pw / cw, ch / ph, ph / ch)
                    diff = max(abs(cw - pw), abs(ch - ph))
                    if ratio >= JUMP_SIZE_RATIO and diff >= JUMP_SIZE_MIN_DIFF:
                        add(name, "jump", f"{cat} 尺寸突变 {pw:.0f}×{ph:.0f} → {cw:.0f}×{ch:.0f}px")

    result: Dict[str, dict] = {}
    for name in names:
        rec = hits.get(name)
        if not rec:
            continue
        flags = [k for k in FLAG_ORDER if k in rec["flags"]]
        result[name] = {
            "flags": flags,
            "labels": [FLAG_LABELS[k] for k in flags],
            "details": rec["details"],
            "score": sum(FLAG_WEIGHTS[k] for k in flags),
        }
    return result
