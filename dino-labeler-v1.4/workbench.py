"""Loopback-only API and desktop workbench. One active project per local process."""
from __future__ import annotations

import copy
import math
import secrets
import threading
import time
import webbrowser
from collections import OrderedDict
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

import app_gradio as runtime
from dinolabeler import (
    DINOAutoLabeler,
    ImageAnnotation,
    LabelerConfig,
    MODEL_PRESETS,
    PromptBox,
    clear_saved_hf_token,
    download_model_to_cache,
    evaluate_against_isat_dir,
    forget_local_model,
    get_default_model,
    get_model_manager_info,
    load_isat_json,
    register_local_model,
    save_hf_token_permanently,
)
from dinolabeler.engine import _mask_to_labeled_objects as mask_to_labeled_objects
from project import Project, check, make_doc, read_image, annotation_objects, parse_objects, to_annotation

WEB = Path(__file__).resolve().parent / "web"
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
gate = threading.RLock()
active = None
session = ""
job = {"running": False}
cancel = threading.Event()
eval_job = {"running": False, "report": None, "error": "", "elapsed": 0.0}
eval_cache = {"key": None, "report": None}
model_job = {"running": False}


@app.middleware("http")
async def local_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and origin != str(request.base_url).rstrip("/"):
        return Response(status_code=403)
    if (
        request.method == "POST"
        and request.url.path.startswith("/api/")
        and request.headers.get("x-dino") != "1"
    ):
        return Response(status_code=403)
    reply = await call_next(request)
    reply.headers["X-Content-Type-Options"] = "nosniff"
    reply.headers["X-Frame-Options"] = "SAMEORIGIN"
    if request.url.path.startswith("/image/") and request.query_params.get("small"):
        reply.headers["Cache-Control"] = "private, max-age=900"
    elif not request.url.path.startswith("/models"):
        reply.headers["Cache-Control"] = "no-store"
    return reply


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


@app.get("/editor.js")
def script():
    return FileResponse(WEB / "editor.js", media_type="application/javascript")


@app.get("/editor.css")
def style():
    return FileResponse(WEB / "editor.css", media_type="text/css")


@app.get("/api/info")
def info():
    return dict(
        source=runtime.DEFAULT_SAMPLE_DIR,
        models=list(MODEL_PRESETS),
        model=get_default_model(),
        status=runtime._PRELOAD_STATE.copy(),
    )


def project(key):
    check(active is not None and session == key, "项目已切换或服务已重启，请重新打开项目。")
    return active


def attach_suspect(p, frame, suspects=None):
    frame["suspect"] = (p.suspicion_map() if suspects is None else suspects).get(frame["name"])
    return frame


@app.get("/image/{key}/{index}")
def image(key: str, index: int, small: bool = False):
    try:
        with gate:
            p = project(key).path(index)
        if not small and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            return FileResponse(
                p,
                media_type={".png": "image/png", ".webp": "image/webp", ".bmp": "image/bmp"}.get(
                    p.suffix.lower(), "image/jpeg"
                ),
            )
        bgr = read_image(p)
        if small:
            ratio = min(1, 166 / max(bgr.shape[:2]))
            if ratio < 1:
                bgr = cv2.resize(bgr, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        return Response(
            cv2.imencode(".jpg" if small else ".png", bgr)[1].tobytes(),
            media_type="image/jpeg" if small else "image/png",
        )
    except (ValueError, OSError):
        return Response(status_code=404)


def build_engine(s):
    model = s.get("model") or get_default_model()
    device = s.get("device", "auto")
    check(device in {"auto", "cuda", "cpu"}, "设备无效。")
    check(s["refinement"] in {"grabcut", "guided", "raw"}, "无效的细化算法。")
    size = int(s.get("input_size", 672))
    check(224 <= size <= 1536, "输入分辨率超出范围。")
    cfg = LabelerConfig(
        task_mode=s["task"],
        input_size=size,
        refinement_mode=s["refinement"],
        score_threshold=float(s.get("threshold", 0.4)),
        min_fg_sim=float(s.get("similarity", 0.42)),
        mask_threshold=float(s.get("mask_threshold", 0.4)),
        min_area=int(s.get("min_area", 36)),
        max_instances_per_class=int(s.get("max_instances", 0)),
        polygon_epsilon=float(s.get("epsilon", 1.2)),
        preserve_edges=bool(s.get("preserve_edges", True)) and s["task"] == "segmentation",
        box_merge_gap=int(s.get("merge_gap", 0)),
        purify_reference_boxes=bool(s.get("purify", True)),
        sequential_memory=bool(s.get("memory", False)),
        spatial_prior_weight=float(s.get("prior", 0)),
    )
    return DINOAutoLabeler(runtime._get_backbone(model, device, bool(s.get("fp16", True))), cfg)


def targets(p, scope):
    check(scope in {"trial", "remaining", "rerun"}, "请选择运行范围。")
    refs = []
    pending = []
    for i, path in enumerate(p.paths):
        if path.name in p.stale:
            continue
        d = p.docs.get(path.name, {})
        if d.get("draft") is not None:
            continue
        status = d.get("state", "new")
        if status == "reference":
            refs.append(i)
        elif status == "new" or (status == "auto" and scope == "rerun"):
            pending.append(i)
    check(refs, "请先将一张有目标的图片设为参考帧。未确认的草稿不会用于传播。")
    if scope == "trial" and len(pending) > 10:
        pending = [pending[n] for n in np.linspace(0, len(pending) - 1, 10, dtype=int)]
    check(pending, "没有可处理的图片。已确认、参考、导入和草稿图片均受保护。")
    return refs, pending


def run_batch(p, refs, indices):
    t = time.monotonic()
    saved = []
    errors = []
    error = ""
    try:
        model = build_engine(p.settings)
        inputs = []
        for i in refs:
            path = p.path(i)
            prompts = runtime._annotation_to_exact_prompts(to_annotation(path, p.docs[path.name]))
            check(prompts, f"{path.name} 没有可用的参考目标。")
            inputs.append((read_image(path), prompts))
        model.fit_references(inputs)
        for i in indices:
            if cancel.is_set():
                break
            path = p.paths[i]
            job["message"] = path.name
            try:
                ann = model.predict_image(read_image(path), image_path=str(path), return_heatmaps=False)
                data = make_doc(ann.width, ann.height)
                objects = annotation_objects(ann)
                data.update(
                    objects=objects,
                    state="auto",
                    initial=objects,
                    task=p.settings["task"],
                    score=float(ann.min_confidence),
                    refine_iou=float(getattr(ann, "refine_iou", 1.0)),
                    infer_ms=float(ann.infer_ms),
                    total_ms=float(ann.total_ms),
                )
                with gate:
                    p.commit({path.name: data}, settings=None if saved else {**p.settings, "cursor": path.name})
                    saved.append(path.name)
                    job.update(done=len(saved), failed=len(errors), elapsed=round(time.monotonic() - t, 2))
            except Exception as ex:
                errors.append(f"{path.name}: {ex}")
                job.update(failed=len(errors), elapsed=round(time.monotonic() - t, 2))
    except Exception as ex:
        error = str(ex)
    try:
        if saved:
            job["message"] = "同步导出已完成图片"
            p.export(saved)
    except Exception as ex:
        error += f" 项目已保存，导出失败，请重试导出。{ex}"
    with gate:
        job.update(
            running=False,
            stopped=cancel.is_set(),
            error=error,
            errors=errors[:30],
            failed=len(errors),
            first=p.names[saved[0]] if saved else None,
            message="已停止" if cancel.is_set() else "运行结束",
            elapsed=round(time.monotonic() - t, 2),
        )


def run_eval(anns, src, task, key):
    t = time.monotonic()
    try:
        report = evaluate_against_isat_dir(anns, src, task=task)
        if report is None:
            data, error = None, "未找到与预测图片同名的 ISAT 真值。"
        else:
            data, error = report.to_dict(), ""
    except Exception as ex:
        data, error = None, str(ex)
    elapsed = round(time.monotonic() - t, 2)
    with gate:
        if session != key[0]:
            return
        eval_job.update(running=False, report=data, error=error, elapsed=elapsed)
        if data is not None:
            eval_cache.update(key=key, report=data)


def models_state():
    download = model_job.copy()
    state = get_model_manager_info()
    state.update(
        preload=runtime._PRELOAD_STATE.copy(),
        default_model=get_default_model(),
        download=download,
    )
    return state


def run_model_download(target, source):
    t = time.monotonic()

    def note(msg):
        with gate:
            model_job.update(message=msg, elapsed=round(time.monotonic() - t, 2))

    error, path = "", ""
    try:
        path = str(download_model_to_cache(target, prefer_source=source, progress_cb=note))
    except Exception as ex:
        error = str(ex)
    with gate:
        model_job.update(
            running=False,
            error=error,
            path=path,
            message="下载完成" if not error else "下载失败",
            elapsed=round(time.monotonic() - t, 2),
        )
        if not error and runtime._PRELOAD_STATE.get("status") == "skipped":
            runtime._PRELOAD_STATE.update(status="idle", message="模型已下载并缓存，首次推理时自动加载。")


POINT_FEATURE_CACHE = OrderedDict()
POINT_CACHE_LIMIT = 2


def point_features(engine, path, frame_bgr):
    st = path.stat()
    bb = engine.backbone
    key = (
        str(path.resolve()),
        int(st.st_size),
        int(st.st_mtime_ns),
        id(bb),
        str(getattr(bb, "model_name", "") or getattr(bb, "model_id", "") or ""),
        int(engine.config.input_size),
    )
    cached = POINT_FEATURE_CACHE.get(key)
    if cached is not None:
        POINT_FEATURE_CACHE.move_to_end(key)
        return cached
    feat = bb.extract_dense_features(frame_bgr, input_size=engine.config.input_size)
    POINT_FEATURE_CACHE[key] = feat
    while len(POINT_FEATURE_CACHE) > POINT_CACHE_LIMIT:
        POINT_FEATURE_CACHE.popitem(last=False)
    return feat


def perform(op, d):
    global active, session, job
    if op == "open":
        check(not job["running"], "正在标注，请先等待任务完成或停止。")
        p = Project(d["source"], d.get("out", ""), d.get("task", "segmentation"))
        session = secrets.token_urlsafe(18)
        active = p
        job = {"running": False}
        eval_job.update(running=False, report=None, error="", elapsed=0.0)
        eval_cache.update(key=None, report=None)
        return {**p.snapshot(), "key": session}
    if op == "models":
        return models_state()
    if op == "models_download":
        check(not job["running"], "正在自动标注，请先等待任务完成或停止。")
        check(not model_job["running"], "已有模型正在下载，请等待完成。")
        target = (d.get("model") or "").strip()
        check(target, "请选择要下载的模型。")
        source = d.get("source") or "auto"
        check(source in {"auto", "modelscope", "hf"}, "未知的下载源。")
        model_job.clear()
        model_job.update(
            running=True,
            model=target,
            source=source,
            message="准备下载…",
            error="",
            path="",
            started=time.monotonic(),
            elapsed=0.0,
        )
        started = model_job.copy()
        threading.Thread(
            target=run_model_download, args=(target, None if source == "auto" else source), daemon=True
        ).start()
        return started
    if op == "models_register":
        check(not job["running"], "正在自动标注，请先等待任务完成或停止。")
        info = register_local_model(d.get("model", ""), d.get("path", ""))
        return {**models_state(), "notice": f"已绑定本地目录：{info['path']}", "registered": info}
    if op == "models_forget":
        check(not job["running"], "正在自动标注，请先等待任务完成或停止。")
        removed = forget_local_model(d.get("model", ""))
        return {**models_state(), "notice": "已移除本地目录绑定。" if removed else "该模型没有本地目录绑定。"}
    if op == "models_token":
        check(not job["running"], "正在自动标注，请先等待任务完成或停止。")
        ok, msg = save_hf_token_permanently(
            d.get("token", ""),
            hf_endpoint=(d.get("endpoint") or "").strip() or None,
            verify=bool(d.get("verify", True)),
        )
        check(ok, msg)
        return {**models_state(), "notice": msg}
    if op == "models_token_clear":
        check(not job["running"], "正在自动标注，请先等待任务完成或停止。")
        notice = clear_saved_hf_token()
        return {**models_state(), "notice": notice}
    p = project(d.get("key"))
    if op == "status":
        return {**job.copy(), "preload": runtime._PRELOAD_STATE.copy(), "eval_running": eval_job["running"]}
    if op == "gt_status":
        elapsed = eval_job.get("elapsed", 0.0)
        return dict(
            running=eval_job["running"],
            report=eval_job.get("report"),
            error=eval_job.get("error", ""),
            elapsed=round(time.monotonic() - eval_job["started"], 2) if eval_job["running"] else elapsed,
        )
    if op == "gt":
        task = p.settings["task"]
        key = (session, p.meta_version, task)
        if eval_cache["key"] == key and eval_cache["report"] is not None:
            return {"running": False, "report": eval_cache["report"], "elapsed": 0.0}
        if eval_job["running"]:
            return {"running": True, "elapsed": round(time.monotonic() - eval_job["started"], 2)}
        anns = []
        for i, path in enumerate(p.paths):
            doc = p.docs.get(path.name)
            if (
                doc
                and doc.get("initial") is not None
                and doc.get("state") != "reference"
                and doc.get("task") == task
            ):
                copy_doc = copy.deepcopy({**doc, "objects": doc["initial"]})
                anns.append(to_annotation(p.path(i), copy_doc))
        check(anns, "暂无模型自动预测结果。")
        eval_job.clear()
        eval_job.update(running=True, report=None, error="", started=time.monotonic(), elapsed=0.0)
        threading.Thread(target=run_eval, args=(anns, p.src, task, key), daemon=True).start()
        return {"running": True, "elapsed": 0.0}
    if op == "stop":
        cancel.set()
        return {"stopping": True}
    if op == "list":
        return p.snapshot()
    if op == "frame":
        return attach_suspect(p, p.frame(d["i"]))
    if op == "history":
        return {"revisions": p.history(d["i"]), "current": p.frame(d["i"])["version"]}
    if op == "report":
        return p.progress_report()
    check(not job["running"], "任务运行中，请先停止或等待完成。")
    if op == "report_export":
        return p.export_progress_report()
    if op == "settings":
        p.update_settings(d["settings"])
        return p.snapshot()
    if op == "add":
        p.commit({}, cats=[*p.cats, d["name"]])
        return {"categories": p.cats}
    if op == "rename":
        res = p.rename_category(d["old"], d["new"])
        return {**p.snapshot(), **res}
    if op == "import":
        n = p.import_labels(d["folder"], d["format"])
        return {**p.snapshot(), "n": n}
    if op == "export":
        return {"n": p.export()}
    if op == "edit":
        f = p.edit(d["i"], d["version"], d["action"], d["objects"])
        sus = p.suspicion_map()
        attach_suspect(p, f, sus)
        return {"frame": f, "categories": p.cats, "counts": p.category_counts(), "suspects": sus}
    if op == "revert":
        f = p.revert(d["i"], d["version"], d["rev"])
        sus = p.suspicion_map()
        attach_suspect(p, f, sus)
        return {"frame": f, "categories": p.cats, "counts": p.category_counts(), "suspects": sus}
    if op == "start":
        check(not model_job["running"], "模型正在下载，请等待下载完成后再开始自动标注。")
        refs, indices = targets(p, d["scope"])
        cancel.clear()
        job = dict(
            running=True, total=len(indices), done=0, failed=0, errors=[], message="加载模型与参考帧…", elapsed=0, error=""
        )
        threading.Thread(target=run_batch, args=(p, refs, indices), daemon=True).start()
        return job.copy()
    if op == "boxes":
        path = p.path(d["i"])
        src = load_isat_json(path.with_suffix(".json"))
        check(src and src.get("objects"), "本图没有同名的 ISAT 标注。")
        f = p.frame(d["i"])
        boxes = [dict(category=o["category"], bbox=o["bbox"]) for o in src["objects"] if o.get("bbox")]
        check(boxes, "没有可导入的参考框。")
        return {"objects": parse_objects(boxes, f["width"], f["height"])}
    if op == "cut":
        path = p.path(d["i"])
        frame = read_image(path)
        h, w = frame.shape[:2]
        objs = parse_objects(d["objects"], w, h)
        prompts = [PromptBox(x["category"], tuple(x["bbox"])) for x in objs]
        check(prompts, "请先画框。")
        engine = build_engine({**p.settings, "purify": True})
        _, pairs = engine._purify_single_reference(frame, prompts)
        check(len(pairs) == len(prompts), "参考框提纯结果数量异常，请重试。")
        objects, missing = [], []
        for idx, (prompt, mask) in enumerate(pairs, 1):
            made = mask_to_labeled_objects(
                mask,
                category=prompt.category,
                polygon_epsilon=engine.config.polygon_epsilon,
                preserve_edges=engine.config.preserve_edges,
                min_area=max(8, min(engine.config.min_area, 16)),
                confidence=1.0,
                raw_sim=1.0,
            )
            if made:
                objects.extend(made)
            else:
                missing.append(f"第 {idx} 个框（{prompt.category}）")
        check(not missing, "、".join(missing) + " 未能提取出轮廓，请单独调整选框后再试。")
        return {"objects": annotation_objects(ImageAnnotation(str(path), path.name, w, h, objects=objects))}
    if op == "point_cut":
        path = p.path(d["i"])
        check(path.name not in p.stale, "该图片与原记录不一致，无法点选。")
        frame = read_image(path)
        h, w = frame.shape[:2]
        try:
            px, py = float(d["x"]), float(d["y"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("点选坐标无效。")
        check(math.isfinite(px) and math.isfinite(py) and 0 <= px < w and 0 <= py < h, "点选坐标超出图像范围。")
        category = str(d.get("category") or "").strip()
        check(category, "请先选择类别。")
        t0 = time.perf_counter()
        engine = build_engine({**p.settings, "purify": True})
        feat = point_features(engine, path, frame)
        obj = engine.segment_point(frame, (px, py), category, feat_out=feat)
        objs = parse_objects(
            [
                {
                    "category": obj.category,
                    "bbox": list(obj.bbox),
                    "segmentation": obj.segmentation,
                    "shape_type": obj.shape_type,
                    "confidence": None,
                }
            ],
            w,
            h,
        )
        check(objs, "点选未产生有效标注，请换个位置再点。")
        return {"object": objs[0], "ms": round((time.perf_counter() - t0) * 1000, 1)}
    raise ValueError("未知操作。")


@app.post("/api/{op}")
def api(op: str, d: dict):
    with gate:
        try:
            return perform(op, d)
        except Exception as ex:
            return JSONResponse({"error": str(ex) or type(ex).__name__}, status_code=400)


def build_web():
    return gr.mount_gradio_app(app, runtime.build_app(), path="/models", show_error=True)


def serve():
    port = runtime._pick_available_port(7863)
    check(port, "端口已占用，请关闭其他工作台后重试。")
    server = build_web()
    runtime.start_startup_preload()
    url = f"http://127.0.0.1:{port}/"
    print(f"[DINO Labeler 1.4] {url}", flush=True)
    threading.Timer(1.3, lambda: webbrowser.open(url)).start()
    uvicorn.run(server, host="127.0.0.1", port=port, access_log=False)


if __name__ == "__main__":
    serve()
