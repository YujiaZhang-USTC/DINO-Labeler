"""Loopback-only API and desktop workbench. One active project per local process."""
from __future__ import annotations

import secrets
import threading
import time
import webbrowser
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
    evaluate_against_isat_dir,
    get_default_model,
    load_isat_json,
)
from project import Project, check, make_doc, read_image, annotation_objects, parse_objects, to_annotation

WEB = Path(__file__).resolve().parent / "web"
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
gate = threading.RLock()
active = None
session = ""
job = {"running": False}
cancel = threading.Event()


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
            path = p.path(i)
            job["message"] = path.name
            ann = model.predict_image(read_image(path), image_path=str(path), return_heatmaps=False)
            data = make_doc(ann.width, ann.height)
            objects = annotation_objects(ann)
            data.update(
                objects=objects,
                state="auto",
                initial=objects,
                task=p.settings["task"],
                score=float(ann.min_confidence),
                infer_ms=float(ann.infer_ms),
                total_ms=float(ann.total_ms),
            )
            with gate:
                p.commit({path.name: data}, settings=None if saved else {**p.settings, "cursor": path.name})
                saved.append(path.name)
                job.update(done=len(saved), elapsed=round(time.monotonic() - t, 2))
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
            first=p.names[saved[0]] if saved else None,
            message="已停止" if cancel.is_set() else "运行结束",
            elapsed=round(time.monotonic() - t, 2),
        )


def perform(op, d):
    global active, session, job
    if op == "open":
        check(not job["running"], "正在标注，请先等待任务完成或停止。")
        p = Project(d["source"], d.get("out", ""), d.get("task", "segmentation"))
        session = secrets.token_urlsafe(18)
        active = p
        job = {"running": False}
        return {**p.snapshot(), "key": session}
    p = project(d.get("key"))
    if op == "status":
        return job.copy()
    if op == "stop":
        cancel.set()
        return {"stopping": True}
    if op == "list":
        return p.snapshot()
    if op == "frame":
        return p.frame(d["i"])
    check(not job["running"], "任务运行中，请先停止或等待完成。")
    if op == "settings":
        p.update_settings(d["settings"])
        return p.snapshot()
    if op == "add":
        p.commit({}, cats=[*p.cats, d["name"]])
        return {"categories": p.cats}
    if op == "import":
        n = p.import_labels(d["folder"], d["format"])
        return {**p.snapshot(), "n": n}
    if op == "export":
        return {"n": p.export()}
    if op == "edit":
        f = p.edit(d["i"], d["version"], d["action"], d["objects"])
        return {"frame": f, "categories": p.cats}
    if op == "start":
        refs, indices = targets(p, d["scope"])
        cancel.clear()
        job = dict(running=True, total=len(indices), done=0, message="加载模型与参考帧…", elapsed=0, error="")
        threading.Thread(target=run_batch, args=(p, refs, indices), daemon=True).start()
        return job.copy()
    if op == "gt":
        anns = [
            to_annotation(p.path(i), {**p.docs[path.name], "objects": p.docs[path.name]["initial"]})
            for i, path in enumerate(p.paths)
            if p.docs.get(path.name, {}).get("initial") is not None
            and p.docs[path.name]["state"] != "reference"
            and p.docs[path.name].get("task") == p.settings["task"]
        ]
        check(anns, "暂无模型自动预测结果。")
        report = evaluate_against_isat_dir(anns, p.src, task=p.settings["task"])
        check(report, "未找到与预测图片同名的 ISAT 真值。")
        return report.to_dict()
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
        items = build_engine({**p.settings, "purify": True}).preview_reference_purification(frame, prompts)
        check(items, "没有找到有效轮廓，请重新框选。")
        return {"objects": annotation_objects(ImageAnnotation(str(path), path.name, w, h, objects=items))}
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
    print(f"[DINO Labeler 1.1] {url}", flush=True)
    threading.Timer(1.3, lambda: webbrowser.open(url)).start()
    uvicorn.run(server, host="127.0.0.1", port=port, access_log=False)


if __name__ == "__main__":
    serve()
