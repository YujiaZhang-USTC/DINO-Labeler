"""DINO Labeler 1.4: shared DINO runtime, Gradio model settings and local editor entry."""
from __future__ import annotations

import os
import socket
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr

from dinolabeler import (
    DINOBackbone,
    ImageAnnotation,
    MODEL_PRESETS,
    PromptBox,
    bootstrap_runtime_env,
    build_model_ui_choices,
    clear_saved_hf_token,
    download_model_to_cache,
    find_local_cached_snapshot,
    get_active_hf_token,
    get_cached_models_summary,
    get_default_model,
    get_hf_auth_status,
    is_auto_preload_enabled,
    is_gated_model_id,
    is_modelscope_available,
    polygon_to_mask,
    resolve_model_id,
    save_hf_token_permanently,
    set_default_model,
    set_runtime_preferences,
)

# Automatically load persisted `.env`, Hugging Face login cache, and mirror on startup
bootstrap_runtime_env(auto_mirror=True)

DEFAULT_SAMPLE_DIR = r"D:\front-1014-2" if Path(r"D:\front-1014-2").exists() else ""

# Thread-safe GPU backbone cache shared between startup auto-preload and UI actions
_BACKBONE_LOCK = threading.Lock()
_BACKBONE_CACHE: Dict[Tuple[str, str, bool], DINOBackbone] = {}
_PRELOAD_STATE: Dict[str, str] = {
    "status": "idle",  # idle | loading | ready | skipped | error
    "model": "",
    "message": "",
}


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
            _PRELOAD_STATE[
                "message"
            ] = f"`{model_name.strip()}` 已就绪（{bb.device}, FP16={bb.use_fp16}, {src_lbl}）"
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
    ms_ready = is_modelscope_available()
    gated = is_gated_model_id(target)
    if cached is None and gated and not has_tok and not ms_ready:
        _PRELOAD_STATE.update(
            status="skipped",
            model=target,
            message=f"默认模型 `{target}` 尚未缓存：请在主界面「模型管理」一键下载（DINOv3 走 ModelScope 免 Token），或绑定 HF Token。",
        )
        print(f"[预加载] 跳过 `{target}`：尚未缓存，且 ModelScope 未安装、未绑定 HF Token。")
        return None

    first_src = "本地缓存秒开" if cached else ("ModelScope 免 Token 首次下载" if gated else "首次下载并缓存")
    _PRELOAD_STATE.update(
        status="loading",
        model=target,
        message=f"正在启动自动预加载 `{target}` 到设备（{first_src}）...",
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
            f"- **Hugging Face Token**：✅ 已保存（`{auth['masked_token']}`，可选回退，镜像：`{auth['endpoint']}`）"
            + (
                f" — 已缓存 DINOv3：`{', '.join(cached_dinov3)}`"
                if cached_dinov3
                else " — 也可在 Hugging Face 已成 Agree 时作为回退下载通道"
            )
        )
    else:
        ms_note = (
            "已检测到 ModelScope SDK，DINOv3 可直接免 Token 下载"
            if is_modelscope_available()
            else "未检测到 ModelScope SDK，可执行 `pip install modelscope` 或展开下方绑定 HF Token 回退"
        )
        lines.append(
            f"- **Hugging Face Token**：ℹ️ 未保存（可选）— DINOv3 默认走 ModelScope 免 Token 下载；{ms_note}"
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


def build_app():
    """Keep model setup isolated from the everyday image workspace."""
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

    with gr.Blocks(title="DINO Labeler · 模型管理") as demo:
        gr.Markdown("## 模型与设备\n当前窗口用于下载模型、配置授权与启动默认模型。返回标注窗口，在推理设置中选择本次所用的模型。")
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

        with gr.Accordion("🔑 HF Token（可选回退）/ 本地路径 / 镜像与设备", open=False):
            gr.Markdown(
                "DINOv3 默认从 **ModelScope 免 Token 下载**（失败自动回退 Hugging Face），通常无需填写 Token。"
                "仅当 ModelScope 不可用、需要回退 Hugging Face 下载 DINOv3 时，才需绑定 1 次 Hugging Face Read Token："
                "绑定时会自动保存到本机 `.env` 与全局 HF 缓存，以后每次启动自动生效（`D:\\dino-tracker` 也会同步生效）。"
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

        run_log_box = gr.Textbox(label="状态", interactive=False, lines=2)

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
                    placeholder=f"已永久绑定 ({get_hf_auth_status()['masked_token']})，留空自动使用"
                    if ok
                    else "请重新粘贴有效的 hf_xxx Token",
                )
            else:
                new_tok_box = gr.update()

            choices = build_model_ui_choices()
            val = cur_preset if cur_preset in MODEL_PRESETS else "dinov2-small-reg"
            return (
                gr.update(choices=choices, value=val),
                _render_model_status_md("\n\n".join(notices)),
                new_tok_box,
            )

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
                notice = f"{saved_msg}\n\n⚠️ 本次立即加载未完成（{exc}）。模型就绪后下次启动会自动预加载。"

            choices = build_model_ui_choices()
            val = preset if preset in MODEL_PRESETS else "dinov2-small-reg"
            return gr.update(choices=choices, value=val), _render_model_status_md(notice), notice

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
            inputs=[
                model_preset,
                custom_model_id,
                hf_token_input,
                device_choice,
                use_fp16,
                auto_preload_chk,
            ],
            outputs=[model_preset, model_status_md, run_log_box],
        )

    return demo


if __name__ == "__main__":
    import sys

    sys.modules.setdefault("app_gradio", sys.modules[__name__])
    from workbench import serve

    serve()
