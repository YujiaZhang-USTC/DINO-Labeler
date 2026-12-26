"""Persistent Hugging Face auth, .env config, local cache detection, and model download manager.

Design goals:
- Configure HF_TOKEN once (in Web UI, CLI wizard, or `.env`) -> persisted to BOTH
  `D:\\dino-labeler\\.env` AND the standard Hugging Face token file (`~/.cache/huggingface/token`),
  so DINO-Labeler, CLI (`run_cli.py`), and sibling DINO-Track all work seamlessly forever.
- Offline-first cache detection: any model with a complete local snapshot loads directly
  from disk without network calls or re-authentication.
- Startup default model persistence (`DEFAULT_MODEL`, `AUTO_PRELOAD`) so launching the app
  automatically preloads the user's preferred DINOv2 / DINOv3 model into GPU memory.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from huggingface_hub import HfApi, get_token, login, logout, scan_cache_dir, snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
SIBLING_TRACKER_ENV_FILE = Path(r"D:\dino-tracker\.env")

MODEL_PRESETS: Dict[str, str] = {
    # --- DINOv2-with-registers (Apache-2.0, zero-gate out-of-the-box) ---
    "dinov2-small-reg": "facebook/dinov2-with-registers-small",
    "dinov2-base-reg": "facebook/dinov2-with-registers-base",
    "dinov2-large-reg": "facebook/dinov2-with-registers-large",
    # --- DINOv3 (Meta AI, requires one-time HF license agreement + HF_TOKEN) ---
    "dinov3-vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3-vits16plus": "facebook/dinov3-vits16plus-pretrain-lvd1689m",
    "dinov3-vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3-vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "dinov3-convnext-tiny": "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
    "dinov3-convnext-small": "facebook/dinov3-convnext-small-pretrain-lvd1689m",
    "dinov3-convnext-base": "facebook/dinov3-convnext-base-pretrain-lvd1689m",
    "dinov3-sat-vitl16": "facebook/dinov3-vitl16-pretrain-sat493m",
}

MODEL_BASE_LABELS: List[Tuple[str, str]] = [
    ("dinov2-small-reg", "DINOv2-Small-Reg（免授权·快速推荐）"),
    ("dinov2-base-reg", "DINOv2-Base-Reg（免授权·高精度）"),
    ("dinov2-large-reg", "DINOv2-Large-Reg（免授权·最高精度）"),
    ("dinov3-vits16", "DINOv3-ViT-S/16（轻量高速）"),
    ("dinov3-vits16plus", "DINOv3-ViT-S+/16（均衡轻量）"),
    ("dinov3-vitb16", "DINOv3-ViT-B/16（高精度推荐）"),
    ("dinov3-vitl16", "DINOv3-ViT-L/16（旗舰精度）"),
    ("dinov3-convnext-tiny", "DINOv3-ConvNeXt-Tiny（纯卷积端侧轻量）"),
    ("dinov3-convnext-small", "DINOv3-ConvNeXt-Small（纯卷积均衡）"),
    ("dinov3-convnext-base", "DINOv3-ConvNeXt-Base（纯卷积高精度）"),
    ("dinov3-sat-vitl16", "DINOv3-SAT-ViT-L/16（航拍/遥感专用）"),
]

_MIRROR_CHECKED = False


def resolve_model_id(name_or_path: str) -> str:
    """Resolve a preset alias into a Hugging Face repo ID or keep a local path / full repo ID."""
    key = (name_or_path or "").strip()
    return MODEL_PRESETS.get(key, key)


def is_gated_model_id(name_or_path: str) -> bool:
    """Return True if the target is a remote gated Meta DINOv3 Hugging Face repo."""
    resolved = resolve_model_id(name_or_path)
    if not resolved:
        return False
    if Path(resolved).exists():
        return False
    return "dinov3" in resolved.lower() and resolved.lower().startswith("facebook/")


def read_env_file(env_path: Path = ENV_FILE) -> Dict[str, str]:
    """Parse key=value pairs from a `.env` file without mutating `os.environ`."""
    out: Dict[str, str] = {}
    if not env_path.exists():
        return out
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            out[k] = v
    return out


def update_env_file(updates: Dict[str, Optional[str]], env_path: Path = ENV_FILE) -> Path:
    """Update or remove keys in `.env` while preserving unrelated comments and settings."""
    existing_lines: List[str] = []
    if env_path.exists():
        existing_lines = env_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    else:
        existing_lines = [
            "# DINO-Labeler 持久化配置文件（由程序自动维护，也可手动编辑）",
        ]

    remaining = dict(updates)
    new_lines: List[str] = []

    for line in existing_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue
        k = stripped.split("=", 1)[0].strip()
        if k in remaining:
            val = remaining.pop(k)
            if val is not None and str(val).strip() != "":
                new_lines.append(f"{k}={str(val).strip()}")
            # If val is None or empty, omit line to remove key
        else:
            new_lines.append(line)

    for k, val in remaining.items():
        if val is not None and str(val).strip() != "":
            new_lines.append(f"{k}={str(val).strip()}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return env_path


def _is_url_reachable(url: str, timeout: float = 2.5) -> bool:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "DINO-Labeler/1.0"})
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except Exception:
        return False


def bootstrap_runtime_env(auto_mirror: bool = True) -> Dict[str, str]:
    """Load persisted `.env` + standard Hugging Face token cache into `os.environ` once per process."""
    global _MIRROR_CHECKED

    # 1. Load project .env first, then fallback to sibling D:\dino-tracker\.env for missing keys
    env_vals = read_env_file(ENV_FILE)
    if SIBLING_TRACKER_ENV_FILE.exists():
        for k, v in read_env_file(SIBLING_TRACKER_ENV_FILE).items():
            if k not in env_vals and v:
                env_vals[k] = v

    for k, v in env_vals.items():
        if v and not os.environ.get(k):
            os.environ[k] = v

    # 2. Inherit standard Hugging Face CLI token (`~/.cache/huggingface/token`) if HF_TOKEN not set
    if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        try:
            saved_tok = get_token()
            if saved_tok:
                os.environ["HF_TOKEN"] = saved_tok
        except Exception:
            pass

    # 3. Auto-configure hf-mirror once per process when direct huggingface.co is unreachable
    if auto_mirror and not os.environ.get("HF_ENDPOINT") and not _MIRROR_CHECKED:
        _MIRROR_CHECKED = True
        if not _is_url_reachable("https://huggingface.co", timeout=2.5):
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    return {
        "has_token": str(bool(get_active_hf_token())),
        "hf_endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        "default_model": get_default_model(),
    }


def mask_token(token: Optional[str]) -> str:
    if not token:
        return ""
    t = token.strip()
    if len(t) <= 10:
        return t[:3] + "***"
    return f"{t[:6]}...{t[-4:]}"


def get_active_hf_token(explicit_token: Optional[str] = None) -> Optional[str]:
    """Resolve active Hugging Face token from explicit arg > env > .env > ~/.cache/huggingface/token."""
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(key)
        if v and v.strip():
            return v.strip()
    env_vals = read_env_file(ENV_FILE)
    if env_vals.get("HF_TOKEN"):
        return env_vals["HF_TOKEN"].strip()
    try:
        tok = get_token()
        if tok and tok.strip():
            return tok.strip()
    except Exception:
        pass
    return None


def get_hf_auth_status(verify_online: bool = False) -> Dict[str, object]:
    """Inspect current persistent Hugging Face auth state (without leaking raw token)."""
    bootstrap_runtime_env(auto_mirror=False)

    token = None
    source = "none"
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
        source = ".env" if read_env_file(ENV_FILE).get("HF_TOKEN") == token else "env"
    else:
        try:
            tok = get_token()
            if tok:
                token = tok.strip()
                source = "hf_cache"
        except Exception:
            pass

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    status: Dict[str, object] = {
        "has_token": bool(token),
        "source": source,
        "masked_token": mask_token(token),
        "endpoint": endpoint,
        "username": None,
        "verified": False,
        "error": None,
    }

    if verify_online and token:
        try:
            api = HfApi(endpoint=endpoint)
            who = api.whoami(token=token)
            status["username"] = who.get("name") or who.get("fullname") or "已登录用户"
            status["verified"] = True
        except Exception as exc:
            status["error"] = str(exc)

    return status


def save_hf_token_permanently(
    token: str,
    hf_endpoint: Optional[str] = None,
    verify: bool = True,
) -> Tuple[bool, str]:
    """Verify (optional) and permanently persist HF_TOKEN to both HF cache and `.env`."""
    tok = (token or "").strip()
    if not tok or len(tok) < 8:
        return False, "请输入有效的 Hugging Face Access Token（通常以 `hf_` 开头）。"

    endpoint_clean = (hf_endpoint or "").strip()
    if endpoint_clean:
        os.environ["HF_ENDPOINT"] = endpoint_clean
    else:
        bootstrap_runtime_env(auto_mirror=True)
    effective_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")

    username: Optional[str] = None
    verify_note = ""

    if verify:
        try:
            api = HfApi(endpoint=effective_endpoint)
            who = api.whoami(token=tok)
            username = str(who.get("name") or who.get("fullname") or "已认证账号")
            verify_note = f"（已在线验证账号：**{username}**）"
        except Exception as exc:
            msg = str(exc)
            if any(k in msg.lower() for k in ("401", "invalid", "unauthorized", "bad credentials")):
                return False, f"Token 验证失败（401 Unauthorized），请检查是否复制完整且具有 Read 权限。\n原始信息：{msg}"
            # Network unreachable / mirror whoami limitation: still persist if token looks valid
            if not tok.startswith("hf_"):
                return False, f"在线校验失败且 Token 格式异常（应以 `hf_` 开头）：{msg}"
            verify_note = "（当前网络暂无法在线验证，已先持久化保存，下载模型时自动生效）"

    # 1. Persist to standard Hugging Face cache (~/.cache/huggingface/token) so ALL projects benefit
    try:
        login(token=tok, add_to_git_credential=False, skip_if_logged_in=False)
    except Exception:
        # Fallback: write token file directly if hub login complains offline
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tok_path.write_text(tok, encoding="utf-8")

    # 2. Persist to D:\dino-labeler\.env
    env_updates: Dict[str, Optional[str]] = {"HF_TOKEN": tok}
    if endpoint_clean:
        env_updates["HF_ENDPOINT"] = endpoint_clean
    update_env_file(env_updates, ENV_FILE)
    os.environ["HF_TOKEN"] = tok

    return True, (
        f"✅ Hugging Face 授权已永久保存{verify_note}！\n"
        f"- 凭证位置：`{ENV_FILE}` 及本机全局 Hugging Face 缓存（`D:\\dino-labeler` 与 `D:\\dino-tracker` 均自动生效）\n"
        f"- 以后启动软件无需再填 Token，只要在官网模型页点过一次 Agree，任意 DINOv3 模型均可一键直接下载。"
    )


def clear_saved_hf_token() -> str:
    """Remove persisted HF_TOKEN from `.env`, environment, and Hugging Face cache."""
    try:
        logout()
    except Exception:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        if tok_path.exists():
            tok_path.unlink(missing_ok=True)
    update_env_file({"HF_TOKEN": None}, ENV_FILE)
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    return "已清除本机保存的 Hugging Face Token。"


def get_default_model() -> str:
    """Return persisted default startup model alias or path."""
    val = os.environ.get("DEFAULT_MODEL") or read_env_file(ENV_FILE).get("DEFAULT_MODEL")
    if val and val.strip():
        return val.strip()
    return "dinov2-small-reg"


def is_auto_preload_enabled() -> bool:
    """Return whether startup auto-preload is enabled (defaults to True)."""
    raw = os.environ.get("AUTO_PRELOAD")
    if raw is None:
        raw = read_env_file(ENV_FILE).get("AUTO_PRELOAD", "1")
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def set_default_model(model_name: str, auto_preload: bool = True) -> Tuple[str, str]:
    """Persist default startup model & auto-preload flag into `.env`."""
    clean = (model_name or "").strip() or "dinov2-small-reg"
    flag = "1" if auto_preload else "0"
    update_env_file({"DEFAULT_MODEL": clean, "AUTO_PRELOAD": flag}, ENV_FILE)
    os.environ["DEFAULT_MODEL"] = clean
    os.environ["AUTO_PRELOAD"] = flag
    return clean, (
        f"✅ 已将 **`{clean}`** 设为启动默认模型"
        + ("（下次双击启动将自动预加载到显卡）" if auto_preload else "（已关闭启动自动预加载）")
        + f"，配置已保存到 `{ENV_FILE}`。"
    )


def set_runtime_preferences(hf_endpoint: str, auto_preload: bool) -> str:
    """Persist optional HF_ENDPOINT and AUTO_PRELOAD preferences into `.env`."""
    ep = (hf_endpoint or "").strip()
    flag = "1" if auto_preload else "0"
    update_env_file({"HF_ENDPOINT": ep if ep else None, "AUTO_PRELOAD": flag}, ENV_FILE)
    if ep:
        os.environ["HF_ENDPOINT"] = ep
    else:
        os.environ.pop("HF_ENDPOINT", None)
    os.environ["AUTO_PRELOAD"] = flag
    return f"✅ 运行配置已保存（镜像站：`{ep or '自动检测'}`，启动自动预加载：`{'开启' if auto_preload else '关闭'}`）。"


def _dir_has_complete_weights(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    has_cfg = (path / "config.json").exists()
    has_weights = any(
        path.glob(pat) for pat in ("*.safetensors", "pytorch_model*.bin", "model*.bin")
    )
    return has_cfg and has_weights


def get_cached_models_summary() -> Dict[str, Dict[str, str]]:
    """Scan local Hugging Face cache and return complete cached repos keyed by repo_id."""
    summary: Dict[str, Dict[str, str]] = {}
    try:
        cache_info = scan_cache_dir()
    except Exception:
        return summary

    for repo in cache_info.repos:
        if repo.repo_type != "model":
            continue
        # Pick newest complete revision containing config.json + weights
        best_rev = None
        for rev in sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True):
            if _dir_has_complete_weights(rev.snapshot_path):
                best_rev = rev
                break
        if best_rev is not None:
            summary[repo.repo_id] = {
                "size": repo.size_on_disk_str,
                "snapshot_dir": str(best_rev.snapshot_path),
            }
    return summary


def find_local_cached_snapshot(name_or_path: str) -> Optional[Path]:
    """Return local directory Path if model exists completely on disk or in HF cache."""
    resolved = resolve_model_id(name_or_path)
    if not resolved:
        return None
    direct = Path(resolved)
    if _dir_has_complete_weights(direct):
        return direct
    cached = get_cached_models_summary().get(resolved)
    if cached:
        p = Path(cached["snapshot_dir"])
        if _dir_has_complete_weights(p):
            return p
    return None


def build_model_ui_choices(
    cached_summary: Optional[Dict[str, Dict[str, str]]] = None,
    has_token: Optional[bool] = None,
) -> List[Tuple[str, str]]:
    """Build Gradio dropdown choices with live `[已缓存]` / `[可直接下载]` / `[需首次绑定 Token]` tags."""
    if cached_summary is None:
        cached_summary = get_cached_models_summary()
    if has_token is None:
        has_token = bool(get_active_hf_token())

    choices: List[Tuple[str, str]] = []
    for alias, base_label in MODEL_BASE_LABELS:
        repo_id = MODEL_PRESETS[alias]
        info = cached_summary.get(repo_id)
        if info is not None:
            tag = f" [已缓存 {info['size']} · 离线秒开]"
        elif is_gated_model_id(repo_id):
            tag = " [已授权 · 可直接下载]" if has_token else " [需先绑定 1 次 HF Token]"
        else:
            tag = " [免 Token · 可直接下载]"
        choices.append((f"{base_label}{tag}", alias))
    return choices


def download_model_to_cache(
    name_or_path: str,
    hf_token: Optional[str] = None,
) -> Path:
    """Download a Hugging Face model (DINOv2 / DINOv3) into local cache and return snapshot path."""
    bootstrap_runtime_env(auto_mirror=True)
    resolved = resolve_model_id(name_or_path)

    existing = find_local_cached_snapshot(resolved)
    if existing is not None:
        return existing

    tok = get_active_hf_token(hf_token)
    kwargs: Dict[str, object] = {}
    if tok:
        kwargs["token"] = tok

    try:
        local_dir = snapshot_download(repo_id=resolved, **kwargs)
        return Path(local_dir)
    except Exception as exc:
        msg = str(exc)
        is_gated = any(
            k in msg.lower()
            for k in ("gated", "401", "403", "unauthorized", "access to model", "token", "restricted")
        )
        if is_gated:
            if not tok:
                raise RuntimeError(
                    f"模型 `{resolved}` 属于 Meta DINOv3 受限仓库，尚未绑定 Hugging Face Token。\n"
                    f"请先完成一次性设置：\n"
                    f"  1) 访问 https://huggingface.co/{resolved} 点击 Agree 同意许可协议；\n"
                    f"  2) 在「DINOv3 一次性授权绑定」中粘贴你的 Read Token 并点「保存授权（永久生效）」；\n"
                    f"  3) 以后所有 DINOv3 模型均可一键直接下载，无需再填！"
                ) from exc
            raise RuntimeError(
                f"当前已登录 Token，但尚未获得模型 `{resolved}` 的下载权限（403 Gated Repo）。\n"
                f"请用同一个 Hugging Face 账号打开：https://huggingface.co/{resolved}\n"
                f"点击 **Agree / Request Access**（通常自动秒通过），几分钟后再点击「下载 / 立即加载所选模型」即可直接下载！\n"
                f"原始错误：{exc}"
            ) from exc
        raise RuntimeError(f"下载模型 `{resolved}` 失败：{exc}") from exc
