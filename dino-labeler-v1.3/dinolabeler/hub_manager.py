"""Persistent Hugging Face auth, .env config, local cache detection, and model download manager.

Design goals:
- ModelScope-first for gated Meta DINOv3 repos: download token-free from ModelScope into
  `models/`, falling back to Hugging Face (with optional persisted HF_TOKEN) when unavailable.
- Configure HF_TOKEN once (optional, Web UI / `.env` / CLI) -> persisted to BOTH
  `ENV_FILE` AND the standard Hugging Face token file (`~/.cache/huggingface/token`),
  so DINO-Labeler, CLI (`run_cli.py`), and sibling DINO-Track all work seamlessly forever.
- Offline-first cache detection: any model with a complete local snapshot (HF cache,
  managed `models/` dir, registered local dir, or explicit local path) loads directly
  from disk without network calls or re-authentication.
- Startup default model persistence (`DEFAULT_MODEL`, `AUTO_PRELOAD`) so launching the app
  automatically preloads the user's preferred DINOv2 / DINOv3 model into GPU memory.
"""

from __future__ import annotations

import importlib.util
import json
import os
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from huggingface_hub import HfApi, get_token, login, logout, scan_cache_dir, snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
SIBLING_TRACKER_ENV_FILE = Path(r"D:\dino-tracker\.env")
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_SOURCE_LABELS: Dict[str, str] = {
    "hf_cache": "HF 缓存",
    "modelscope": "ModelScope",
    "local": "本地目录",
}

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
        f"✅ Hugging Face Token 已永久保存{verify_note}。\n"
        f"- 凭证位置：`{ENV_FILE}` 及本机全局 Hugging Face 缓存（本机其他 DINO 工具自动生效）\n"
        f"- DINOv3 默认从 ModelScope 免 Token 下载；保存 Token 后会作为 Hugging Face 回退通道（需先在模型页点 Agree）。"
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
        next(path.glob(pat), None) is not None for pat in ("*.safetensors", "pytorch_model*.bin", "model*.bin")
    )
    return has_cfg and has_weights


def _repo_slug(repo_id: str) -> str:
    return repo_id.strip().replace("/", "--").replace("\\", "--")


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024**3:
        return f"{num_bytes / 1024**3:.2f} GB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / 1024**2:.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes} B"


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for child in path.rglob("*"):
            try:
                if child.is_file():
                    total += child.stat().st_size
            except OSError:
                continue
    except OSError:
        pass
    return total


def _read_config_name_or_path(model_dir: Path) -> str:
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        return str(cfg.get("_name_or_path") or "").strip()
    except Exception:
        return ""


def _infer_repo_id(model_dir: Path, slug_map: Optional[Dict[str, str]] = None) -> str:
    if slug_map is None:
        slug_map = {_repo_slug(rid): rid for rid in MODEL_PRESETS.values()}
    if model_dir.name in slug_map:
        return slug_map[model_dir.name]
    known = set(slug_map.values())
    config_name = _read_config_name_or_path(model_dir)
    if config_name:
        resolved = resolve_model_id(config_name)
        if resolved in known:
            return resolved
        if "/" in resolved and not Path(resolved).exists():
            return resolved
    if "--" in model_dir.name:
        return model_dir.name.replace("--", "/")
    return ""


def is_modelscope_available() -> bool:
    """Return True when the optional ModelScope SDK can be imported."""
    try:
        return importlib.util.find_spec("modelscope") is not None
    except (ImportError, ValueError):
        return False


def _registry_file() -> Path:
    return MODELS_DIR / "registry.json"


def read_model_registry() -> Dict[str, str]:
    """Read user-registered `{repo_id: local_dir}` bindings (tolerant to missing/corrupt file)."""
    path = _registry_file()
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): str(v)
        for k, v in raw.items()
        if isinstance(k, str) and isinstance(v, str) and v.strip()
    }


def _write_model_registry(registry: Dict[str, str]) -> None:
    path = _registry_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def register_local_model(model: str, local_dir: str) -> Dict[str, str]:
    """Validate a local model directory and bind it to a preset alias / repo id."""
    raw = (local_dir or "").strip().strip('"')
    if not raw:
        raise ValueError("请填写本地模型目录路径。")
    path = Path(raw).expanduser()
    if not path.is_dir():
        raise ValueError(f"目录不存在：{path}")
    if not _dir_has_complete_weights(path):
        raise ValueError(
            f"目录 `{path}` 缺少 config.json 或权重文件（*.safetensors / pytorch_model*.bin）。"
        )
    repo = resolve_model_id(model) if (model or "").strip() else ""
    if not repo:
        config_name = _read_config_name_or_path(path)
        if config_name:
            repo = resolve_model_id(config_name)
        if not repo:
            repo = _infer_repo_id(path)
    if not repo:
        raise ValueError("无法从目录推断对应的模型，请先选择要绑定的模型。")
    resolved_path = str(path.resolve())
    registry = read_model_registry()
    registry[repo] = resolved_path
    _write_model_registry(registry)
    return {"repo_id": repo, "path": resolved_path}


def forget_local_model(model: str) -> bool:
    """Remove a previously registered local model directory binding."""
    repo = resolve_model_id((model or "").strip())
    registry = read_model_registry()
    if repo not in registry:
        return False
    registry.pop(repo)
    _write_model_registry(registry)
    return True


def get_cached_models_summary() -> Dict[str, Dict[str, str]]:
    """Scan HF cache, managed ModelScope dir and local registry; key by repo_id."""
    summary: Dict[str, Dict[str, str]] = {}

    # 1) Standard Hugging Face cache
    try:
        cache_info = scan_cache_dir()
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
                    "source": "hf_cache",
                }
    except Exception:
        pass

    # 2) Managed model directory (ModelScope downloads live here)
    slug_map = {_repo_slug(rid): rid for rid in MODEL_PRESETS.values()}
    if MODELS_DIR.is_dir():
        try:
            children = sorted(MODELS_DIR.iterdir())
        except OSError:
            children = []
        for sub in children:
            if not sub.is_dir() or not _dir_has_complete_weights(sub):
                continue
            repo_id = _infer_repo_id(sub, slug_map)
            if repo_id:
                summary[repo_id] = {
                    "size": _format_size(_dir_size_bytes(sub)),
                    "snapshot_dir": str(sub),
                    "source": "modelscope",
                }

    # 3) User-registered local directories (explicit import wins)
    for repo_id, path_str in read_model_registry().items():
        p = Path(path_str)
        if _dir_has_complete_weights(p):
            summary[repo_id] = {
                "size": _format_size(_dir_size_bytes(p)),
                "snapshot_dir": str(p),
                "source": "local",
            }
    return summary


def find_local_cached_snapshot(name_or_path: str) -> Optional[Path]:
    """Return local directory Path if model exists completely on disk or in any local store."""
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


def get_model_catalog() -> List[Dict[str, object]]:
    """Return every preset model with cached/local/gated status for UI display."""
    summary = get_cached_models_summary()
    ms_ready = is_modelscope_available()
    rows: List[Dict[str, object]] = []
    for alias, base_label in MODEL_BASE_LABELS:
        repo_id = MODEL_PRESETS[alias]
        info = summary.get(repo_id)
        source = str(info["source"]) if info else ""
        rows.append(
            {
                "alias": alias,
                "label": base_label,
                "repo_id": repo_id,
                "gated": is_gated_model_id(repo_id),
                "cached": info is not None,
                "size": str(info["size"]) if info else "",
                "path": str(info["snapshot_dir"]) if info else "",
                "source": source,
                "source_label": MODEL_SOURCE_LABELS.get(source, ""),
                "modelscope_available": ms_ready,
            }
        )
    return rows


def get_model_manager_info() -> Dict[str, object]:
    """Aggregate catalog, download options and auth state for the model manager UI."""
    bootstrap_runtime_env(auto_mirror=False)
    return {
        "models": get_model_catalog(),
        "models_dir": str(MODELS_DIR),
        "modelscope_available": is_modelscope_available(),
        "auth": get_hf_auth_status(verify_online=False),
    }


def build_model_ui_choices(
    cached_summary: Optional[Dict[str, Dict[str, str]]] = None,
    has_token: Optional[bool] = None,
) -> List[Tuple[str, str]]:
    """Build Gradio dropdown choices with live `[已缓存]` / `[可直接下载]` / `[需安装或绑定]` tags."""
    if cached_summary is None:
        cached_summary = get_cached_models_summary()
    if has_token is None:
        has_token = bool(get_active_hf_token())
    ms_ready = is_modelscope_available()

    choices: List[Tuple[str, str]] = []
    for alias, base_label in MODEL_BASE_LABELS:
        repo_id = MODEL_PRESETS[alias]
        info = cached_summary.get(repo_id)
        if info is not None:
            tag = f" [已缓存 {info['size']} · 离线秒开]"
        elif is_gated_model_id(repo_id):
            if ms_ready:
                tag = " [免 Token · ModelScope 可下载]"
            elif has_token:
                tag = " [已授权 · HF 可直接下载]"
            else:
                tag = " [需安装 modelscope 或绑定 HF Token]"
        else:
            tag = " [免 Token · 可直接下载]"
        choices.append((f"{base_label}{tag}", alias))
    return choices


def _notify(progress_cb: Optional[Callable[[str], None]], message: str) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(message)
    except Exception:
        pass


def _modelscope_snapshot_download(repo_id: str, local_dir: Path) -> str:
    try:
        from modelscope import snapshot_download as ms_snapshot_download
    except Exception as exc:
        raise RuntimeError(
            "未安装 modelscope（可执行 `pip install modelscope` 后重试，或改用 HF Token 下载）。"
        ) from exc
    local_dir.mkdir(parents=True, exist_ok=True)
    return str(ms_snapshot_download(repo_id, local_dir=str(local_dir)))


def _download_from_modelscope(
    repo_id: str,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    target = MODELS_DIR / _repo_slug(repo_id)
    _notify(progress_cb, f"通过 ModelScope 下载 `{repo_id}`（免 Token）…")
    try:
        returned = _modelscope_snapshot_download(repo_id, target)
    except Exception as exc:
        raise RuntimeError(str(exc) or type(exc).__name__) from exc
    result = Path(returned) if returned else target
    if _dir_has_complete_weights(target):
        _notify(progress_cb, f"ModelScope 下载完成：{target}")
        return target
    if result != target and _dir_has_complete_weights(result):
        _notify(progress_cb, f"ModelScope 下载完成：{result}")
        return result
    raise RuntimeError(f"下载结束但目录 `{target}` 缺少 config.json 或权重文件。")


def _hf_error_message(repo_id: str, token: Optional[str], exc: Exception) -> str:
    msg = str(exc)
    lowered = msg.lower()
    is_gated = any(
        k in lowered
        for k in (
            "gated",
            "401",
            "403",
            "unauthorized",
            "access to model",
            "restricted",
            "requires authentication",
        )
    )
    if is_gated:
        if not token:
            return (
                f"`{repo_id}` 属于受限仓库且未绑定 Hugging Face Token。"
                f"可改用 ModelScope 免 Token 下载；或访问 https://huggingface.co/{repo_id} 点击 Agree "
                f"后在「HF Token（可选）」中绑定 Read Token。"
            )
        return (
            f"当前 Token 尚未获得 `{repo_id}` 下载权限（403 Gated Repo）。请用同一 Hugging Face 账号打开 "
            f"https://huggingface.co/{repo_id} 点击 Agree / Request Access 后重试。原始错误：{msg}"
        )
    return f"下载失败：{msg}"


def _download_from_hf(
    repo_id: str,
    token: Optional[str],
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    _notify(progress_cb, f"通过 Hugging Face 下载 `{repo_id}`…")
    kwargs: Dict[str, object] = {}
    if token:
        kwargs["token"] = token
    try:
        local_dir = snapshot_download(repo_id=repo_id, **kwargs)
    except Exception as exc:
        raise RuntimeError(_hf_error_message(repo_id, token, exc)) from exc
    path = Path(local_dir)
    if not _dir_has_complete_weights(path):
        raise RuntimeError(f"下载结束但目录 `{path}` 缺少 config.json 或权重文件。")
    return path


def download_model_to_cache(
    name_or_path: str,
    hf_token: Optional[str] = None,
    prefer_source: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Download a DINOv2 / DINOv3 model into local storage and return its snapshot path.

    DINOv3 gated repos try ModelScope first (token-free) and fall back to Hugging Face;
    DINOv2 repos try Hugging Face first (user cache) and fall back to ModelScope.
    """
    bootstrap_runtime_env(auto_mirror=True)
    resolved = resolve_model_id(name_or_path)
    if not resolved:
        raise RuntimeError("模型名称为空。")
    if prefer_source not in (None, "auto", "modelscope", "hf"):
        raise ValueError("未知的下载源。")

    existing = find_local_cached_snapshot(resolved)
    if existing is not None:
        return existing

    direct = Path(resolved)
    if direct.exists():
        raise RuntimeError(f"本地模型目录 `{direct}` 缺少 config.json 或权重文件，无法加载。")

    gated = is_gated_model_id(resolved)
    if prefer_source in ("modelscope", "hf"):
        order = [prefer_source, "hf" if prefer_source == "modelscope" else "modelscope"]
    else:
        order = ["modelscope", "hf"] if gated else ["hf", "modelscope"]

    tok = get_active_hf_token(hf_token)
    failures: List[str] = []
    for source in order:
        try:
            if source == "modelscope":
                return _download_from_modelscope(resolved, progress_cb)
            return _download_from_hf(resolved, tok, progress_cb)
        except Exception as exc:
            label = "ModelScope" if source == "modelscope" else "Hugging Face"
            failures.append(f"{label}：{exc}")

    lines = [f"模型 `{resolved}` 下载失败，已尝试全部可用途径："]
    lines.extend(f"- {item}" for item in failures)
    if gated:
        lines.append(
            "建议：DINOv3 优先使用 ModelScope（免 Token）；若 ModelScope 不可用，请在 Hugging Face 官网点 Agree "
            "后通过「HF Token（可选）」绑定 Read Token 回退下载。"
        )
    raise RuntimeError("\n".join(lines))
