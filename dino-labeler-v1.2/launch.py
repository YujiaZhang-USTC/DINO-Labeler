"""Zero-config single-entry Python bootstrapper for DINO-Labeler.

Features:
1. Automatically loads `.env` (`HF_TOKEN`, `HF_ENDPOINT`, `DEFAULT_MODEL`, `AUTO_PRELOAD`)
   plus standard Hugging Face CLI credentials (`~/.cache/huggingface/token`).
2. Smart environment reuse: checks local `.venv`, then `D:\\dino-tracker\\.venv`
   (zero redundant PyTorch CUDA downloads!), and falls back to creating a standalone `.venv`.
3. Auto-detects Hugging Face connectivity and enables hf-mirror when needed.
4. Launches the Gradio Auto-Labeling Workbench (which auto-preloads the default model to GPU).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_VENV_DIR = PROJECT_ROOT / ".venv"
LOCAL_VENV_PY = LOCAL_VENV_DIR / "Scripts" / "python.exe"
SIBLING_DINO_VENV_PY = Path(r"D:\dino-tracker\.venv\Scripts\python.exe")
SIBLING_TRACKER_ENV = Path(r"D:\dino-tracker\.env")
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"
ENV_FILE = PROJECT_ROOT / ".env"


def _parse_env_file(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            out[k] = v
    return out


def load_optional_env(env: Dict[str, str]) -> None:
    merged = _parse_env_file(SIBLING_TRACKER_ENV)
    merged.update(_parse_env_file(ENV_FILE))
    for k, v in merged.items():
        if v and not env.get(k):
            env[k] = v

    # Inherit standard Hugging Face CLI token file if present
    if not (env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN")):
        tok_file = Path.home() / ".cache" / "huggingface" / "token"
        if tok_file.exists():
            tok = tok_file.read_text(encoding="utf-8", errors="ignore").strip()
            if tok:
                env["HF_TOKEN"] = tok


def is_url_reachable(url: str, timeout: float = 3.0) -> bool:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "DINO-Labeler/1.0"})
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except Exception:
        return False


def has_nvidia_gpu() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    res = subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return res.returncode == 0


def run_cmd(cmd: List[str], env: Dict[str, str], check: bool = True) -> int:
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    if check and res.returncode != 0:
        raise RuntimeError(f"命令执行失败 (exit={res.returncode}): {' '.join(cmd)}")
    return res.returncode


def deps_installed(py_exe: Path, env: Dict[str, str]) -> bool:
    check_code = "import torch, torchvision, transformers, gradio, cv2, scipy, tqdm, yaml, huggingface_hub, fastapi, uvicorn; assert int(gradio.__version__.split('.')[0]) >= 6"
    res = subprocess.run(
        [str(py_exe), "-c", check_code],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return res.returncode == 0


def modelscope_installed(py_exe: Path, env: Dict[str, str]) -> bool:
    res = subprocess.run(
        [str(py_exe), "-c", "import modelscope"],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return res.returncode == 0


def ensure_modelscope(py_exe: Path, env: Dict[str, str]) -> None:
    """Install the optional ModelScope SDK used for token-free DINOv3 downloads."""
    if modelscope_installed(py_exe, env):
        return
    if not is_url_reachable("https://pypi.tuna.tsinghua.edu.cn/simple/", timeout=2.5) and not is_url_reachable(
        "https://pypi.org/simple/", timeout=2.5
    ):
        print("[提示] 未安装 modelscope 且当前无法访问 PyPI：DINOv3 可在联网后执行 pip install modelscope，或回退使用 HF Token。")
        return
    print("[依赖] 正在补装 ModelScope SDK（DINOv3 免 Token 下载所需）...")
    mirror_args: List[str] = []
    if not is_url_reachable("https://pypi.org/simple/", timeout=3.0):
        mirror_args = ["-i", "https://pypi.tuna.tsinghua.edu.cn/simple"]
    run_cmd([str(py_exe), "-m", "pip", "install", "modelscope", *mirror_args], env=env, check=False)


def select_or_create_python(env: Dict[str, str]) -> Path:
    if env.get("USE_SYSTEM_PYTHON") == "1":
        print(f"[环境] 使用当前系统 Python: {sys.executable}")
        return Path(sys.executable)

    if LOCAL_VENV_PY.exists():
        return LOCAL_VENV_PY

    if env.get("FORCE_LOCAL_VENV") != "1" and SIBLING_DINO_VENV_PY.exists():
        if deps_installed(SIBLING_DINO_VENV_PY, env):
            print(f"[环境] 检测到已就绪的 DINO-Track 虚拟环境，直接复用（免重复下载 PyTorch）: {SIBLING_DINO_VENV_PY}")
            return SIBLING_DINO_VENV_PY

    print(f"[环境] 首次运行，正在创建独立虚拟环境: {LOCAL_VENV_DIR} ...")
    rc = run_cmd([sys.executable, "-m", "venv", str(LOCAL_VENV_DIR)], env=env, check=False)
    if rc == 0 and LOCAL_VENV_PY.exists():
        return LOCAL_VENV_PY

    print(f"[提示] 创建 .venv 失败，回退直接使用当前 Python: {sys.executable}")
    return Path(sys.executable)


def install_dependencies(py_exe: Path, env: Dict[str, str]) -> None:
    print("\n[依赖] 正在自动安装运行环境（仅首次需要，之后秒开）...")
    use_tuna = not is_url_reachable("https://pypi.org/simple/", timeout=3.0)
    pip_mirror_args: List[str] = ["-i", "https://pypi.tuna.tsinghua.edu.cn/simple"] if use_tuna else []
    if use_tuna:
        print("[网络] 检测到 PyPI 访问受限，自动切换清华镜像源加速安装...")

    run_cmd(
        [str(py_exe), "-m", "pip", "install", "--upgrade", "pip", *pip_mirror_args], env=env, check=False
    )

    if has_nvidia_gpu():
        print("[GPU] 检测到 NVIDIA 显卡，优先安装 CUDA 版 PyTorch...")
        rc = run_cmd(
            [
                str(py_exe),
                "-m",
                "pip",
                "install",
                "torch",
                "torchvision",
                "--index-url",
                "https://download.pytorch.org/whl/cu124",
            ],
            env=env,
            check=False,
        )
        if rc != 0:
            run_cmd(
                [str(py_exe), "-m", "pip", "install", "torch", "torchvision", *pip_mirror_args], env=env
            )
    else:
        run_cmd([str(py_exe), "-m", "pip", "install", "torch", "torchvision", *pip_mirror_args], env=env)

    run_cmd([str(py_exe), "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE), *pip_mirror_args], env=env)


def configure_hf_endpoint_automatically(env: Dict[str, str]) -> None:
    if env.get("HF_ENDPOINT") or env.get("HF_HUB_OFFLINE") == "1":
        return
    if not is_url_reachable("https://huggingface.co", timeout=3.0):
        env["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("[网络] 已自动启用 Hugging Face 镜像站: https://hf-mirror.com")


def main() -> int:
    parser = argparse.ArgumentParser(description="DINO-Labeler Launcher")
    parser.add_argument("--no-launch", action="store_true", help="仅完成环境检查，不启动 Web 界面")
    args = parser.parse_args()

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    load_optional_env(env)

    py_exe = select_or_create_python(env)
    if not deps_installed(py_exe, env):
        install_dependencies(py_exe, env)
    else:
        print("[环境] 所有依赖已就绪，跳过安装。")
    ensure_modelscope(py_exe, env)

    configure_hf_endpoint_automatically(env)

    if args.no_launch:
        return 0

    default_model = env.get("DEFAULT_MODEL", "dinov2-small-reg")
    has_tok = bool(env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN"))
    print(
        "[授权] Hugging Face Token: "
        + ("已永久绑定（可选回退通道）" if has_tok else "未绑定（DINOv3 默认走 ModelScope 免 Token 下载）")
    )
    print(f"[模型] 启动默认模型: {default_model}（启动后自动预加载到显卡）")
    print("\n[启动] 正在启动 DINO-Labeler 工作台，浏览器即将自动打开...")
    print("[提示] 关闭此窗口即可停止服务。\n")
    return subprocess.call(
        [str(py_exe), str(PROJECT_ROOT / "app_gradio.py")], cwd=str(PROJECT_ROOT), env=env
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as exc:
        print(f"\n[错误] 启动失败: {exc}")
        sys.exit(1)
