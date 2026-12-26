"""Unified DINOv3 / DINOv2 dense patch feature extractor for DINO-Labeler.

Supports:
- Meta DINOv2-with-registers (Small / Base / Large — zero-gate out of the box)
- Meta DINOv3 ViT models (ViT-S/16, ViT-S+/16, ViT-B/16, ViT-L/16, SAT-493M)
- Meta DINOv3 ConvNeXt models (Tiny, Small, Base)
- Local Hugging Face checkpoint directories
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel

from .hub_manager import (
    MODEL_PRESETS,
    bootstrap_runtime_env,
    download_model_to_cache,
    find_local_cached_snapshot,
    get_active_hf_token,
    resolve_model_id,
)

DEFAULT_IMAGENET_MEAN = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DenseFeatureOutput:
    """Normalized dense spatial feature map for a single image."""

    features: torch.Tensor  # (H_p, W_p, C), L2-normalized float32 on backbone device
    grid_h: int
    grid_w: int
    orig_h: int
    orig_w: int
    resized_h: int
    resized_w: int
    infer_ms: float


class DINOBackbone:
    """Aspect-ratio-preserving dense feature extractor for DINOv3 and DINOv2."""

    def __init__(
        self,
        model_name: str = "dinov2-small-reg",
        device: Optional[str] = None,
        use_fp16: bool = True,
        hf_token: Optional[str] = None,
    ) -> None:
        bootstrap_runtime_env(auto_mirror=True)
        self.model_alias = model_name
        self.model_id = resolve_model_id(model_name)
        self.hf_token = get_active_hf_token(hf_token)
        self.loaded_from_cache: bool = False
        self.resolved_local_path: Optional[str] = None

        if device is None or device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        if self.use_fp16:
            self.autocast_dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
        else:
            self.autocast_dtype = torch.float32

        self.processor = None
        self.model = None
        self.mean = torch.tensor(DEFAULT_IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(DEFAULT_IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.stride: int = 14
        self.num_register_tokens: int = 0
        self.is_convnext: bool = False

        self._load_model()

    def _load_model(self) -> None:
        # Offline-first fast path: resolve local cache / managed dir / registered local dir first.
        cached_dir = find_local_cached_snapshot(self.model_id)
        if cached_dir is None:
            # Route through the multi-source downloader (DINOv3: ModelScope first, HF fallback).
            try:
                cached_dir = download_model_to_cache(self.model_id, hf_token=self.hf_token)
            except Exception as exc:
                raise RuntimeError(
                    f"模型 '{self.model_id}' 尚未缓存且自动下载失败。\n{exc}\n"
                    "提示：可在主界面「推理设置 → 模型管理」一键下载（DINOv3 走 ModelScope 免 Token），"
                    "或导入已下载好的本地模型目录。"
                ) from exc
        load_target = str(cached_dir)
        load_kwargs = {"local_files_only": True}
        self.loaded_from_cache = True
        self.resolved_local_path = load_target

        try:
            try:
                self.processor = AutoImageProcessor.from_pretrained(load_target, **load_kwargs)
                mean = getattr(self.processor, "image_mean", DEFAULT_IMAGENET_MEAN)
                std = getattr(self.processor, "image_std", DEFAULT_IMAGENET_STD)
                self.mean = torch.tensor(mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
                self.std = torch.tensor(std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
            except Exception:
                pass

            self.model = AutoModel.from_pretrained(load_target, **load_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"加载模型 '{self.model_id}' 失败（本地目录：{load_target}）。\n"
                f"请确认目录内包含完整的 config.json 与权重文件，或删除该目录后重新下载。\n原始错误: {exc}"
            ) from exc

        self.model.eval().to(self.device)

        cfg = self.model.config
        model_type = str(getattr(cfg, "model_type", "")).lower()
        self.is_convnext = "convnext" in model_type or "convnext" in self.model_id.lower()
        self.num_register_tokens = int(getattr(cfg, "num_register_tokens", 0) or 0)

        if self.is_convnext:
            self.stride = 32
        else:
            patch_size = getattr(cfg, "patch_size", 16)
            if isinstance(patch_size, (tuple, list)):
                patch_size = patch_size[0]
            self.stride = int(patch_size)

    def _compute_resized_hw(self, orig_h: int, orig_w: int, input_size: int) -> Tuple[int, int]:
        """Compute aspect-ratio-preserving (H, W) aligned to model patch stride."""
        input_size = max(int(input_size), self.stride * 4)
        scale = input_size / float(max(orig_h, orig_w))
        raw_h = max(self.stride * 4, int(round(orig_h * scale)))
        raw_w = max(self.stride * 4, int(round(orig_w * scale)))
        new_h = max(self.stride * 4, int(round(raw_h / self.stride)) * self.stride)
        new_w = max(self.stride * 4, int(round(raw_w / self.stride)) * self.stride)
        return new_h, new_w

    def _parse_spatial_tokens(
        self, last_hidden_state: torch.Tensor, new_h: int, new_w: int
    ) -> Tuple[torch.Tensor, int, int]:
        """Convert model `last_hidden_state` into a (H_p, W_p, C) spatial tensor."""
        if last_hidden_state.ndim == 4:
            feat = last_hidden_state[0].permute(1, 2, 0).contiguous()
            return feat, feat.shape[0], feat.shape[1]

        if last_hidden_state.ndim != 3:
            raise ValueError(f"Unsupported last_hidden_state ndim={last_hidden_state.ndim}")

        tokens = last_hidden_state[0]
        n_total, dim = tokens.shape
        expected_h = new_h // self.stride
        expected_w = new_w // self.stride
        expected_patches = expected_h * expected_w

        if n_total == 1 + self.num_register_tokens + expected_patches:
            patch_tokens = tokens[1 + self.num_register_tokens :]
            return patch_tokens.reshape(expected_h, expected_w, dim), expected_h, expected_w

        if n_total == 1 + expected_patches:
            patch_tokens = tokens[1:]
            return patch_tokens.reshape(expected_h, expected_w, dim), expected_h, expected_w

        if n_total == expected_patches:
            return tokens.reshape(expected_h, expected_w, dim), expected_h, expected_w

        for prefix in (1 + self.num_register_tokens, 1, 0):
            rem = n_total - prefix
            if rem <= 0:
                continue
            aspect = new_w / max(float(new_h), 1.0)
            est_h = max(1, int(round(math.sqrt(rem / max(aspect, 1e-6)))))
            for cand_h in range(max(1, est_h - 4), est_h + 5):
                if rem % cand_h == 0:
                    cand_w = rem // cand_h
                    return tokens[prefix:].reshape(cand_h, cand_w, dim), cand_h, cand_w

        raise RuntimeError(
            f"无法解析 DINO 空间特征形状: tokens={tokens.shape}, "
            f"resized=({new_h}, {new_w}), stride={self.stride}, registers={self.num_register_tokens}"
        )

    def extract_dense_features(self, frame_bgr: np.ndarray, input_size: int = 672) -> DenseFeatureOutput:
        """Extract L2-normalized dense spatial features from an OpenCV BGR uint8 image."""
        if frame_bgr is None or frame_bgr.ndim != 3:
            raise ValueError("Input image must be a HxWx3 BGR numpy array.")

        orig_h, orig_w = frame_bgr.shape[:2]
        new_h, new_w = self._compute_resized_hw(orig_h, orig_w, input_size)

        t0 = time.perf_counter()

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(frame_rgb).to(device=self.device, dtype=torch.float32)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0) / 255.0
        if (orig_h, orig_w) != (new_h, new_w):
            tensor = F.interpolate(tensor, size=(new_h, new_w), mode="bilinear", align_corners=False)
        tensor = (tensor - self.mean) / self.std

        with torch.inference_mode():
            if self.use_fp16:
                with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
                    outputs = self.model(pixel_values=tensor)
            else:
                outputs = self.model(pixel_values=tensor)

            spatial_feat, grid_h, grid_w = self._parse_spatial_tokens(
                outputs.last_hidden_state, new_h, new_w
            )
            spatial_feat = F.normalize(spatial_feat.float(), p=2, dim=-1)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        return DenseFeatureOutput(
            features=spatial_feat,
            grid_h=grid_h,
            grid_w=grid_w,
            orig_h=orig_h,
            orig_w=orig_w,
            resized_h=new_h,
            resized_w=new_w,
            infer_ms=infer_ms,
        )

    @property
    def info(self) -> Dict[str, object]:
        return {
            "model_alias": self.model_alias,
            "model_id": self.model_id,
            "device": str(self.device),
            "fp16": self.use_fp16,
            "stride": self.stride,
            "num_register_tokens": self.num_register_tokens,
            "is_convnext": self.is_convnext,
            "loaded_from_cache": self.loaded_from_cache,
        }
