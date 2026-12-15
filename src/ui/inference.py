from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.data.pytorch_dataset import IMAGENET_MEAN, IMAGENET_STD
from src.evaluation.evaluate_model import upsample_density_map
from src.models import load_checkpoint, predict_density
from src.models.csrnet import DOWNSAMPLE_FACTOR


def preprocess_rgb(img_rgb: np.ndarray) -> np.ndarray:
    arr = img_rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))[np.newaxis, ...].astype(np.float32)


def find_model_paths(project_root: Path, part: str) -> dict[str, Path]:
    base = project_root / "checkpoints" / part
    found: dict[str, Path] = {}
    pth = base / f"csrnet_{part}_best.pth"
    onnx_p = base / f"csrnet_{part}_best.onnx"
    if pth.is_file():
        found["pth"] = pth
    if onnx_p.is_file():
        found["onnx"] = onnx_p
    return found


def predict_with_pytorch(img_rgb: np.ndarray, ckpt_path: Path, device: str = "cpu") -> tuple[np.ndarray, float, float]:
    import torch

    model, _ = load_checkpoint(ckpt_path, device=device)
    tensor = torch.from_numpy(preprocess_rgb(img_rgb))
    t0 = time.perf_counter()
    pred_ds, pred_count = predict_density(model, tensor, clamp_negative=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pred_full = upsample_density_map(pred_ds.numpy(), img_rgb.shape[:2])
    return pred_full, pred_count, elapsed_ms


def predict_with_onnx(img_rgb: np.ndarray, onnx_path: Path) -> tuple[np.ndarray, float, float]:
    import onnxruntime as ort

    x = preprocess_rgb(img_rgb)
    h, w = x.shape[-2:]
    pad_h = (-h) % DOWNSAMPLE_FACTOR
    pad_w = (-w) % DOWNSAMPLE_FACTOR
    if pad_h or pad_w:
        x = np.pad(x, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="constant")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    (out,) = session.run(["density"], {"image": x})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # clamp negatives and crop padded region
    out_map = np.maximum(out[0, 0], 0.0)
    out_h = max(1, -(-h // DOWNSAMPLE_FACTOR))
    out_w = max(1, -(-w // DOWNSAMPLE_FACTOR))
    out_map = out_map[:out_h, :out_w]

    pred_count = float(out_map.sum())
    pred_full = upsample_density_map(out_map, img_rgb.shape[:2])
    return pred_full, pred_count, elapsed_ms
