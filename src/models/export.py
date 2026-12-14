"""Export CSRNet in format ONNX (livrabil Sprint 2: model .pth / .onnx).

Dependente optionale: `onnx` (export) si `onnxruntime` (verificare numerica).
"""

from __future__ import annotations

from pathlib import Path

import warnings

import numpy as np
import torch

from .csrnet import CSRNet, DOWNSAMPLE_FACTOR

DEFAULT_OPSET = 17


def export_onnx(
    model: CSRNet,
    path: str | Path,
    opset_version: int = DEFAULT_OPSET,
    example_hw: tuple[int, int] = (256, 256),
    verify: bool = True,
    atol: float = 1e-3,
) -> Path:
    """Exporta modelul in ONNX cu batch/inaltime/latime dinamice.

    Intrarea (`image`) este (B, 3, H, W) normalizata ImageNet, cu H si W multipli de 8;
    iesirea (`density`) este (B, 1, H/8, W/8). Numarul de persoane = suma iesirii.

    Daca `verify=True` si `onnxruntime` este instalat, compara iesirea ONNX cu cea PyTorch
    pe doua rezolutii diferite (inclusiv una diferita de cea de export) si ridica
    `RuntimeError` daca diferenta maxima depaseste `atol`.
    Modelul este restaurat in modul anterior (train/eval) dupa export.
    """
    h, w = example_hw
    if h % DOWNSAMPLE_FACTOR or w % DOWNSAMPLE_FACTOR:
        raise ValueError(f"example_hw trebuie sa fie multiplu de {DOWNSAMPLE_FACTOR}; primit {example_hw}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        dummy = torch.randn(1, 3, h, w, device=device)
        with torch.no_grad(), warnings.catch_warnings():
            # Exportorul TorchScript (dynamo=False) este cel stabil cu axe dinamice H/W;
            # ascundem doar avertismentul de depreciere, nu si erorile.
            warnings.simplefilter("ignore", DeprecationWarning)
            torch.onnx.export(
                model,
                dummy,
                str(path),
                input_names=["image"],
                output_names=["density"],
                dynamic_axes={
                    "image": {0: "batch", 2: "height", 3: "width"},
                    "density": {0: "batch", 2: "height_ds", 3: "width_ds"},
                },
                opset_version=opset_version,
                dynamo=False,
            )
        if verify:
            _verify_against_pytorch(model, path, atol=atol, shapes=[(h, w), (h + 32, w + 48)])
    finally:
        model.train(was_training)
    return path


def _verify_against_pytorch(
    model: CSRNet,
    onnx_path: Path,
    atol: float,
    shapes: list[tuple[int, int]],
) -> None:
    try:
        import onnxruntime as ort
    except ImportError:  # pragma: no cover - dependenta optionala
        return

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    device = next(model.parameters()).device
    for h, w in shapes:
        x = torch.randn(2, 3, h, w)
        with torch.no_grad():
            expected = model(x.to(device)).cpu().numpy()
        (got,) = session.run(["density"], {"image": x.numpy()})
        if got.shape != expected.shape:
            raise RuntimeError(f"Forma ONNX {got.shape} != PyTorch {expected.shape} pentru intrare {(h, w)}")
        diff = float(np.max(np.abs(got - expected)))
        if diff > atol:
            raise RuntimeError(f"Diferenta ONNX vs PyTorch {diff:.3e} > {atol} pentru intrare {(h, w)}")
