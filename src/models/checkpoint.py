"""Salvare/incarcare checkpoint-uri (.pth) pentru CSRNet.

Formatul este un dict: {"model_state", "model_config", "epoch", "metrics", "optimizer_state"?}.
Este folosit atat de scriptul de antrenare, cat si de aplicatia Streamlit (inferenta).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .csrnet import CSRNet


def save_checkpoint(
    path: str | Path,
    model: CSRNet,
    epoch: int = 0,
    metrics: dict[str, float] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> Path:
    """Salveaza modelul (+ optional optimizerul) si creeaza directorul tinta daca lipseste."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state": model.state_dict(),
        "model_config": model.get_config(),
        "epoch": int(epoch),
        "metrics": dict(metrics or {}),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[CSRNet, dict[str, Any]]:
    """Reconstruieste un `CSRNet` din checkpoint si il pune in modul eval.

    Returns: (model, info) unde info contine `epoch` si `metrics`.
    Accepta si un state_dict "gol" (salvat direct cu `torch.save(model.state_dict())`),
    util daca colegul salveaza checkpoint-ul in formatul simplu.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint inexistent: {path}")
    payload = torch.load(path, map_location=device, weights_only=True)

    state = payload["model_state"] if "model_state" in payload else payload
    # Tolereaza prefixul 'module.' lasat de DataParallel.
    state = {k.removeprefix("module."): v for k, v in state.items()}

    model = CSRNet(pretrained_frontend=False)
    model.load_state_dict(state)
    model.to(device).eval()

    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])

    info = {"epoch": payload.get("epoch", 0), "metrics": payload.get("metrics", {})} if "model_state" in payload else {
        "epoch": 0,
        "metrics": {},
    }
    return model, info
