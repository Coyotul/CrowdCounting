from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.pytorch_dataset import ShanghaiTechCrowdDataset
from src.evaluation.metrics import compute_game, evaluate_predictions
from src.models import CSRNet, DensityMSELoss, export_onnx, load_checkpoint, save_checkpoint


@dataclass
class TrainConfig:
    part: str = "part_B"
    manifest_dir: str = "data/processed/manifests"
    project_root: str = "."
    output_dir: str = "checkpoints"
    epochs: int = 80
    freeze_frontend_epochs: int = 5
    batch_size: int = 8
    grad_accum_steps: int = 1
    lr: float = 1e-4
    frontend_lr_mult: float = 0.1
    weight_decay: float = 1e-4
    loss_reduction: str = "batch_mean"
    crop_scale: float = 0.5
    grad_clip: float = 5.0
    pretrained_frontend: bool = True
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    resume_from: str | None = None
    export_best_onnx: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _build_optimizer(model: CSRNet, cfg: TrainConfig) -> torch.optim.Optimizer:
    frontend_params = [p for p in model.frontend.parameters() if p.requires_grad]
    head_params = [
        p
        for module in (model.backend, model.output_layer)
        for p in module.parameters()
        if p.requires_grad
    ]
    param_groups: list[dict[str, Any]] = []
    if frontend_params:
        param_groups.append({"params": frontend_params, "lr": cfg.lr * cfg.frontend_lr_mult})
    if head_params:
        param_groups.append({"params": head_params, "lr": cfg.lr})
    return torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)


@torch.no_grad()
def evaluate_on_loader(
    model: CSRNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()

    total_loss = 0.0
    preds: list[float] = []
    gts: list[float] = []
    game1_list: list[float] = []

    try:
        for batch in loader:
            img = batch["image"].to(device)
            gt_density = batch["density"].to(device)
            gt_count = float(batch["count"].sum().item())

            out = model(img)
            loss = criterion(out, gt_density)
            total_loss += float(loss.item()) * img.shape[0]

            pred_map = out.clamp(min=0.0)
            preds.append(float(pred_map.sum().item()))
            gts.append(gt_count)

            pred_np = pred_map.cpu().numpy()
            gt_np = gt_density.cpu().numpy()
            for i in range(pred_np.shape[0]):
                game1_list.append(compute_game(pred_np[i, 0], gt_np[i, 0], grid_level=1))
    finally:
        model.train(was_training)

    summary = evaluate_predictions(preds, gts)
    n_samples = max(1, len(preds))
    return {
        "loss": round(total_loss / n_samples, 6),
        "mae": float(summary["mae"]),
        "rmse": float(summary["rmse"]),
        "nae": float(summary["nae"]),
        "game_1": round(float(np.mean(game1_list)), 4) if game1_list else 0.0,
    }


def _train_one_epoch(
    model: CSRNet,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_accum_steps: int,
    grad_clip: float,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    n_samples = 0
    accum = max(1, grad_accum_steps)

    for step, batch in enumerate(loader, start=1):
        img = batch["image"].to(device)
        gt_density = batch["density"].to(device)

        pred = model(img)
        loss = criterion(pred, gt_density)
        (loss / accum).backward()

        bs = img.shape[0]
        total_loss += float(loss.item()) * bs
        n_samples += bs

        if step % accum == 0 or step == len(loader):
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return total_loss / max(1, n_samples)


def _save_history(history: list[dict[str, Any]], out_dir: Path, part: str) -> None:
    json_path = out_dir / f"history_{part}.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if not history:
        return
    csv_path = out_dir / f"history_{part}.csv"
    fieldnames = list(history[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def train_csrnet(cfg: TrainConfig) -> dict[str, Any]:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    project_root = Path(cfg.project_root)
    manifest_dir = project_root / cfg.manifest_dir
    out_dir = project_root / cfg.output_dir / cfg.part
    out_dir.mkdir(parents=True, exist_ok=True)

    train_csv = manifest_dir / f"{cfg.part}_train.csv"
    val_csv = manifest_dir / f"{cfg.part}_val.csv"
    if not train_csv.is_file() or not val_csv.is_file():
        raise FileNotFoundError(f"Missing manifests: {train_csv} or {val_csv}")

    train_ds = ShanghaiTechCrowdDataset(
        manifest_csv=train_csv,
        project_root=project_root,
        augment=True,
        crop_scale=cfg.crop_scale,
        downsample_factor=8,
        as_torch=True,
    )
    val_ds = ShanghaiTechCrowdDataset(
        manifest_csv=val_csv,
        project_root=project_root,
        augment=False,
        downsample_factor=8,
        as_torch=True,
    )

    # part_A has varying image sizes, so keep loader batch=1 and accumulate grads
    loader_bs = 1 if cfg.part == "part_A" else max(1, cfg.batch_size)
    effective_accum = cfg.grad_accum_steps if cfg.part != "part_A" else max(cfg.grad_accum_steps, cfg.batch_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=loader_bs,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    start_epoch = 1
    best_mae = float("inf")
    if cfg.resume_from:
        model, info = load_checkpoint(cfg.resume_from, device=device)
        start_epoch = int(info.get("epoch", 0)) + 1
        best_mae = float(info.get("metrics", {}).get("best_val_mae", float("inf")))
    else:
        model = CSRNet(pretrained_frontend=cfg.pretrained_frontend).to(device)

    criterion = DensityMSELoss(reduction=cfg.loss_reduction)

    freeze_active = cfg.freeze_frontend_epochs > 0 and start_epoch <= cfg.freeze_frontend_epochs
    model.freeze_frontend(freeze_active)
    optimizer = _build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6
    )

    history: list[dict[str, Any]] = []
    history_path = out_dir / f"history_{cfg.part}.json"
    if cfg.resume_from and history_path.is_file():
        with history_path.open("r", encoding="utf-8") as f:
            history = json.load(f)

    best_ckpt_path = out_dir / f"csrnet_{cfg.part}_best.pth"
    last_ckpt_path = out_dir / f"csrnet_{cfg.part}_last.pth"

    print(
        f"[CSRNet] start {cfg.part} | device={device} | "
        f"train={len(train_ds)}, val={len(val_ds)} | loader_bs={loader_bs}, accum={effective_accum}"
    )

    for epoch in range(start_epoch, cfg.epochs + 1):
        # unfreeze vgg frontend after warmup
        if freeze_active and epoch > cfg.freeze_frontend_epochs:
            freeze_active = False
            model.freeze_frontend(False)
            optimizer = _build_optimizer(model, cfg)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6
            )
            print(f"[epoch {epoch}] frontend unfrozen")

        t0 = time.perf_counter()
        train_loss = _train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            grad_accum_steps=effective_accum,
            grad_clip=cfg.grad_clip,
        )
        val_metrics = evaluate_on_loader(model, val_loader, criterion, device)
        scheduler.step(val_metrics["mae"])
        elapsed = time.perf_counter() - t0

        current_lr = float(optimizer.param_groups[-1]["lr"])
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": val_metrics["loss"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_nae": val_metrics["nae"],
            "val_game_1": val_metrics["game_1"],
            "lr": current_lr,
            "epoch_time_s": round(elapsed, 2),
        }
        history.append(row)
        _save_history(history, out_dir, cfg.part)

        is_best = val_metrics["mae"] < best_mae
        if is_best:
            best_mae = val_metrics["mae"]
            save_checkpoint(
                best_ckpt_path,
                model=model,
                epoch=epoch,
                metrics={**val_metrics, "best_val_mae": best_mae},
                optimizer=optimizer,
            )

        save_checkpoint(
            last_ckpt_path,
            model=model,
            epoch=epoch,
            metrics={**val_metrics, "best_val_mae": best_mae},
            optimizer=optimizer,
        )

        marker = " *BEST*" if is_best else ""
        print(
            f"epoch {epoch:03d}/{cfg.epochs:03d} ({elapsed:.1f}s) | "
            f"train_loss={train_loss:.4f} | val_mae={val_metrics['mae']:.2f} | "
            f"val_rmse={val_metrics['rmse']:.2f} | val_game1={val_metrics['game_1']:.2f}{marker}"
        )

    onnx_path: Path | None = None
    if cfg.export_best_onnx and best_ckpt_path.is_file():
        try:
            best_model, _ = load_checkpoint(best_ckpt_path, device="cpu")
            onnx_path = export_onnx(best_model, out_dir / f"csrnet_{cfg.part}_best.onnx")
            print(f"[CSRNet] onnx exported: {onnx_path}")
        except ImportError as exc:
            print(f"[CSRNet] onnx export skipped: {exc}")

    summary = {
        "config": asdict(cfg),
        "best_val_mae": best_mae,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "onnx_path": str(onnx_path) if onnx_path else None,
        "history_path": str(history_path),
    }
    with (out_dir / f"train_summary_{cfg.part}.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["part_A", "part_B"], default="part_B")
    parser.add_argument("--manifest-dir", default="data/processed/manifests")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--freeze-frontend-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--frontend-lr-mult", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss-reduction", choices=["sum", "mean", "batch_mean"], default="batch_mean")
    parser.add_argument("--crop-scale", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--no-onnx", action="store_true")
    args = parser.parse_args()

    return TrainConfig(
        part=args.part,
        manifest_dir=args.manifest_dir,
        project_root=args.project_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        freeze_frontend_epochs=args.freeze_frontend_epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        frontend_lr_mult=args.frontend_lr_mult,
        weight_decay=args.weight_decay,
        loss_reduction=args.loss_reduction,
        crop_scale=args.crop_scale,
        grad_clip=args.grad_clip,
        pretrained_frontend=not args.no_pretrained,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        resume_from=args.resume_from,
        export_best_onnx=not args.no_onnx,
    )


if __name__ == "__main__":
    train_csrnet(parse_args())
