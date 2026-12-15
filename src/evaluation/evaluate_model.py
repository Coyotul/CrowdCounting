from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import zoom

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.data.io_utils import load_density_map_h5
from src.data.pytorch_dataset import IMAGENET_MEAN, IMAGENET_STD
from src.evaluation.metrics import compute_game, evaluate_predictions
from src.models import load_checkpoint, predict_density


def upsample_density_map(density_map: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    th, tw = target_hw
    h, w = density_map.shape
    if (h, w) == (th, tw):
        return density_map.astype(np.float32, copy=False)

    # preserve total count after resizing
    orig_sum = float(density_map.sum())
    resized = zoom(density_map.astype(np.float64), zoom=(th / h, tw / w), order=1)
    resized = np.maximum(resized, 0.0)
    new_sum = float(resized.sum())
    if orig_sum > 0.0 and new_sum > 0.0:
        resized *= orig_sum / new_sum
    return resized.astype(np.float32)


def _preprocess_rgb_for_model(img_rgb: np.ndarray) -> torch.Tensor:
    arr = img_rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1)).astype(np.float32)
    return torch.from_numpy(chw).unsqueeze(0)


def evaluate_checkpoint_on_manifest(
    checkpoint_path: str | Path,
    manifest_csv: str | Path,
    project_root: str | Path = ".",
    device: str = "auto",
    output_dir: str | Path | None = None,
    part_name: str | None = None,
    baseline_json: str | Path | None = "data/processed/manifests/baseline_benchmark.json",
    history_json: str | Path | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    root = Path(project_root)
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))

    model, ckpt_info = load_checkpoint(checkpoint_path, device=dev)
    df = pd.read_csv(manifest_csv)
    if df.empty:
        raise ValueError(f"Empty manifest: {manifest_csv}")

    part = part_name or str(df.iloc[0]["part"])
    out_dir = Path(output_dir) if output_dir else Path(checkpoint_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    preds: list[float] = []
    gts: list[float] = []
    game0_vals: list[float] = []
    game1_vals: list[float] = []
    game2_vals: list[float] = []
    times_ms: list[float] = []

    qualitative_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, str]] = []

    for _, rec in df.iterrows():
        img_path = root / str(rec["clean_image_path"])
        h5_path = root / str(rec["density_path"])

        img_rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        gt_density, _ = load_density_map_h5(h5_path)
        gt_count = float(rec["clean_count"])

        tensor = _preprocess_rgb_for_model(img_rgb)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        pred_ds, pred_count = predict_density(model, tensor, clamp_negative=True)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        pred_full = upsample_density_map(pred_ds.numpy(), gt_density.shape)
        g0 = compute_game(pred_full, gt_density, grid_level=0)
        g1 = compute_game(pred_full, gt_density, grid_level=1)
        g2 = compute_game(pred_full, gt_density, grid_level=2)

        preds.append(pred_count)
        gts.append(gt_count)
        game0_vals.append(g0)
        game1_vals.append(g1)
        game2_vals.append(g2)
        times_ms.append(elapsed_ms)

        rows.append(
            {
                "sample_id": str(rec["sample_id"]),
                "gt_count": round(gt_count, 2),
                "pred_count": round(pred_count, 2),
                "abs_error": round(abs(pred_count - gt_count), 2),
                "game_0": round(g0, 4),
                "game_1": round(g1, 4),
                "game_2": round(g2, 4),
                "inference_ms": round(elapsed_ms, 2),
            }
        )
        qualitative_samples.append((img_rgb, gt_density, pred_full, gt_count, pred_count, str(rec["sample_id"])))

    summary = evaluate_predictions(preds, gts)
    mean_ms = float(np.mean(times_ms))
    result: dict[str, Any] = {
        "part": part,
        "checkpoint": str(checkpoint_path),
        "epoch": int(ckpt_info.get("epoch", 0)),
        "device": str(dev),
        **summary,
        "game_0": round(float(np.mean(game0_vals)), 4),
        "game_1": round(float(np.mean(game1_vals)), 4),
        "game_2": round(float(np.mean(game2_vals)), 4),
        "mean_inference_ms": round(mean_ms, 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0.0 else 0.0,
    }

    pred_df = pd.DataFrame(rows)
    pred_csv = out_dir / f"predictions_{part}_test.csv"
    pred_df.to_csv(pred_csv, index=False)

    eval_json = out_dir / f"eval_{part}_test.json"
    with eval_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    if save_plots:
        fig_dir = out_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        baseline_data = _load_json_if_exists(root / baseline_json) if baseline_json else {}
        plot_predictions_scatter(preds, gts, part=part, out_path=fig_dir / f"predictions_scatter_{part}.png")
        plot_qualitative_grid(qualitative_samples, part=part, out_path=fig_dir / f"qualitative_samples_{part}.png")

        if baseline_data and part in baseline_data:
            plot_baseline_vs_csrnet(
                baseline_part=baseline_data[part],
                csrnet_metrics=result,
                part=part,
                out_path=fig_dir / f"baseline_vs_csrnet_{part}.png",
            )

        hist_path = Path(history_json) if history_json else Path(checkpoint_path).parent / f"history_{part}.json"
        if hist_path.is_file():
            with hist_path.open("r", encoding="utf-8") as f:
                history = json.load(f)
            median_mae = None
            if baseline_data and part in baseline_data:
                median_mae = baseline_data[part].get("baselines", {}).get("median_predictor", {}).get("mae")
            plot_training_curves(
                history=history,
                part=part,
                out_path=fig_dir / f"training_curves_{part}.png",
                baseline_median_mae=median_mae,
            )

    return result


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def plot_training_curves(
    history: list[dict[str, Any]],
    part: str,
    out_path: Path,
    baseline_median_mae: float | None = None,
) -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    val_mae = [row["val_mae"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, label="Train Loss (MSE)", linewidth=2)
    axes[0].plot(epochs, val_loss, label="Val Loss (MSE)", linewidth=2)
    axes[0].set_title(f"Evolutia Loss-ului — {part}")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Density MSE Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_mae, label="CSRNet Val MAE", color="#2563eb", linewidth=2)
    if baseline_median_mae is not None:
        axes[1].axhline(
            baseline_median_mae,
            color="#dc2626",
            linestyle="--",
            linewidth=1.5,
            label=f"Baseline Mediana ({baseline_median_mae:.1f})",
        )
    axes[1].set_title(f"MAE Validare pe Epoci — {part}")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("MAE (persoane)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_baseline_vs_csrnet(
    baseline_part: dict[str, Any],
    csrnet_metrics: dict[str, Any],
    part: str,
    out_path: Path,
) -> None:
    b = baseline_part.get("baselines", {})
    labels = ["Zero", "Mean", "Median", "CSRNet"]
    mae_vals = [
        b.get("zero_predictor", {}).get("mae", 0.0),
        b.get("mean_predictor", {}).get("mae", 0.0),
        b.get("median_predictor", {}).get("mae", 0.0),
        csrnet_metrics["mae"],
    ]
    rmse_vals = [
        b.get("zero_predictor", {}).get("rmse", 0.0),
        b.get("mean_predictor", {}).get("rmse", 0.0),
        b.get("median_predictor", {}).get("rmse", 0.0),
        csrnet_metrics["rmse"],
    ]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.8))
    b1 = ax.bar(x - width / 2, mae_vals, width, label="MAE", color="#2563eb")
    b2 = ax.bar(x + width / 2, rmse_vals, width, label="RMSE", color="#64748b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Eroare (numar persoane)")
    ax.set_title(f"Baseline vs CSRNet pe Test Set — {part}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_predictions_scatter(
    preds: list[float],
    gts: list[float],
    part: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    ax.scatter(gts, preds, alpha=0.65, edgecolors="white", linewidth=0.5, color="#2563eb")
    lim = max(max(gts), max(preds), 1.0) * 1.05
    ax.plot([0, lim], [0, lim], "r--", linewidth=1.5, label="Ideal (y = x)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Numar real persoane (Ground Truth)")
    ax.set_ylabel("Numar estimat persoane (CSRNet)")
    ax.set_title(f"Corelatie Predictii vs GT — {part}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_qualitative_grid(
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, str]],
    part: str,
    out_path: Path,
    max_samples: int = 4,
) -> None:
    if not samples:
        return
    ordered = sorted(samples, key=lambda item: item[3])
    indices = np.linspace(0, len(ordered) - 1, min(max_samples, len(ordered)), dtype=int)
    chosen = [ordered[i] for i in indices]

    n = len(chosen)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (img, gt_map, pred_map, gt_c, pred_c, sample_id) in enumerate(chosen):
        vmax = max(float(gt_map.max()), float(pred_map.max()), 1e-6)
        axes[row_idx, 0].imshow(img)
        axes[row_idx, 0].set_title(f"{sample_id}")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(gt_map, cmap="jet", vmin=0.0, vmax=vmax)
        axes[row_idx, 1].set_title(f"GT Densitate (N = {gt_c:.0f})")
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(pred_map, cmap="jet", vmin=0.0, vmax=vmax)
        axes[row_idx, 2].set_title(f"CSRNet (Est = {pred_c:.1f})")
        axes[row_idx, 2].axis("off")

    fig.suptitle(f"Exemple Calitative pe Test Set — {part}", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--part", choices=["part_A", "part_B"], required=True)
    parser.add_argument("--manifest-dir", default="data/processed/manifests")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--history-json", default=None)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    manifest_csv = Path(args.project_root) / args.manifest_dir / f"{args.part}_test.csv"
    res = evaluate_checkpoint_on_manifest(
        checkpoint_path=args.checkpoint,
        manifest_csv=manifest_csv,
        project_root=args.project_root,
        device=args.device,
        output_dir=args.output_dir,
        part_name=args.part,
        history_json=args.history_json,
        save_plots=not args.no_plots,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
