from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.io_utils import save_density_map_h5

try:
    import torch  # noqa: F401

    from src.evaluation.evaluate_model import evaluate_checkpoint_on_manifest, upsample_density_map
    from src.training import TrainConfig, train_csrnet

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _create_synthetic_dataset(root: Path, part: str = "part_B") -> Path:
    manifest_dir = root / "data" / "processed" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    for split, n_items in [("train", 2), ("val", 2), ("test", 2)]:
        img_dir = root / "data" / "processed" / part / split / "images"
        den_dir = root / "data" / "processed" / part / split / "density"
        img_dir.mkdir(parents=True, exist_ok=True)
        den_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        for idx in range(n_items):
            sid = f"{part}_{split}_{idx}"
            img_rel = f"data/processed/{part}/{split}/images/img_{idx}.jpg"
            h5_rel = f"data/processed/{part}/{split}/density/img_{idx}.h5"

            img_arr = np.full((64, 64, 3), 128, dtype=np.uint8)
            Image.fromarray(img_arr).save(root / img_rel)

            density = np.zeros((64, 64), dtype=np.float32)
            density[16:32, 16:32] = 5.0 / (16 * 16)
            save_density_map_h5(root / h5_rel, density, np.array([[24.0, 24.0]], dtype=np.float32))

            rows.append(
                {
                    "sample_id": sid,
                    "part": part,
                    "assigned_split": split,
                    "clean_image_path": img_rel,
                    "density_path": h5_rel,
                    "clean_count": 5,
                    "width": 64,
                    "height": 64,
                    "is_valid": True,
                }
            )
        pd.DataFrame(rows).to_csv(manifest_dir / f"{part}_{split}.csv", index=False)

    baseline = {
        part: {
            "baselines": {
                "zero_predictor": {"mae": 5.0, "rmse": 5.0},
                "mean_predictor": {"mae": 1.0, "rmse": 1.2},
                "median_predictor": {"mae": 1.0, "rmse": 1.2},
            }
        }
    }
    with (manifest_dir / "baseline_benchmark.json").open("w", encoding="utf-8") as f:
        json.dump(baseline, f)

    return manifest_dir


@unittest.skipUnless(HAS_TORCH, "PyTorch missing")
class TestTrainingAndEvaluationPipeline(unittest.TestCase):
    def test_train_and_evaluate_end_to_end_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_dataset(root, part="part_B")

            cfg = TrainConfig(
                part="part_B",
                project_root=str(root),
                output_dir="checkpoints",
                epochs=2,
                freeze_frontend_epochs=1,
                batch_size=2,
                lr=1e-4,
                pretrained_frontend=False,
                device="cpu",
                export_best_onnx=False,
            )
            summary = train_csrnet(cfg)

            best_ckpt = Path(summary["best_checkpoint"])
            last_ckpt = Path(summary["last_checkpoint"])
            hist_path = Path(summary["history_path"])
            self.assertTrue(best_ckpt.is_file())
            self.assertTrue(last_ckpt.is_file())
            self.assertTrue(hist_path.is_file())

            with hist_path.open("r", encoding="utf-8") as f:
                history = json.load(f)
            self.assertEqual(len(history), 2)

            eval_res = evaluate_checkpoint_on_manifest(
                checkpoint_path=best_ckpt,
                manifest_csv=root / "data" / "processed" / "manifests" / "part_B_test.csv",
                project_root=root,
                device="cpu",
                save_plots=True,
            )
            self.assertIn("mae", eval_res)
            self.assertIn("game_1", eval_res)
            fig_dir = best_ckpt.parent / "figures"
            self.assertTrue((fig_dir / "training_curves_part_B.png").is_file())
            self.assertTrue((fig_dir / "baseline_vs_csrnet_part_B.png").is_file())
            self.assertTrue((fig_dir / "predictions_scatter_part_B.png").is_file())
            self.assertTrue((fig_dir / "qualitative_samples_part_B.png").is_file())

    def test_upsample_density_map_conserves_mass(self) -> None:
        small = np.full((8, 10), 0.25, dtype=np.float32)
        up = upsample_density_map(small, (61, 77))
        self.assertEqual(up.shape, (61, 77))
        self.assertAlmostEqual(float(up.sum()), float(small.sum()), places=4)


class TestColabNotebookValidJson(unittest.TestCase):
    def test_colab_notebook_is_valid_json(self) -> None:
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "train_csrnet_colab.ipynb"
        self.assertTrue(nb_path.is_file())
        with nb_path.open("r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 8)


if __name__ == "__main__":
    unittest.main()
