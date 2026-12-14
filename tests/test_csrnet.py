"""Teste unitare pentru arhitectura CSRNet, loss, checkpoint-uri si integrarea cu dataset-ul."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from torch import nn

    from src.models import CSRNet, DensityMSELoss, load_checkpoint, pad_to_multiple, predict_density, save_checkpoint
    from src.models.csrnet import BACKEND_CFG, FRONTEND_CFG, _make_layers

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_MANIFEST = PROJECT_ROOT / "data" / "processed" / "manifests" / "part_B_train.csv"


@unittest.skipUnless(HAS_TORCH, "PyTorch nu este instalat")
class TestCSRNetArchitecture(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(0)
        cls.model = CSRNet()

    def test_layer_counts(self) -> None:
        convs_front = [m for m in self.model.frontend if isinstance(m, nn.Conv2d)]
        pools = [m for m in self.model.frontend if isinstance(m, nn.MaxPool2d)]
        convs_back = [m for m in self.model.backend if isinstance(m, nn.Conv2d)]
        self.assertEqual(len(convs_front), 10)
        self.assertEqual(len(pools), 3)  # stride 8
        self.assertEqual(len(convs_back), 6)
        self.assertTrue(all(c.dilation == (2, 2) for c in convs_back))
        self.assertTrue(all(c.dilation == (1, 1) for c in convs_front))
        self.assertEqual(self.model.output_layer.kernel_size, (1, 1))
        self.assertEqual(self.model.output_layer.out_channels, 1)

    def test_parameter_count_matches_paper(self) -> None:
        # Valoare de referinta a implementarii originale CSRNet (VGG-16 front-end + back-end A).
        self.assertEqual(self.model.count_parameters(), 16_263_489)

    def test_output_shape_is_one_eighth(self) -> None:
        self.model.eval()
        with torch.no_grad():
            for h, w in [(64, 64), (96, 128), (768, 1024)]:
                out = self.model(torch.randn(1, 3, h, w))
                self.assertEqual(tuple(out.shape), (1, 1, h // 8, w // 8))

    def test_batch_forward(self) -> None:
        self.model.eval()
        with torch.no_grad():
            out = self.model(torch.randn(3, 3, 64, 80))
        self.assertEqual(tuple(out.shape), (3, 1, 8, 10))
        self.assertTrue(torch.isfinite(out).all())

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.model(torch.randn(3, 64, 64))  # fara batch
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 1, 64, 64))  # canale gresite
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 3, 4, 4))  # prea mica

    def test_vgg16_key_compatibility_and_loading(self) -> None:
        # Reproduce layout-ul `torchvision.models.vgg16().features[:23]` (indecsi conv: 0,2,5,7,10,12,14,17,19,21).
        fake_vgg = _make_layers(FRONTEND_CFG, in_channels=3)
        expected_idx = {0, 2, 5, 7, 10, 12, 14, 17, 19, 21}
        got_idx = {int(k.split(".")[0]) for k in fake_vgg.state_dict()}
        self.assertEqual(got_idx, expected_idx)

        torch.manual_seed(1)
        for p in fake_vgg.parameters():
            nn.init.normal_(p, std=0.05)
        # Un state_dict VGG complet contine si chei suplimentare (conv 24+); trebuie ignorate.
        state = dict(fake_vgg.state_dict())
        state["24.weight"] = torch.zeros(512, 512, 3, 3)

        model = CSRNet()
        model.load_vgg16_frontend_state(state)
        for k, v in fake_vgg.state_dict().items():
            self.assertTrue(torch.equal(model.frontend.state_dict()[k], v))

    def test_loads_from_real_torchvision_vgg16_structure(self) -> None:
        try:
            from torchvision.models import vgg16
        except ImportError:
            self.skipTest("torchvision nu este instalat")
        vgg = vgg16(weights=None)  # fara descarcare; verifica doar cheile/formele
        model = CSRNet()
        model.load_vgg16_frontend_state(vgg.features.state_dict())
        for k, v in model.frontend.state_dict().items():
            self.assertTrue(torch.equal(v, vgg.features.state_dict()[k]))

    def test_vgg16_loading_rejects_bad_state(self) -> None:
        model = CSRNet()
        with self.assertRaises(ValueError):
            model.load_vgg16_frontend_state({})
        bad = {k: torch.zeros(1) for k in model.frontend.state_dict()}
        with self.assertRaises(ValueError):
            model.load_vgg16_frontend_state(bad)

    def test_freeze_frontend(self) -> None:
        model = CSRNet()
        total = model.count_parameters()
        model.freeze_frontend(True)
        trainable = model.count_parameters(trainable_only=True)
        self.assertEqual(total - trainable, sum(p.numel() for p in model.frontend.parameters()))
        model.freeze_frontend(False)
        self.assertEqual(model.count_parameters(trainable_only=True), total)

    def test_config(self) -> None:
        cfg = self.model.get_config()
        self.assertEqual(cfg["downsample_factor"], 8)
        self.assertEqual(tuple(cfg["backend_cfg"]), BACKEND_CFG)


@unittest.skipUnless(HAS_TORCH, "PyTorch nu este instalat")
class TestInferenceHelpers(unittest.TestCase):
    def test_pad_to_multiple(self) -> None:
        x = torch.ones(1, 3, 61, 70)
        padded, (h, w) = pad_to_multiple(x)
        self.assertEqual((h, w), (61, 70))
        self.assertEqual(tuple(padded.shape), (1, 3, 64, 72))
        same, _ = pad_to_multiple(torch.ones(1, 3, 64, 72))
        self.assertEqual(tuple(same.shape), (1, 3, 64, 72))

    def test_predict_density_arbitrary_size_and_mode_restore(self) -> None:
        torch.manual_seed(0)
        model = CSRNet()
        model.train()
        density, count = predict_density(model, torch.randn(3, 61, 70))
        self.assertTrue(model.training)  # modul restaurat
        self.assertEqual(tuple(density.shape), (8, 9))  # ceil(61/8), ceil(70/8)
        self.assertGreaterEqual(float(density.min()), 0.0)
        self.assertAlmostEqual(count, float(density.sum()), places=4)

    def test_predict_density_rejects_batch(self) -> None:
        with self.assertRaises(ValueError):
            predict_density(CSRNet(), torch.randn(2, 3, 64, 64))


@unittest.skipUnless(HAS_TORCH, "PyTorch nu este instalat")
class TestLoss(unittest.TestCase):
    def test_reductions(self) -> None:
        pred = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
        target = torch.zeros_like(pred)  # erori^2: 1,4,9,16 => suma 30
        self.assertAlmostEqual(DensityMSELoss("sum")(pred, target).item(), 30.0)
        self.assertAlmostEqual(DensityMSELoss("mean")(pred, target).item(), 7.5)
        two = torch.cat([pred, pred])
        self.assertAlmostEqual(DensityMSELoss("batch_mean")(two, torch.zeros_like(two)).item(), 30.0)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            DensityMSELoss("foo")
        with self.assertRaises(ValueError):
            DensityMSELoss()(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 3, 3))


@unittest.skipUnless(HAS_TORCH, "PyTorch nu este instalat")
class TestCheckpoint(unittest.TestCase):
    def test_roundtrip(self) -> None:
        torch.manual_seed(0)
        model = CSRNet().eval()
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            ref = model(x)
        with tempfile.TemporaryDirectory() as tmp:
            path = save_checkpoint(Path(tmp) / "sub" / "m.pth", model, epoch=7, metrics={"mae": 12.5})
            loaded, info = load_checkpoint(path)
        self.assertEqual(info["epoch"], 7)
        self.assertEqual(info["metrics"], {"mae": 12.5})
        self.assertFalse(loaded.training)
        with torch.no_grad():
            self.assertTrue(torch.allclose(loaded(x), ref, atol=1e-6))

    def test_plain_state_dict_and_dataparallel_prefix(self) -> None:
        model = CSRNet().eval()
        prefixed = {f"module.{k}": v for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "plain.pth"
            torch.save(prefixed, p)
            loaded, info = load_checkpoint(p)
        self.assertEqual(info["epoch"], 0)
        for (_, a), (_, b) in zip(model.state_dict().items(), loaded.state_dict().items()):
            self.assertTrue(torch.equal(a, b))

    def test_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_checkpoint("nu_exista.pth")


try:
    import onnx  # noqa: F401
    import onnxruntime as ort

    HAS_ONNX = True
except ImportError:  # pragma: no cover
    HAS_ONNX = False


@unittest.skipUnless(HAS_TORCH and HAS_ONNX, "Necesita torch, onnx si onnxruntime")
class TestOnnxExport(unittest.TestCase):
    def test_export_matches_pytorch_and_supports_dynamic_shapes(self) -> None:
        import numpy as np

        from src.models.export import export_onnx

        torch.manual_seed(0)
        model = CSRNet().train()  # verificam si restaurarea modului
        with tempfile.TemporaryDirectory() as tmp:
            path = export_onnx(model, Path(tmp) / "sub" / "csrnet.onnx", example_hw=(64, 64))
            self.assertTrue(path.is_file())
            self.assertTrue(model.training)
            onnx.checker.check_model(onnx.load(str(path)))

            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            model.eval()
            # Rezolutii/batch-uri diferite de cele de export (shape-uri dinamice).
            for b, h, w in [(1, 64, 64), (3, 96, 160), (1, 120, 72)]:
                x = torch.randn(b, 3, h, w)
                with torch.no_grad():
                    ref = model(x).numpy()
                (got,) = session.run(["density"], {"image": x.numpy()})
                self.assertEqual(got.shape, (b, 1, h // 8, w // 8))
                self.assertTrue(np.allclose(got, ref, atol=1e-3))

    def test_rejects_bad_example_size(self) -> None:
        from src.models.export import export_onnx

        with self.assertRaises(ValueError):
            export_onnx(CSRNet(), "x.onnx", example_hw=(65, 64))


@unittest.skipUnless(HAS_TORCH, "PyTorch nu este instalat")
class TestTrainability(unittest.TestCase):
    def test_overfits_single_synthetic_sample(self) -> None:
        """Verifica ca gradientul curge prin intreaga retea: loss-ul scade clar pe un esantion."""
        torch.manual_seed(0)
        model = CSRNet()
        model.train()
        x = torch.randn(1, 3, 64, 64)
        target = torch.zeros(1, 1, 8, 8)
        target[0, 0, 2:4, 3:6] = 0.5
        criterion = DensityMSELoss("sum")
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        first = None
        for _ in range(40):
            opt.zero_grad()
            loss = criterion(model(x), target)
            loss.backward()
            opt.step()
            first = loss.item() if first is None else first
        self.assertLess(loss.item(), 0.5 * first)
        grads = [p.grad for p in model.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))


@unittest.skipUnless(HAS_TORCH and TRAIN_MANIFEST.is_file(), "Necesita PyTorch si datele procesate")
class TestDatasetIntegration(unittest.TestCase):
    def test_real_sample_forward_matches_target_shape(self) -> None:
        from src.data.pytorch_dataset import ShanghaiTechCrowdDataset

        ds = ShanghaiTechCrowdDataset(TRAIN_MANIFEST, project_root=PROJECT_ROOT, augment=True, as_torch=True)
        sample = ds[0]
        model = CSRNet().eval()
        with torch.no_grad():
            out = model(sample["image"].unsqueeze(0))
        self.assertEqual(out.shape[1:], sample["density"].shape)
        loss = DensityMSELoss("sum")(out[0], sample["density"])
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
