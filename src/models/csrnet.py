"""Arhitectura CSRNet (Li et al., CVPR 2018) pentru estimarea hartilor de densitate.

Structura (conform prezentarii Milestone 2):
    * Front-end : primele 10 straturi convolutionale din VGG-16 (3 x MaxPool => stride 8).
    * Back-end  : 6 convolutii dilatate (dilation=2) care maresc campul receptiv
                  fara a pierde rezolutie.
    * Output    : convolutie 1x1 -> harta de densitate de forma (B, 1, H/8, W/8).

Numarul estimat de persoane este integrala (suma) hartii de densitate.

Aranjamentul straturilor din `frontend` este identic cu `torchvision.models.vgg16().features[:23]`
(aceleasi indecsi: conv la 0,2,5,7,10,12,14,17,19,21), deci greutatile preantrenate pe ImageNet
se pot copia direct, fara redenumirea cheilor.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn

#: 'M' = MaxPool 2x2. Cele 10 convolutii corespund primelor 10 conv din VGG-16.
FRONTEND_CFG: tuple[int | str, ...] = (64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512)
#: Cele 6 convolutii dilatate din back-end.
BACKEND_CFG: tuple[int, ...] = (512, 512, 512, 256, 128, 64)

DOWNSAMPLE_FACTOR = 8
BACKEND_DILATION = 2


def _make_layers(
    cfg: Sequence[int | str],
    in_channels: int,
    dilation: int = 1,
) -> nn.Sequential:
    """Construieste o secventa Conv3x3 -> ReLU (si MaxPool unde cfg contine 'M')."""
    layers: list[nn.Module] = []
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            out_channels = int(v)
            layers.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    padding=dilation,  # padding == dilation pastreaza dimensiunea spatiala
                    dilation=dilation,
                )
            )
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
    return nn.Sequential(*layers)


class CSRNet(nn.Module):
    """CSRNet: VGG-16 front-end + back-end cu convolutii dilatate.

    Args:
        pretrained_frontend: daca True, incarca greutatile VGG-16 (ImageNet) in front-end
            prin `torchvision` (necesita instalare si acces la retea la prima rulare).
        init_std: abaterea standard pentru initializarea normala a back-end-ului si a
            stratului de output (valoarea din implementarea originala: 0.01).

    Input:  (B, 3, H, W) normalizat ImageNet (vezi `ShanghaiTechCrowdDataset`).
    Output: (B, 1, H // 8, W // 8) - harta de densitate (>= 0 nu este fortat; vezi `forward`).
    """

    def __init__(self, pretrained_frontend: bool = False, init_std: float = 0.01) -> None:
        super().__init__()
        self.frontend = _make_layers(FRONTEND_CFG, in_channels=3)
        self.backend = _make_layers(BACKEND_CFG, in_channels=FRONTEND_CFG[-1], dilation=BACKEND_DILATION)
        self.output_layer = nn.Conv2d(BACKEND_CFG[-1], 1, kernel_size=1)

        self._init_weights(init_std)
        if pretrained_frontend:
            self.load_vgg16_frontend()

    # ------------------------------------------------------------------ init
    def _init_weights(self, std: float) -> None:
        """Front-end: Kaiming (va fi suprascris de VGG preantrenat); back-end/output: N(0, std)."""
        for m in self.frontend.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(m.bias)
        for module in (self.backend, self.output_layer):
            for m in module.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=std)
                    nn.init.zeros_(m.bias)

    def load_vgg16_frontend_state(self, vgg_features_state: Mapping[str, Tensor]) -> None:
        """Copiaza greutatile din `vgg16.features.state_dict()` in front-end.

        Se folosesc doar cheile straturilor prezente in front-end (indecsi 0..21);
        restul (ex. conv 23+) sunt ignorate. Ridica `ValueError` daca lipsesc chei/formele difera.
        """
        own = self.frontend.state_dict()
        missing = [k for k in own if k not in vgg_features_state]
        if missing:
            raise ValueError(f"State dict VGG-16 incomplet; lipsesc cheile: {missing}")
        for k, v in own.items():
            if vgg_features_state[k].shape != v.shape:
                raise ValueError(
                    f"Forma diferita pentru '{k}': {tuple(vgg_features_state[k].shape)} vs {tuple(v.shape)}"
                )
        self.frontend.load_state_dict({k: vgg_features_state[k] for k in own})

    def load_vgg16_frontend(self) -> None:
        """Incarca VGG-16 preantrenat pe ImageNet via torchvision (import la cerere)."""
        try:
            from torchvision.models import VGG16_Weights, vgg16
        except ImportError as exc:  # pragma: no cover - depinde de mediu
            raise ImportError(
                "torchvision nu este instalat. Ruleaza `pip install torchvision` sau "
                "foloseste pretrained_frontend=False."
            ) from exc
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        self.load_vgg16_frontend_state(vgg.features.state_dict())

    # --------------------------------------------------------------- forward
    def forward(self, x: Tensor) -> Tensor:
        if not torch.jit.is_tracing():  # validarile nu trebuie trasate in graful ONNX
            if x.ndim != 4 or x.shape[1] != 3:
                raise ValueError(f"Se asteapta input (B, 3, H, W); primit {tuple(x.shape)}")
            if x.shape[-2] < DOWNSAMPLE_FACTOR or x.shape[-1] < DOWNSAMPLE_FACTOR:
                raise ValueError(f"Imaginea trebuie sa aiba cel putin {DOWNSAMPLE_FACTOR}x{DOWNSAMPLE_FACTOR} px.")
        x = self.frontend(x)
        x = self.backend(x)
        return self.output_layer(x)

    # ------------------------------------------------------------ utilitare
    def freeze_frontend(self, frozen: bool = True) -> None:
        """Ingheata/dezgheata front-end-ul (utila pentru fine-tuning in 2 faze)."""
        for p in self.frontend.parameters():
            p.requires_grad = not frozen

    def get_config(self) -> dict[str, Any]:
        """Configuratia arhitecturii (salvata in checkpoint-uri)."""
        return {
            "name": "CSRNet",
            "frontend_cfg": list(FRONTEND_CFG),
            "backend_cfg": list(BACKEND_CFG),
            "backend_dilation": BACKEND_DILATION,
            "downsample_factor": DOWNSAMPLE_FACTOR,
        }

    def count_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)


def pad_to_multiple(x: Tensor, multiple: int = DOWNSAMPLE_FACTOR) -> tuple[Tensor, tuple[int, int]]:
    """Padding cu zerouri (jos/dreapta) pana cand H si W sunt multiplu de `multiple`.

    Returns: (tensor padat, (H_original, W_original)).
    Zero-padding pe imagine normalizata ~ pixel de culoare medie; efect neglijabil pe suma.
    """
    h, w = x.shape[-2:]
    pad_h = (-h) % multiple
    pad_w = (-w) % multiple
    if pad_h or pad_w:
        x = nn.functional.pad(x, (0, pad_w, 0, pad_h))
    return x, (h, w)


@torch.no_grad()
def predict_density(model: nn.Module, image: Tensor, clamp_negative: bool = True) -> tuple[Tensor, float]:
    """Inferenta pe o singura imagine (3, H, W) sau (1, 3, H, W) de orice dimensiune.

    Imaginea trebuie sa fie deja normalizata ImageNet. Returneaza harta de densitate
    (H', W') la 1/8 din rezolutia (padata) si numarul estimat de persoane.
    Modelul este pus temporar in modul eval si apoi restaurat.
    """
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("predict_density accepta o singura imagine (3,H,W) sau (1,3,H,W).")

    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        padded, (h, w) = pad_to_multiple(image.to(device))
        out = model(padded)[0, 0]
        if clamp_negative:
            out = out.clamp(min=0.0)
        # Eliminam zona de padding din harta, ca suma sa reflecte doar imaginea reala.
        f = DOWNSAMPLE_FACTOR
        out = out[: max(1, -(-h // f)), : max(1, -(-w // f))]
        return out.cpu(), float(out.sum().item())
    finally:
        model.train(was_training)
