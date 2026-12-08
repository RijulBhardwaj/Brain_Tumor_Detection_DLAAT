"""MobileNetV3-Small classifier, preprocessing, inference (calibrated, optional TTA) and Grad-CAM."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from torchvision.transforms import functional as TF

CLASSES = ["no_tumor", "glioma", "meningioma", "pituitary"]
LABELS = {"no_tumor": "No tumour", "glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary tumour"}
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = ROOT / "weights" / "mobilenetv3_small_brain_mri.pt"
CALIB_PATH = ROOT / "weights" / "calibration.json"
OOD_PATH = ROOT / "weights" / "ood_stats.npz"

_norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.25, 0.25),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def to_gray_square(img: Image.Image) -> Image.Image:
    """Shared train/inference preprocessing: grayscale, crop to the bright foreground bounding box,
    pad to a square and resize to 224x224. Cropping removes most of the acquisition-specific border
    differences between the two data sources (full 512x512 slices vs tightly cropped JPEGs)."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    hi = float(np.percentile(g, 99.5))
    if hi > 0:
        ys, xs = np.where(g > 0.08 * hi)
        if len(ys) > 0.01 * g.size:
            g = g[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = g.shape
    s = max(h, w)
    canvas = np.zeros((s, s), dtype=np.float32)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = g
    lo, hi = float(canvas.min()), float(canvas.max())
    canvas = (canvas - lo) / (hi - lo) * 255 if hi > lo else canvas * 0
    return Image.fromarray(canvas.astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


def build_model(pretrained: bool) -> nn.Module:
    m = models.mobilenet_v3_small(weights="DEFAULT" if pretrained else None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    return m


def load_model(path: Path = WEIGHTS_PATH) -> nn.Module:
    m = build_model(pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


def preprocess(img: Image.Image) -> torch.Tensor:
    return _norm(to_gray_square(img).convert("RGB")).unsqueeze(0)


def tta_views(x: torch.Tensor) -> torch.Tensor:
    """Original, horizontal flip, and two small rotations (+-6 degrees). Batch of 4 per input."""
    return torch.cat([x, torch.flip(x, dims=[3]), TF.rotate(x, 6.0), TF.rotate(x, -6.0)])


@torch.no_grad()
def embed_logits(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pooled 576-d embedding and class logits for a batch."""
    emb = model.avgpool(model.features(x)).flatten(1)
    return emb, model.classifier(emb)


@torch.no_grad()
def forward_batch(model: nn.Module, x: torch.Tensor, tta: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (embeddings, logits) as numpy; with tta the 4 views are averaged per input."""
    if not tta:
        e, lg = embed_logits(model, x)
        return e.numpy(), lg.numpy()
    n = len(x)
    e, lg = embed_logits(model, tta_views(x))
    return e.view(4, n, -1).mean(0).numpy(), lg.view(4, n, -1).mean(0).numpy()


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@torch.no_grad()
def predict_proba(model: nn.Module, imgs: list[Image.Image], temperature: float = 1.0,
                  tta: bool = False) -> np.ndarray:
    x = torch.cat([preprocess(i) for i in imgs])
    return softmax_np(forward_batch(model, x, tta)[1], temperature)


def grad_cam(model: nn.Module, img: Image.Image, target: int | None = None) -> np.ndarray:
    """Grad-CAM on the last conv block. Returns a [0,1] heatmap of shape (224, 224)."""
    feats: dict = {}
    layer = model.features[-1]
    h = layer.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    try:
        x = preprocess(img)
        with torch.enable_grad():
            out = model(x)
            t = int(out.argmax(1)) if target is None else target
            grads = torch.autograd.grad(out[0, t], feats["a"])[0]
    finally:
        h.remove()
    w = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * feats["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().numpy()
    cam -= cam.min()
    return cam / cam.max() if cam.max() > 0 else cam


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    from matplotlib import colormaps

    base = to_gray_square(img).convert("RGB")
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    mixed = (1 - alpha) * np.asarray(base, dtype=np.float32) + alpha * heat
    return Image.fromarray(mixed.astype(np.uint8))
