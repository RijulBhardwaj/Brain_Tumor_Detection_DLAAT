"""MobileNetV3-Small classifier, preprocessing, inference and Grad-CAM."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

CLASSES = ["no_tumor", "tumor"]
LABELS = {"no_tumor": "No tumour", "tumor": "Tumour"}
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "weights" / "mobilenetv3_small_brain_mri.pt"

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model(pretrained: bool) -> nn.Module:
    m = models.mobilenet_v3_small(weights="DEFAULT" if pretrained else None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    return m


def load_model(path: Path = WEIGHTS_PATH) -> nn.Module:
    m = build_model(pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


def preprocess(img: Image.Image) -> torch.Tensor:
    return eval_tf(img.convert("RGB")).unsqueeze(0)


@torch.no_grad()
def predict_proba(model: nn.Module, imgs: list[Image.Image]) -> np.ndarray:
    x = torch.cat([preprocess(i) for i in imgs])
    return F.softmax(model(x), dim=1).numpy()


def grad_cam(model: nn.Module, img: Image.Image, target: int | None = None) -> np.ndarray:
    """Grad-CAM on the last conv block. Returns a [0,1] heatmap of shape (224, 224)."""
    feats: dict = {}
    layer = model.features[-1]
    h = layer.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    try:
        x = preprocess(img).requires_grad_(False)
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

    base = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    mixed = (1 - alpha) * np.asarray(base, dtype=np.float32) + alpha * heat
    return Image.fromarray(mixed.astype(np.uint8))
