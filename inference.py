"""Shared model, pixel transform and deployment loader."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms as T

BACKBONES = {
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V1),
}


def build(arch, classes, pretrained=False):
    constructor, weights = BACKBONES[arch]
    model = constructor(weights=weights if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
    return model


def rgb(image):
    return ImageOps.exif_transpose(image).convert("RGB")


def pixels(arch, size):
    # Weight presets implement resize, center crop, [0,1] scale and ImageNet normalization.
    return BACKBONES[arch][1].transforms(crop_size=size, resize_size=round(size * 256 / 224))


def load_bundle(root):
    root = Path(root)
    config = json.loads((root / "model_config.json").read_text())
    mapping = json.loads((root / "class_mapping.json").read_text())
    names = mapping["classes"]
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Invalid class list")
    if mapping["index_to_class"] != {str(i): n for i, n in enumerate(names)}:
        raise ValueError("Index mapping is inconsistent")
    if mapping["class_to_index"] != {n: i for i, n in enumerate(names)}:
        raise ValueError("Class indices are inconsistent")
    if config["preprocessing"] != mapping["preprocessing"] or config["classes"] != names:
        raise ValueError("Model and class configuration disagree")
    arch, size = config["architecture"], config["input_size"]
    model = build(arch, len(names))
    model.load_state_dict(torch.load(root / "best_model.pt", map_location="cpu", weights_only=True))
    return model.eval(), names, pixels(arch, size)


def gradcam(model, batch, index):
    """Use the backbone feature map entering global pooling; no persistent hooks."""
    with torch.enable_grad():
        features = model.features(batch).detach().requires_grad_(True)
        logits = model.classifier(features.mean(dim=(2, 3)))
        gradient, = torch.autograd.grad(logits[0, index], features)
        heat = (features * gradient.mean((2, 3), keepdim=True)).sum(1).relu()[0]
        if not torch.isfinite(heat).all() or heat.max().item() <= 0:
            raise ValueError("No positive activation for this prediction")
        heat = torch.nn.functional.interpolate((heat / heat.max())[None, None],
                                               batch.shape[-2:], mode="bilinear",
                                               align_corners=False)[0, 0].cpu().detach().numpy()
    display = batch[0].detach().cpu() * torch.tensor([.229, .224, .225])[:, None, None]
    display += torch.tensor([.485, .456, .406])[:, None, None]
    canvas = display.permute(1, 2, 0).clamp(0, 1).numpy()
    tint = np.stack([np.ones_like(heat), heat * .55, np.zeros_like(heat)], axis=-1)
    alpha = .55 * heat[..., None]
    return ((canvas * (1 - alpha) + tint * alpha) * 255).astype("uint8")

