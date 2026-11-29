"""Gradient-weighted Class Activation Mapping (Grad-CAM) for the five report MRI cases."""

import torch
from torch import nn
from torch.nn import functional as F

from xai_common import run_cases


def grad_cam(model, image, target):
    """Explain the class logit via the final convolutional block's activations."""
    final_conv = max(i for i, layer in enumerate(model) if isinstance(layer, nn.Conv2d))
    features = model[:final_conv + 2](image)
    output = model[final_conv + 2:](features)
    gradients, = torch.autograd.grad(output[0, target], features)
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (weights * features).sum(dim=1, keepdim=True).relu()
    cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
    return cam.detach()[0, 0].numpy()


def draw_grad_cam(fig, heatmap, overlay, image, attribution):
    peak = attribution.max()
    scaled = attribution / peak if peak > 0 else attribution
    scale = {"cmap": "jet", "vmin": 0, "vmax": 1}
    mapped = heatmap.imshow(scaled, **scale)
    heatmap.set_title("Grad-CAM heatmap")
    overlay.imshow(image, cmap="gray", vmin=0, vmax=1)
    overlay.imshow(scaled, alpha=0.50, **scale)
    overlay.set_title("Grad-CAM overlay")
    fig.colorbar(mapped, ax=heatmap, fraction=0.06, pad=0.02, label="Within-image intensity")


if __name__ == "__main__":
    run_cases("grad_cam", grad_cam, draw_grad_cam)
