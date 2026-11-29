"""Layer-wise Relevance Propagation (LRP) for the five report MRI cases."""

import numpy as np
import torch
from torch import nn

from xai_common import run_cases


EPSILON = 0.01


def lrp(model, image, target):
    """Use the starter's activation-times-gradient LRP implementation pattern."""
    with torch.no_grad():
        activations = [image]
        for layer in model:
            activations.append(layer(activations[-1]))
        relevance = torch.zeros_like(activations[-1])
        relevance[0, target] = activations[-1][0, target]

    for layer, previous in reversed(list(zip(model, activations))):
        if isinstance(layer, nn.ReLU):
            continue  # Relevance passes through this element-wise activation.
        if isinstance(layer, nn.Flatten):
            relevance = relevance.reshape_as(previous)
            continue
        activation = previous.detach().requires_grad_(True)
        z = layer(activation)
        sign = torch.where(z >= 0, 1, -1)
        # Freeze the relevance-to-output ratio before differentiating.
        redistribution = (relevance / (z + EPSILON * sign)).detach()
        gradient, = torch.autograd.grad((z * redistribution).sum(), activation)
        relevance = (activation * gradient).detach()
    return relevance[0].sum(dim=0).numpy()


def draw_lrp(fig, heatmap, overlay, image, attribution):
    limit = np.quantile(np.abs(attribution), 0.99) or max(np.abs(attribution).max(), 1e-12)
    scale = {"cmap": "RdBu_r", "vmin": -limit, "vmax": limit}
    mapped = heatmap.imshow(attribution, **scale)
    heatmap.set_title("LRP heatmap")
    overlay.imshow(image, cmap="gray", vmin=0, vmax=1)
    overlay.imshow(attribution, alpha=0.45, **scale)
    overlay.set_title("LRP overlay")
    fig.colorbar(mapped, ax=heatmap, fraction=0.06, pad=0.02, label="Signed relevance")


if __name__ == "__main__":
    run_cases("lrp", lrp, draw_lrp)
