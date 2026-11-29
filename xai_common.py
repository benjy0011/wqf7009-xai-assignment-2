"""Load the report checkpoint and reproduce the same MRI cases for either method."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "xai-series" / "data" / "brain_mri"
CHECKPOINT = ROOT / "vgg16_classifier.pt"
CASE_FILE = ROOT / "cases.json"
CLASSES = ("glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor")
LABELS = ("Glioma", "Meningioma", "No tumor", "Pituitary tumor")
IMAGE_SIZE = 96
VGG_URL = "https://download.pytorch.org/models/vgg16-397923af.pth"
VGG_ARCHIVE = "vgg16-397923af.pth"
LAST_CONV = 28
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def hash_archive(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def build_model():
    """Load the ImageNet VGG16 convolutional stack and attach a four-class head."""
    channels = ((64, 64), (128, 128), (256, 256, 256), (512, 512, 512), (512, 512, 512))
    layers = []
    input_channels = 3
    for block in channels:
        for output_channels in block:
            layers.extend((nn.Conv2d(input_channels, output_channels, 3, padding=1), nn.ReLU()))
            input_channels = output_channels
        layers.append(nn.MaxPool2d(2))
    features = nn.Sequential(*layers)

    local_archive = Path.home() / "Downloads" / VGG_ARCHIVE
    if local_archive.is_file():
        with local_archive.open("rb") as stream:
            if not hash_archive(stream).startswith("397923af"):
                raise ValueError(f"Unexpected checksum for {local_archive}")
        imagenet = torch.load(local_archive, map_location="cpu", weights_only=True)
    else:
        imagenet = torch.hub.load_state_dict_from_url(
            VGG_URL, map_location="cpu", check_hash=True, weights_only=True
        )
    features.load_state_dict({
        key.removeprefix("features."): value
        for key, value in imagenet.items() if key.startswith("features.")
    })
    return nn.Sequential(*features, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
                         nn.Linear(512 * 4, len(CLASSES))).to(memory_format=torch.channels_last)


def imagenet_input(pixels):
    """Replicate each grayscale image across RGB and apply ImageNet normalization."""
    return ((pixels - MEAN) / STD).contiguous(memory_format=torch.channels_last)


def run_cases(method, explain, draw, output_dir=None):
    """Save a numerical heatmap and a three-panel figure for each report case."""
    if not DATA.is_dir() or not CHECKPOINT.is_file() or not CASE_FILE.is_file():
        raise FileNotFoundError(
            "Keep the MRI folders, vgg16_classifier.pt, and cases.json beside "
            "the method files. Assignment_2.ipynb can prepare these assets."
        )
    output_dir = Path(output_dir) if output_dir is not None else ROOT / "outputs" / method
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    model = build_model()
    checkpoint = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    model[LAST_CONV:].load_state_dict(checkpoint["tail"])
    model.eval()

    paths = []
    for case in json.loads(CASE_FILE.read_text()):
        path = DATA / case["path"]
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("L").resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR))
        tensor = torch.tensor(pixels).view(1, 1, IMAGE_SIZE, IMAGE_SIZE).float() / 255
        normalized = imagenet_input(tensor)
        with torch.no_grad():
            probabilities = model(normalized)[0].softmax(dim=0)
            target = int(probabilities.argmax())
        if LABELS[target] != case["prediction"]:
            raise ValueError(
                f"The current checkpoint predicts {LABELS[target]} for {case['path']}, "
                f"but the report lists {case['prediction']}. Regenerate the cases "
                "in Assignment_2.ipynb if you changed the checkpoint."
            )

        with torch.enable_grad():
            attribution = explain(model, normalized.requires_grad_(True), target)
        if attribution.shape != pixels.shape or not np.isfinite(attribution).all():
            raise ValueError(f"Invalid {method} attribution for {case['path']}")

        name = case["case"]
        figure_path = output_dir / f"{name}.png"
        image = pixels.astype(float) / 255
        fig, (heatmap, original, overlay) = plt.subplots(
            1, 3, figsize=(8.8, 3.3), layout="constrained"
        )
        original.imshow(image, cmap="gray", vmin=0, vmax=1)
        original.set_title("Input MRI")
        draw(fig, heatmap, overlay, image, attribution)
        for axis in (heatmap, original, overlay):
            axis.set_axis_off()
        fig.suptitle(
            f"{name[0]}  |  Dataset: {case['actual']}  ·  "
            f"Model: {LABELS[target]} ({float(probabilities[target]):.1%})",
            fontweight="bold",
        )
        fig.savefig(figure_path, dpi=160)
        plt.close(fig)
        np.savez_compressed(output_dir / f"{name}.npz", input=pixels,
                            **{method: attribution})
        print(f"{name}: {LABELS[target]} ({float(probabilities[target]):.1%})")
        paths.append(figure_path)
    return paths
