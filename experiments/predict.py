"""Classify one image using a complete centralized or site-specific checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from medmnist import INFO
from PIL import Image
from torchvision import transforms

from models import get_model
from utils.prediction_metadata import read_prediction_metadata


def predict(checkpoint, image_path, device="cpu"):
    checkpoint = Path(checkpoint)
    metadata = read_prediction_metadata(checkpoint)
    dataset = metadata["dataset"]
    size = metadata["image_size"]
    if dataset not in INFO:
        raise ValueError(f"Unknown MedMNIST dataset in checkpoint: {dataset}")
    info = INFO[dataset]
    if metadata["num_classes"] != len(info["label"]):
        raise ValueError("Checkpoint class count does not match the dataset label map")
    model = get_model(metadata["model"], num_classes=metadata["num_classes"],
                      input_size=(size, size), adaptive_pool=metadata["adaptive_pool"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    with Image.open(image_path) as source:
        image = source.convert("L").convert("RGB") if info["n_channels"] == 1 else source.convert("RGB")
        # Deployment resizing, not how the native training data are obtained.
        image = image.resize((size, size), resample=Image.Resampling.BILINEAR)
        tensor = transforms.ToTensor()(image)
    tensor = transforms.Normalize(metadata["normalization_mean"], metadata["normalization_std"])(tensor)
    with torch.inference_mode():
        probabilities = model(tensor.unsqueeze(0).to(device)).softmax(dim=1)[0].cpu().tolist()
    best = max(range(len(probabilities)), key=probabilities.__getitem__)
    labels = info["label"]
    return {"dataset": dataset, "image_size": size, "client_id": metadata.get("client_id"),
            "strategy": metadata.get("strategy", metadata.get("bn_policy")),
            "num_classes": metadata["num_classes"], "checkpoint_round": metadata.get("checkpoint_round"),
            "bn_policy": metadata["bn_policy"], "checkpoint_selection": metadata["checkpoint_selection"],
            "class_id": best, "label": labels[str(best)], "probability": probabilities[best],
            "scores": [{"class_id": i, "label": labels[str(i)], "probability": p} for i, p in enumerate(probabilities)],
            "interpretation": "Research benchmark prediction; softmax probability is not calibrated clinical confidence"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(predict(args.checkpoint, args.image, args.device), indent=2))


if __name__ == "__main__":
    main()
