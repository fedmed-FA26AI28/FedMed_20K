"""Checkpoint metadata checks shared by desktop and command-line prediction."""

import json
from pathlib import Path


def read_prediction_metadata(checkpoint):
    checkpoint = Path(checkpoint).expanduser()
    if not checkpoint.is_file():
        raise ValueError(f"Checkpoint not found: {checkpoint}")
    sidecar = checkpoint.with_suffix(".metadata.json")
    if not sidecar.is_file():
        raise ValueError(f"Missing {sidecar.name}. Copy the checkpoint and its metadata file from the experiment together.")
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ValueError(f"Cannot read checkpoint metadata: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint metadata must be a JSON object")
    if not metadata.get("complete_model", False):
        raise ValueError("This server checkpoint has shared weights but no trained site-specific BN. "
                         "Choose clients/client_<id>/final_model.pth and its metadata from the same run. "
                         "That complete model includes the shared federated weights and the site's BN.")
    required = ("dataset", "model", "num_classes", "image_size", "adaptive_pool", "bn_policy",
                "checkpoint_selection", "normalization_mean", "normalization_std")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError("Checkpoint metadata is missing: " + ", ".join(missing))
    if metadata["image_size"] not in (28, 64, 128, 224):
        raise ValueError("Unsupported image resolution in checkpoint metadata")
    if not isinstance(metadata["num_classes"], int) or metadata["num_classes"] < 2:
        raise ValueError("Invalid number of classes in checkpoint metadata")
    if metadata["bn_policy"] == "client_local" and metadata.get("client_id") is None:
        raise ValueError("A site-specific checkpoint must identify its client_id")
    return metadata
