"""Shared CLI options and reproducibility metadata for experiment entry points."""

import argparse
import hashlib
import importlib.metadata
import platform
from pathlib import Path


def add_image_arguments(parser, config=None, nullable=False):
    config = config or {}
    parser.add_argument("--image_size", type=int, choices=[28, 64, 128, 224],
                        default=None if nullable else config.get("image_size", 28),
                        help="Native MedMNIST resolution; downloads the corresponding size variant")
    parser.add_argument("--adaptive_pool", action=argparse.BooleanOptionalAction,
                        default=None if nullable else config.get("adaptive_pool", False),
                        help="Pool CNN feature maps to 4x4 before the original classifier")
    parser.add_argument("--data_root", type=str, default=None if nullable else config.get("data_root"),
                        help="MedMNIST data directory")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path and Path(path).is_file() else None


def hardware_metadata():
    import torch
    versions = {}
    for package in ("torch", "torchvision", "flwr", "medmnist", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    gpu = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpu.append({"name": p.name, "total_memory_bytes": p.total_memory})
    return {"platform": platform.platform(), "processor": platform.processor(),
            "python": platform.python_version(), "cuda_version": torch.version.cuda,
            "gpus": gpu, "versions": versions}


def partition_alpha(mode):
    return float(mode.split("_", 1)[1]) if str(mode).startswith("dirichlet_") else None
