"""Lightweight dependency-presence checks before launching training workers."""

import importlib.util
import shlex
import sys


TRAINING_DEPENDENCIES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "medmnist": "medmnist>=3.0.0",
    "flwr": "flwr>=1.15.0",
    "filelock": "filelock>=3.0.0",
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn>=1.0.0",
    "matplotlib": "matplotlib>=3.5.0",
    "seaborn": "seaborn>=0.12.0",
    "psutil": "psutil>=5.8.0",
    "yaml": "PyYAML>=6.0",
}


def require_training_dependencies():
    """Check module presence without loading PyTorch/CUDA in the coordinator.

    This detects missing packages, not incompatible versions or broken binaries.
    Installation is always left to the user/environment owner.
    """
    missing = [package for module, package in TRAINING_DEPENDENCIES.items()
               if importlib.util.find_spec(module) is None]
    if missing:
        command = shlex.join([sys.executable, "-m", "pip", "install", *missing])
        raise RuntimeError(
            f"Missing training dependencies for {sys.executable}: {', '.join(missing)}\n"
            f"Install into this same Python environment:\n  {command}\n"
            "Then rerun the campaign. No training workers were launched."
        )
