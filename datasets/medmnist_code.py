"""Data loading and preprocessing utilities for MedMNIST datasets (BloodMNIST, PathMNIST, OrganAMNIST)."""

from typing import Optional, Union

import torch
import torchvision.transforms as transforms
from medmnist import INFO
from torch.utils.data import DataLoader

SUPPORTED_DATASETS = ("pathmnist", "bloodmnist", "organamnist")
SUPPORTED_IMAGE_SIZES = (28, 64, 128, 224)


def parse_image_size(img_size: Union[int, str, None]) -> int:
    """Parse and validate a MedMNIST image resolution (28, 64, 128, or 224)."""
    if img_size is None:
        return 28
    if isinstance(img_size, bool):
        raise ValueError(f"Unsupported image size '{img_size}'. Expected one of {SUPPORTED_IMAGE_SIZES}.")
    if isinstance(img_size, int):
        val = img_size
    else:
        raw = str(img_size).strip().lower()
        if not raw:
            return 28
        for sep in ("×", "x"):
            if sep in raw:
                parts = [p.strip() for p in raw.split(sep) if p.strip()]
                if len(parts) == 2 and parts[0] == parts[1] and parts[0].isdigit():
                    raw = parts[0]
                    break
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported image size '{img_size}'. Expected one of {SUPPORTED_IMAGE_SIZES}."
            ) from exc

    if val not in SUPPORTED_IMAGE_SIZES:
        raise ValueError(
            f"Unsupported image size {val}. Supported MedMNIST sizes: {SUPPORTED_IMAGE_SIZES}."
        )
    return val


def _repeat_grayscale_to_rgb(x: torch.Tensor) -> torch.Tensor:
    """Repeat a single-channel tensor across 3 RGB channels (picklable for Windows multiprocessing)."""
    return x.repeat(3, 1, 1)


def get_medmnist_datasets(
    dataset_name: str = "bloodmnist",
    download: bool = True,
    augment: bool = True,
    random_crop: bool = True,
    random_flip: bool = True,
    crop_padding: Optional[int] = None,
    mmap_mode: str = "r",
    load_val: bool = True,
    load_train: bool = True,
    img_size: Union[int, str] = 28,
):
    """Load and return MedMNIST dataset splits.

    Args:
        dataset_name (str): Name of the dataset ('bloodmnist', 'pathmnist', 'organamnist').
        download (bool): Automatically download data if not present locally.
        augment (bool): Master toggle for training set data augmentation (default: True).
        random_crop (bool): Apply RandomCrop with reflection padding to train set (default: True).
        random_flip (bool): Apply RandomHorizontalFlip to train set (default: True).
        crop_padding (int, optional): Padding size for RandomCrop (defaults to max(2, img_size // 14)).
        mmap_mode (str): Memory map mode ('r' for shared OS page cache, None for in-memory copy).
        load_val (bool): Whether to instantiate validation split (set False to conserve memory in clients).
        load_train (bool): Whether to instantiate training split (set False for evaluation-only callers like server).
        img_size (int | str): Image resolution (28, 64, 128, or 224).

    Returns:
        tuple: (train_dataset, val_dataset, test_dataset, num_classes)
    """
    data_flag = str(dataset_name).lower().strip()
    if data_flag not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. Supported datasets: {SUPPORTED_DATASETS}."
        )
    if data_flag not in INFO:
        raise ValueError(f"Dataset {data_flag} not found in MedMNIST INFO.")

    resolved_size = parse_image_size(img_size)
    resolved_padding = (
        int(crop_padding) if crop_padding is not None else max(2, resolved_size // 14)
    )

    info = INFO[data_flag]
    num_classes = len(info['label'])
    n_channels = info.get('n_channels', 3)
    
    # Deferred import to prevent circular import with module namespace
    import medmnist as _medmnist
    DataClass = getattr(_medmnist, info['python_class'])

    # 1. Validation & Test transform: strictly deterministic (no augmentation)
    val_test_list = [transforms.ToTensor()]
    if n_channels == 1:
        val_test_list.append(transforms.Lambda(_repeat_grayscale_to_rgb))
    val_test_list.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
    val_test_transform = transforms.Compose(val_test_list)

    # 2. Training transform: data augmentation (crop + flip) when enabled
    if load_train:
        train_list = []
        if augment:
            if random_crop:
                train_list.append(transforms.RandomCrop(resolved_size, padding=resolved_padding, padding_mode='reflect'))
            if random_flip:
                train_list.append(transforms.RandomHorizontalFlip(p=0.5))

        train_list.append(transforms.ToTensor())
        if n_channels == 1:
            train_list.append(transforms.Lambda(_repeat_grayscale_to_rgb))
        train_list.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
        train_transform = transforms.Compose(train_list)
        train_dataset = DataClass(split='train', transform=train_transform, download=download, size=resolved_size, mmap_mode=mmap_mode)
    else:
        train_dataset = None

    val_dataset = DataClass(split='val', transform=val_test_transform, download=download, size=resolved_size, mmap_mode=mmap_mode) if load_val else None
    test_dataset = DataClass(split='test', transform=val_test_transform, download=download, size=resolved_size, mmap_mode=mmap_mode)

    return train_dataset, val_dataset, test_dataset, num_classes


def get_medmnist_dataloaders(
    dataset_name: str = "bloodmnist",
    batch_size: int = 32,
    download: bool = True,
    num_workers: int = None,
    augment: bool = True,
    random_crop: bool = True,
    random_flip: bool = True,
    crop_padding: Optional[int] = None,
    img_size: Union[int, str] = 28,
):
    """Return PyTorch DataLoaders for centralized baseline training."""
    if num_workers is None:
        import sys
        num_workers = 0 if sys.platform == "win32" else 2
    train_dataset, val_dataset, test_dataset, num_classes = get_medmnist_datasets(
        dataset_name=dataset_name,
        download=download,
        augment=augment,
        random_crop=random_crop,
        random_flip=random_flip,
        crop_padding=crop_padding,
        img_size=img_size,
    )
    resolved_bs = int(batch_size)
    drop_last_train = len(train_dataset) > resolved_bs and (len(train_dataset) % resolved_bs == 1)
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=resolved_bs,
        shuffle=True,
        drop_last=drop_last_train,
        num_workers=num_workers,
    )
    val_loader = DataLoader(dataset=val_dataset, batch_size=resolved_bs, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(dataset=test_dataset, batch_size=resolved_bs, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, num_classes


# Backward-compatible aliases for legacy scripts
get_bloodmnist_datasets = lambda download=True, **kwargs: get_medmnist_datasets("bloodmnist", download=download, **kwargs)
get_bloodmnist_dataloaders = lambda batch_size=32, download=True, num_workers=None, **kwargs: get_medmnist_dataloaders("bloodmnist", batch_size=batch_size, download=download, num_workers=num_workers, **kwargs)
