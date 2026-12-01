"""Stream official NPZ members to NPY files shared by simulation workers.

NumPy cannot memory-map compressed NPZ members. Extracting their NPY members
without decoding the image arrays makes the OS page cache useful across clients.
"""

import json
import os
import shutil
import time
import zipfile
from http.client import IncompleteRead, RemoteDisconnected
from pathlib import Path
from urllib.error import HTTPError, URLError

import numpy as np
from filelock import FileLock
from PIL import Image
from torch.utils.data import Dataset


def _download_archive(url, archive, md5, attempts=3):
    """Retry transient transport errors; publish only a verified complete NPZ."""
    from torchvision.datasets.utils import download_url

    temporary = archive.with_name(archive.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            download_url(url, str(archive.parent), filename=temporary.name, md5=md5)
            # torchvision verifies the official MD5 before returning. A failed
            # transfer must never look like a usable final archive next time.
            os.replace(temporary, archive)
            return
        except (URLError, TimeoutError, ConnectionError, IncompleteRead, RemoteDisconnected) as exc:
            transient = not isinstance(exc, HTTPError) or exc.code in (408, 429, 500, 502, 503, 504)
            if transient and attempt < attempts:
                delay = 2 ** attempt
                print(f"[Dataset] Download attempt {attempt}/{attempts} failed: {exc}. "
                      f"Retrying in {delay}s...", flush=True)
                time.sleep(delay)
                continue
            raise RuntimeError(
                f"Could not download {archive.name}: {exc}. No training started. "
                f"Reuse the official {archive.name} from an earlier session or a Kaggle input: "
                f"place/link it at {archive}, or pass --data_root pointing to its writable data directory. "
                "If downloading, check notebook internet access and retry later."
            ) from exc


def prepare_native_cache(dataset_name, size, root, download=True):
    from medmnist import INFO

    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    suffix = "" if size == 28 else f"_{size}"
    name = f"{dataset_name}{suffix}"
    archive = root / f"{name}.npz"
    cache = root / "npy_cache" / name
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache / ".prepare.lock")):
        if not archive.exists():
            if not download:
                raise FileNotFoundError(archive)
            info = INFO[dataset_name]
            _download_archive(info[f"url{suffix}"], archive, info[f"MD5{suffix}"])
        identity = {"archive_size": archive.stat().st_size,
                    "archive_mtime_ns": archive.stat().st_mtime_ns,
                    "dataset": dataset_name, "image_size": size}
        marker = cache / "manifest.json"
        members = [f"{split}_{kind}.npy" for split in ("train", "val", "test")
                   for kind in ("images", "labels")]
        if marker.exists() and json.loads(marker.read_text()) == identity and all((cache / m).is_file() for m in members):
            return cache
        with zipfile.ZipFile(archive) as source:
            for member in members:
                temporary = cache / (member + ".tmp")
                # Fixed member names; no archive-controlled extraction paths.
                with source.open(member) as incoming, temporary.open("wb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing, length=8 * 1024 * 1024)
                os.replace(temporary, cache / member)
        marker.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    return cache


class NativeMedMNIST(Dataset):
    def __init__(self, cache, split, transform, size):
        self.cache = Path(cache)
        self.split = split
        self.transform = transform
        self.size = size
        self.imgs = np.load(self.cache / f"{split}_images.npy", mmap_mode="r", allow_pickle=False)
        self.labels = np.load(self.cache / f"{split}_labels.npy", mmap_mode="r", allow_pickle=False)
        if self.imgs.shape[1:3] != (size, size) or len(self.imgs) != len(self.labels):
            raise ValueError("Native dataset resolution or label count does not match request")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = Image.fromarray(self.imgs[index])
        return self.transform(image) if self.transform else image, self.labels[index].astype(int)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("imgs")
        state.pop("labels")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.imgs = np.load(self.cache / f"{self.split}_images.npy", mmap_mode="r", allow_pickle=False)
        self.labels = np.load(self.cache / f"{self.split}_labels.npy", mmap_mode="r", allow_pickle=False)
