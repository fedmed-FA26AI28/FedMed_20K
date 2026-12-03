"""Thread-safe model loading, single-image prediction, and full dataset evaluation engine."""

from __future__ import annotations

import csv
import datetime
import json
import os
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from medmnist import INFO
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from datasets.medmnist_code import (
    SUPPORTED_DATASETS,
    SUPPORTED_IMAGE_SIZES,
    get_medmnist_datasets,
    parse_image_size,
)
from models.baseline_bn import BaselineBN
from models.factory import count_parameters, get_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLASS_COUNT_TO_DATASET: Dict[int, str] = {
    8: "bloodmnist",
    9: "pathmnist",
    11: "organamnist",
}

FLATTENED_DIM_TO_IMG_SIZE: Dict[int, int] = {
    1024: 28,
    10816: 64,
    53824: 128,
    179776: 224,
}

SHORT_CLASS_NAMES: Dict[str, List[str]] = {
    "bloodmnist": [
        "Basophil",
        "Eosinophil",
        "Erythroblast",
        "IG",
        "Lymphocyte",
        "Monocyte",
        "Neutrophil",
        "Platelet",
    ],
    "pathmnist": [
        "Adipose",
        "Background",
        "Debris",
        "Lymphocyte",
        "Mucus",
        "Muscle",
        "Mucosa",
        "Stroma",
        "Tumor",
    ],
    "organamnist": [
        "Bladder",
        "Femur-L",
        "Femur-R",
        "Heart",
        "Kidney-L",
        "Kidney-R",
        "Liver",
        "Lung-L",
        "Lung-R",
        "Pancreas",
        "Spleen",
    ],
}


@dataclass
class CheckpointInfo:
    """Lightweight metadata for a discovered model checkpoint on disk."""

    path: str
    display_name: str
    category: str
    size_kb: float
    mtime: float
    modified_str: str
    dataset_hint: Optional[str] = None
    model_hint: Optional[str] = None


@dataclass
class CheckpointInspection:
    """Detailed structural inspection of a PyTorch checkpoint."""

    path: str
    model_name: str
    include_fc_bn: bool
    num_classes: int
    in_channels: int
    inferred_dataset: Optional[str]
    checkpoint_format: str
    extra_meta: Dict[str, Any] = field(default_factory=dict)
    img_size: int = 28


@dataclass
class SinglePredictionResult:
    """Output from running inference on a single input image."""

    predicted_index: int
    predicted_label: str
    predicted_short_label: str
    confidence: float
    probabilities: List[Dict[str, Any]]
    latency_ms: float
    original_size: Tuple[int, int]
    original_mode: str
    dataset_name: str
    image_source: str
    preview_image: Any
    img_size: int = 28


@dataclass
class DatasetEvaluationResult:
    """Full validation/test set evaluation metrics and confusion matrix."""

    dataset_name: str
    split: str
    model_path: str
    model_name: str
    device: str
    num_classes: int
    class_names: List[str]
    short_class_names: List[str]
    total_samples: int
    correct_samples: int
    loss: float
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    confusion_matrix: List[List[int]]
    confusion_matrix_normalized: List[List[float]]
    per_class: List[Dict[str, Any]]
    elapsed_seconds: float
    samples_per_sec: float
    img_size: int = 28


def get_dataset_n_channels(dataset_name: str) -> int:
    """Return expected raw channel count for a MedMNIST dataset (1 for grayscale, 3 for RGB)."""
    ds = str(dataset_name or "").lower().strip()
    if ds in INFO:
        return int(INFO[ds].get("n_channels", 3))
    return 3


def get_class_names(dataset_name: str, num_classes: Optional[int] = None) -> Tuple[List[str], List[str]]:
    """Return (full_names, short_names) ordered by class index 0..C-1."""
    ds = str(dataset_name or "").lower().strip()
    if ds in INFO:
        label_map = INFO[ds].get("label", {})
        ordered_keys = sorted(label_map.keys(), key=lambda k: int(k))
        full_names = [str(label_map[k]).capitalize() for k in ordered_keys]
        if num_classes is None or len(full_names) == int(num_classes):
            short_names = list(SHORT_CLASS_NAMES.get(ds, full_names))
            if len(short_names) != len(full_names):
                short_names = [
                    name if len(name) <= 14 else f"{name[:12]}.."
                    for name in full_names
                ]
            return full_names, short_names

    count = int(num_classes) if num_classes is not None and int(num_classes) > 0 else 0
    fallback = [f"Class {i}" for i in range(count)]
    return fallback, list(fallback)


def _read_sibling_fl_results_meta(ckpt_path: Path) -> Dict[str, Any]:
    """Read dataset/model hints from sibling fl_results.json if present."""
    for parent in (ckpt_path.parent, ckpt_path.parent.parent):
        candidate = parent / "fl_results.json"
        if candidate.is_file():
            try:
                with open(candidate, "r", encoding="utf-8") as f:
                    data = json.load(f)
                meta = data.get("metadata") if isinstance(data, dict) else None
                if isinstance(meta, dict):
                    return meta
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


def _infer_dataset_from_path(ckpt_path: Path) -> Optional[str]:
    lowered_parts = [part.lower() for part in ckpt_path.parts]
    joined = "/".join(lowered_parts)
    for ds in SUPPORTED_DATASETS:
        if ds in joined:
            return ds
    return None


def _infer_model_from_path(ckpt_path: Path) -> Optional[str]:
    joined = "/".join(part.lower() for part in ckpt_path.parts)
    if "baseline_bn" in joined or "fedbn" in joined or "fedbns" in joined:
        return "baseline_bn"
    if "baseline" in joined:
        return "baseline"
    return None


def _categorize_checkpoint_path(rel_path: Path) -> str:
    parts = [p.lower() for p in rel_path.parts]
    if not parts:
        return "other"
    head = parts[0]
    if head in ("federated", "simulation", "centralized"):
        return head
    if head in ("clients", "client"):
        return "client"
    return "other"


def discover_checkpoints(results_dir: Optional[Union[str, Path]] = None) -> List[CheckpointInfo]:
    """Recursively scan results/ for trained .pth and latest_state.pt checkpoints."""
    base_dir = Path(results_dir) if results_dir is not None else (PROJECT_ROOT / "results")
    if not base_dir.exists() or not base_dir.is_dir():
        return []

    found: List[CheckpointInfo] = []
    for root, _, files in os.walk(base_dir):
        root_path = Path(root)
        for fname in files:
            lower = fname.lower()
            if ".tmp" in lower or lower.endswith(".tmp"):
                continue
            if not (lower.endswith(".pth") or lower == "latest_state.pt"):
                continue

            full_path = root_path / fname
            try:
                stat = full_path.stat()
            except OSError:
                continue

            try:
                rel = full_path.relative_to(base_dir)
                display = rel.as_posix()
                category = _categorize_checkpoint_path(rel)
            except ValueError:
                display = full_path.name
                category = "other"

            sibling_meta = _read_sibling_fl_results_meta(full_path)
            ds_hint = sibling_meta.get("dataset") or _infer_dataset_from_path(full_path)
            if isinstance(ds_hint, str):
                ds_hint = ds_hint.lower().strip()
                if ds_hint not in SUPPORTED_DATASETS:
                    ds_hint = None

            model_hint = sibling_meta.get("model") or _infer_model_from_path(full_path)
            modified_str = datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")

            found.append(
                CheckpointInfo(
                    path=str(full_path.resolve()),
                    display_name=display,
                    category=category,
                    size_kb=round(stat.st_size / 1024.0, 1),
                    mtime=float(stat.st_mtime),
                    modified_str=modified_str,
                    dataset_hint=ds_hint,
                    model_hint=model_hint,
                )
            )

    found.sort(key=lambda item: item.mtime, reverse=True)
    return found


def extract_state_dict_and_meta(raw_obj: Any) -> Tuple[Dict[str, torch.Tensor], str, Dict[str, Any]]:
    """Unwrap raw state_dict, latest_state.pt, or wrapped checkpoint dictionaries."""
    if not isinstance(raw_obj, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(raw_obj).__name__}")

    meta_keys = (
        "schema_version",
        "client_id",
        "model_name",
        "model",
        "num_classes",
        "img_size",
        "image_size",
        "strategy",
        "dataset",
        "last_server_round",
        "best_eval_accuracy",
        "best_eval_round",
    )
    extra_meta = {k: raw_obj[k] for k in meta_keys if k in raw_obj}

    if isinstance(raw_obj.get("model_state_dict"), dict):
        fmt = "latest_state" if "schema_version" in raw_obj or "last_server_round" in raw_obj else "wrapped"
        return raw_obj["model_state_dict"], fmt, extra_meta

    for key in ("state_dict", "model_state", "weights"):
        if isinstance(raw_obj.get(key), dict):
            return raw_obj[key], "wrapped", extra_meta

    if "model" in raw_obj and isinstance(raw_obj["model"], dict):
        return raw_obj["model"], "wrapped", extra_meta

    tensor_entries = {k: v for k, v in raw_obj.items() if torch.is_tensor(v)}
    if tensor_entries and len(tensor_entries) == len(raw_obj):
        return tensor_entries, "state_dict", extra_meta

    if tensor_entries:
        return tensor_entries, "state_dict", extra_meta

    raise ValueError("Checkpoint does not contain a recognizable PyTorch state_dict.")


def inspect_checkpoint(checkpoint_path: Union[str, Path]) -> CheckpointInspection:
    """Load checkpoint onto CPU and inspect architecture, class count, and dataset hints."""
    ckpt_path = Path(checkpoint_path).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd, ckpt_format, extra_meta = extract_state_dict_and_meta(raw)

    keys = list(sd.keys())
    has_bn = any(k.startswith("bn1.") or k.startswith("bn2.") for k in keys)
    include_fc_bn = any(k.startswith("bn3.") for k in keys)
    detected_model = "baseline_bn" if has_bn else "baseline"

    meta_model = extra_meta.get("model_name") or extra_meta.get("model")
    if isinstance(meta_model, str) and meta_model.strip():
        norm = meta_model.lower().strip().replace("-", "_")
        if "bn" in norm and has_bn:
            detected_model = "baseline_bn"
        elif "bn" not in norm and not has_bn:
            detected_model = "baseline"

    num_classes: Optional[int] = None
    if "fc2.weight" in sd and sd["fc2.weight"].ndim == 2:
        num_classes = int(sd["fc2.weight"].shape[0])
    else:
        for k in reversed(keys):
            if k.endswith(".weight") and sd[k].ndim == 2:
                num_classes = int(sd[k].shape[0])
                break
    if num_classes is None and extra_meta.get("num_classes") is not None:
        num_classes = int(extra_meta["num_classes"])
    if num_classes is None:
        raise ValueError("Could not determine num_classes from checkpoint weights.")

    in_channels = 3
    if "conv1.weight" in sd and sd["conv1.weight"].ndim == 4:
        in_channels = int(sd["conv1.weight"].shape[1])

    sibling_meta = _read_sibling_fl_results_meta(ckpt_path)
    inferred_ds: Optional[str] = None
    for cand in (extra_meta.get("dataset"), sibling_meta.get("dataset"), _infer_dataset_from_path(ckpt_path)):
        if isinstance(cand, str) and cand.lower().strip() in SUPPORTED_DATASETS:
            ds_cand = cand.lower().strip()
            expected_cls = len(INFO[ds_cand]["label"])
            if expected_cls == num_classes:
                inferred_ds = ds_cand
                break
    if inferred_ds is None:
        inferred_ds = CLASS_COUNT_TO_DATASET.get(num_classes)

    detected_img_size: Optional[int] = None
    if "fc1.weight" in sd and sd["fc1.weight"].ndim == 2:
        flat_dim = int(sd["fc1.weight"].shape[1])
        detected_img_size = FLATTENED_DIM_TO_IMG_SIZE.get(flat_dim)
    if detected_img_size is None:
        for cand_sz in (
            extra_meta.get("img_size"),
            extra_meta.get("image_size"),
            sibling_meta.get("img_size"),
            sibling_meta.get("image_size"),
        ):
            if cand_sz is not None:
                try:
                    detected_img_size = parse_image_size(cand_sz)
                    break
                except ValueError:
                    pass
    if detected_img_size is None:
        detected_img_size = 28

    return CheckpointInspection(
        path=str(ckpt_path),
        model_name=detected_model,
        include_fc_bn=include_fc_bn,
        num_classes=num_classes,
        in_channels=in_channels,
        inferred_dataset=inferred_ds,
        checkpoint_format=ckpt_format,
        extra_meta=extra_meta,
        img_size=detected_img_size,
    )


def _resolve_torch_device(device: str = "auto") -> torch.device:
    req = str(device or "auto").lower().strip()
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ModelInferenceEngine:
    """Manages trained checkpoint loading, single-image prediction, and dataset evaluation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model: Optional[nn.Module] = None
        self.device: torch.device = torch.device("cpu")
        self.loaded_path: Optional[str] = None
        self.inspection: Optional[CheckpointInspection] = None
        self.model_name: Optional[str] = None
        self.dataset_name: Optional[str] = None
        self.img_size: int = 28
        self.total_params: int = 0
        self._raw_datasets: Dict[Tuple[str, str, int], Any] = {}

    def is_loaded(self) -> bool:
        return self.model is not None and self.inspection is not None

    def load_model(
        self,
        checkpoint_path: Union[str, Path],
        model_name: str = "auto",
        dataset_name: Optional[str] = None,
        device: str = "auto",
        img_size: Optional[Union[int, str]] = None,
    ) -> Dict[str, Any]:
        """Inspect and load a checkpoint onto the selected device in eval mode."""
        ckpt_path = Path(checkpoint_path).expanduser().resolve()
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd, _, _ = extract_state_dict_and_meta(raw)
        inspection = inspect_checkpoint(ckpt_path)

        resolved_size = inspection.img_size
        if img_size is not None and str(img_size).strip().lower() not in ("", "auto"):
            requested_size = parse_image_size(img_size)
            if requested_size != inspection.img_size:
                raise ValueError(
                    f"Image size mismatch: checkpoint expects {inspection.img_size}x{inspection.img_size} input, "
                    f"but {requested_size}x{requested_size} was selected."
                )
            resolved_size = requested_size

        req_model = str(model_name or "auto").lower().strip()
        resolved_model = inspection.model_name if req_model in ("", "auto") else req_model
        if resolved_model == "baseline_bn" and inspection.include_fc_bn:
            model = BaselineBN(
                num_classes=inspection.num_classes,
                in_channels=inspection.in_channels,
                input_size=(resolved_size, resolved_size),
                include_fc_bn=True,
            )
        else:
            model = get_model(
                model_name=resolved_model,
                num_classes=inspection.num_classes,
                in_channels=inspection.in_channels,
                input_size=(resolved_size, resolved_size),
            )

        model.load_state_dict(sd, strict=True)
        target_device = _resolve_torch_device(device)
        model.to(target_device)
        model.eval()

        total_params, _ = count_parameters(model)
        resolved_ds = (
            str(dataset_name).lower().strip()
            if dataset_name and str(dataset_name).strip()
            else inspection.inferred_dataset
        )

        with self._lock:
            self.model = model
            self.device = target_device
            self.loaded_path = str(ckpt_path)
            self.inspection = inspection
            self.model_name = resolved_model
            self.dataset_name = resolved_ds
            self.img_size = resolved_size
            self.total_params = total_params

        return {
            "path": str(ckpt_path),
            "filename": ckpt_path.name,
            "model_name": resolved_model,
            "num_classes": inspection.num_classes,
            "in_channels": inspection.in_channels,
            "dataset_name": resolved_ds,
            "img_size": resolved_size,
            "device": str(target_device),
            "total_params": total_params,
            "checkpoint_format": inspection.checkpoint_format,
            "extra_meta": inspection.extra_meta,
        }

    @staticmethod
    def load_image_file(path: Union[str, Path]) -> Image.Image:
        """Load a standard image file or .npy array into a detached PIL Image."""
        img_path = Path(path).expanduser().resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"Image file not found: {img_path}")

        if img_path.suffix.lower() == ".npy":
            arr = np.load(str(img_path))
            if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                arr = np.transpose(arr, (1, 2, 0))
            if arr.ndim == 3 and arr.shape[-1] == 1:
                arr = arr[:, :, 0]
            if np.issubdtype(arr.dtype, np.floating):
                if arr.max() <= 1.0 and arr.min() >= 0.0:
                    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
                elif arr.min() < 0.0 and arr.max() <= 1.0:
                    arr = (((arr + 1.0) * 0.5) * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    arr = arr.clip(0, 255).astype(np.uint8)
            else:
                arr = arr.clip(0, 255).astype(np.uint8)
            return Image.fromarray(arr).copy()

        with Image.open(img_path) as handle:
            return handle.copy()

    @staticmethod
    def preprocess_pil_image(
        pil_img: Image.Image,
        dataset_name: str,
        img_size: Union[int, str] = 28,
    ) -> torch.Tensor:
        """Apply the deterministic MedMNIST validation/test preprocessing transform."""
        resolved_size = parse_image_size(img_size)
        n_channels = get_dataset_n_channels(dataset_name)
        target_mode = "L" if n_channels == 1 else "RGB"
        converted = pil_img.convert(target_mode)
        if converted.size != (resolved_size, resolved_size):
            converted = converted.resize((resolved_size, resolved_size), Image.Resampling.BILINEAR)

        steps: List[Any] = [transforms.ToTensor()]
        if n_channels == 1:
            steps.append(transforms.Lambda(lambda x: x.repeat(3, 1, 1)))
        steps.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
        transform = transforms.Compose(steps)
        tensor = transform(converted)
        return tensor.unsqueeze(0)

    def _validate_dataset_class_match(self, dataset_name: str) -> str:
        if not self.is_loaded() or self.inspection is None:
            raise RuntimeError("No model is loaded. Please load a trained checkpoint first.")
        ds = str(dataset_name or self.dataset_name or "").lower().strip()
        if ds not in SUPPORTED_DATASETS or ds not in INFO:
            raise ValueError(f"Unsupported dataset '{dataset_name}'. Expected one of: {SUPPORTED_DATASETS}")
        ds_classes = len(INFO[ds]["label"])
        if ds_classes != self.inspection.num_classes:
            raise ValueError(
                f"Class count mismatch: loaded model outputs {self.inspection.num_classes} classes, "
                f"but dataset '{ds}' has {ds_classes} classes."
            )
        return ds

    def _validate_img_size_match(self, img_size: Optional[Union[int, str]] = None) -> int:
        if not self.is_loaded() or self.inspection is None:
            raise RuntimeError("No model is loaded. Please load a trained checkpoint first.")
        if img_size is None or str(img_size).strip().lower() in ("", "auto"):
            return self.img_size
        requested_size = parse_image_size(img_size)
        if requested_size != self.img_size:
            raise ValueError(
                f"Image size mismatch: loaded model expects {self.img_size}x{self.img_size} input, "
                f"but {requested_size}x{requested_size} was selected."
            )
        return requested_size

    def predict_image(
        self,
        image_source: Union[str, Path, Image.Image],
        dataset_name: Optional[str] = None,
        img_size: Optional[Union[int, str]] = None,
    ) -> SinglePredictionResult:
        """Run single-image inference and return ranked probabilities across all classes."""
        ds = self._validate_dataset_class_match(dataset_name or self.dataset_name or "")
        resolved_size = self._validate_img_size_match(img_size)

        if isinstance(image_source, Image.Image):
            pil_img = image_source.copy()
            source_desc = "In-memory / Dataset Sample"
        else:
            img_path = Path(image_source)
            pil_img = self.load_image_file(img_path)
            source_desc = str(img_path)

        orig_size = pil_img.size
        orig_mode = pil_img.mode
        batch = self.preprocess_pil_image(pil_img, ds, img_size=resolved_size)

        full_names, short_names = get_class_names(ds, self.inspection.num_classes)

        with self._lock:
            assert self.model is not None
            model = self.model
            device = self.device
            batch_dev = batch.to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = model(batch_dev)
                probs = torch.softmax(logits, dim=1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latency_ms = (time.perf_counter() - t0) * 1000.0

        logits_vec = logits.squeeze(0).detach().cpu().tolist()
        probs_vec = probs.squeeze(0).detach().cpu().tolist()
        pred_idx = int(np.argmax(probs_vec))

        ranked: List[Dict[str, Any]] = []
        for idx, (prob_val, logit_val) in enumerate(zip(probs_vec, logits_vec)):
            ranked.append(
                {
                    "class_id": idx,
                    "label": full_names[idx] if idx < len(full_names) else f"Class {idx}",
                    "short_label": short_names[idx] if idx < len(short_names) else f"Class {idx}",
                    "probability": float(prob_val),
                    "logit": float(logit_val),
                }
            )
        ranked.sort(key=lambda item: item["probability"], reverse=True)

        return SinglePredictionResult(
            predicted_index=pred_idx,
            predicted_label=full_names[pred_idx],
            predicted_short_label=short_names[pred_idx],
            confidence=float(probs_vec[pred_idx]),
            probabilities=ranked,
            latency_ms=float(latency_ms),
            original_size=orig_size,
            original_mode=orig_mode,
            dataset_name=ds,
            image_source=source_desc,
            preview_image=pil_img,
            img_size=resolved_size,
        )

    def get_dataset_sample(
        self,
        dataset_name: str,
        split: str = "val",
        index: Optional[int] = None,
        img_size: Union[int, str] = 28,
    ) -> Tuple[Image.Image, int, int, int]:
        """Fetch a raw PIL image and integer ground-truth label from MedMNIST split."""
        ds = str(dataset_name or "").lower().strip()
        if ds not in SUPPORTED_DATASETS or ds not in INFO:
            raise ValueError(f"Unsupported dataset '{dataset_name}'. Expected one of: {SUPPORTED_DATASETS}")
        resolved_size = parse_image_size(img_size)
        split_clean = "test" if str(split).lower().strip() == "test" else "val"

        key = (ds, split_clean, resolved_size)
        raw_ds = self._raw_datasets.get(key)
        if raw_ds is None:
            import medmnist as _medmnist

            info = INFO[ds]
            data_cls = getattr(_medmnist, info["python_class"])
            raw_ds = data_cls(split=split_clean, transform=None, download=True, size=resolved_size, mmap_mode="r")
            self._raw_datasets[key] = raw_ds

        total = len(raw_ds)
        idx = random.randrange(total) if index is None else max(0, min(int(index), total - 1))
        img, target = raw_ds[idx]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        label_int = int(np.asarray(target).reshape(-1)[0])
        return img.copy(), label_int, idx, total

    def evaluate_dataset(
        self,
        dataset_name: str,
        split: str = "val",
        batch_size: int = 64,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        dataset_override: Optional[Any] = None,
        img_size: Optional[Union[int, str]] = None,
    ) -> DatasetEvaluationResult:
        """Evaluate loaded model across the entire validation (or test) split."""
        ds = self._validate_dataset_class_match(dataset_name)
        resolved_size = self._validate_img_size_match(img_size)
        assert self.inspection is not None and self.model is not None and self.loaded_path is not None

        split_clean = "test" if str(split).lower().strip() == "test" else "val"
        num_classes = self.inspection.num_classes
        full_names, short_names = get_class_names(ds, num_classes)

        if dataset_override is not None:
            eval_ds = dataset_override
        else:
            _, val_ds, test_ds, _ = get_medmnist_datasets(
                dataset_name=ds,
                download=True,
                augment=False,
                load_val=(split_clean == "val"),
                img_size=resolved_size,
            )
            eval_ds = val_ds if split_clean == "val" else test_ds

        if eval_ds is None or len(eval_ds) == 0:
            raise RuntimeError(f"Dataset split '{split_clean}' for '{ds}' is empty or unavailable.")

        total_samples = len(eval_ds)
        loader = DataLoader(
            eval_ds,
            batch_size=max(1, int(batch_size)),
            shuffle=False,
            num_workers=0,
        )

        criterion = nn.CrossEntropyLoss()
        all_labels: List[int] = []
        all_preds: List[int] = []
        total_loss = 0.0
        processed = 0

        t_start = time.perf_counter()
        with self._lock:
            model = self.model
            device = self.device
            model.eval()
            with torch.no_grad():
                for images, labels in loader:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Evaluation cancelled by user.")

                    images_dev = images.to(device)
                    labels_flat = labels.view(-1).long()
                    labels_dev = labels_flat.to(device)

                    outputs = model(images_dev)
                    loss = criterion(outputs, labels_dev)
                    bs = images_dev.size(0)
                    total_loss += float(loss.item()) * bs

                    preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
                    all_preds.extend(preds.tolist())
                    all_labels.extend(labels_flat.cpu().numpy().tolist())

                    processed += bs
                    if progress_cb is not None:
                        progress_cb(min(processed, total_samples), total_samples)

        elapsed = max(1e-6, time.perf_counter() - t_start)
        labels_range = list(range(num_classes))

        cm = confusion_matrix(all_labels, all_preds, labels=labels_range)
        row_sums = cm.sum(axis=1, keepdims=True).astype(float)
        cm_norm = np.divide(
            cm.astype(float),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums > 0,
        )

        correct_samples = int(np.trace(cm))
        overall_acc = float(correct_samples / total_samples) if total_samples > 0 else 0.0
        avg_loss = float(total_loss / total_samples) if total_samples > 0 else 0.0

        prec_cls, rec_cls, f1_cls, support_cls = precision_recall_fscore_support(
            all_labels,
            all_preds,
            labels=labels_range,
            average=None,
            zero_division=0,
        )
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            all_labels,
            all_preds,
            labels=labels_range,
            average="macro",
            zero_division=0,
        )
        weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
            all_labels,
            all_preds,
            labels=labels_range,
            average="weighted",
            zero_division=0,
        )

        per_class: List[Dict[str, Any]] = []
        valid_class_accs: List[float] = []
        for idx in labels_range:
            tp = int(cm[idx, idx])
            supp = int(support_cls[idx])
            pred_cnt = int(cm[:, idx].sum())
            fp = pred_cnt - tp
            fn = supp - tp
            tn = total_samples - tp - fp - fn
            class_acc = (tp / supp) if supp > 0 else 0.0
            ovr_acc = ((tp + tn) / total_samples) if total_samples > 0 else 0.0
            spec = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            if supp > 0:
                valid_class_accs.append(class_acc)

            per_class.append(
                {
                    "class_id": idx,
                    "label": full_names[idx] if idx < len(full_names) else f"Class {idx}",
                    "short_label": short_names[idx] if idx < len(short_names) else f"Class {idx}",
                    "support": supp,
                    "predicted_count": pred_cnt,
                    "correct": tp,
                    "accuracy": float(class_acc),
                    "ovr_accuracy": float(ovr_acc),
                    "precision": float(prec_cls[idx]),
                    "recall": float(rec_cls[idx]),
                    "f1_score": float(f1_cls[idx]),
                    "specificity": float(spec),
                }
            )

        balanced_acc = float(np.mean(valid_class_accs)) if valid_class_accs else 0.0

        return DatasetEvaluationResult(
            dataset_name=ds,
            split=split_clean,
            model_path=self.loaded_path,
            model_name=self.model_name or self.inspection.model_name,
            device=str(self.device),
            num_classes=num_classes,
            class_names=full_names,
            short_class_names=short_names,
            total_samples=total_samples,
            correct_samples=correct_samples,
            loss=avg_loss,
            accuracy=overall_acc,
            balanced_accuracy=balanced_acc,
            macro_precision=float(macro_p),
            macro_recall=float(macro_r),
            macro_f1=float(macro_f1),
            weighted_precision=float(weighted_p),
            weighted_recall=float(weighted_r),
            weighted_f1=float(weighted_f1),
            confusion_matrix=cm.tolist(),
            confusion_matrix_normalized=cm_norm.tolist(),
            per_class=per_class,
            elapsed_seconds=float(elapsed),
            samples_per_sec=float(total_samples / elapsed),
            img_size=resolved_size,
        )


def export_evaluation_csv(result: DatasetEvaluationResult, filepath: Union[str, Path]) -> str:
    """Export evaluation summary, per-class metrics, and confusion matrix to a CSV report."""
    out_path = Path(filepath).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["SECTION", "METRIC", "VALUE"])
        writer.writerow(["Summary", "Dataset", result.dataset_name])
        writer.writerow(["Summary", "Image Size", f"{result.img_size}x{result.img_size}"])
        writer.writerow(["Summary", "Split", result.split])
        writer.writerow(["Summary", "Model Architecture", result.model_name])
        writer.writerow(["Summary", "Checkpoint Path", result.model_path])
        writer.writerow(["Summary", "Device", result.device])
        writer.writerow(["Summary", "Total Samples", result.total_samples])
        writer.writerow(["Summary", "Correct Samples", result.correct_samples])
        writer.writerow(["Summary", "Overall Accuracy", f"{result.accuracy:.6f}"])
        writer.writerow(["Summary", "Balanced Accuracy", f"{result.balanced_accuracy:.6f}"])
        writer.writerow(["Summary", "Average Loss", f"{result.loss:.6f}"])
        writer.writerow(["Summary", "Macro Precision", f"{result.macro_precision:.6f}"])
        writer.writerow(["Summary", "Macro Recall", f"{result.macro_recall:.6f}"])
        writer.writerow(["Summary", "Macro F1", f"{result.macro_f1:.6f}"])
        writer.writerow(["Summary", "Weighted Precision", f"{result.weighted_precision:.6f}"])
        writer.writerow(["Summary", "Weighted Recall", f"{result.weighted_recall:.6f}"])
        writer.writerow(["Summary", "Weighted F1", f"{result.weighted_f1:.6f}"])
        writer.writerow(["Summary", "Elapsed Seconds", f"{result.elapsed_seconds:.4f}"])
        writer.writerow(["Summary", "Throughput (samples/sec)", f"{result.samples_per_sec:.2f}"])

        writer.writerow([])
        writer.writerow(
            [
                "Class ID",
                "Class Label",
                "Short Label",
                "Support",
                "Predicted Count",
                "Correct (TP)",
                "Class Accuracy",
                "OvR Accuracy",
                "Precision",
                "Recall",
                "F1-Score",
                "Specificity",
            ]
        )
        for row in result.per_class:
            writer.writerow(
                [
                    row["class_id"],
                    row["label"],
                    row["short_label"],
                    row["support"],
                    row["predicted_count"],
                    row["correct"],
                    f"{row['accuracy']:.6f}",
                    f"{row['ovr_accuracy']:.6f}",
                    f"{row['precision']:.6f}",
                    f"{row['recall']:.6f}",
                    f"{row['f1_score']:.6f}",
                    f"{row['specificity']:.6f}",
                ]
            )
        writer.writerow(
            [
                "MACRO",
                "Macro Average",
                "Macro Avg",
                result.total_samples,
                result.total_samples,
                result.correct_samples,
                f"{result.balanced_accuracy:.6f}",
                "",
                f"{result.macro_precision:.6f}",
                f"{result.macro_recall:.6f}",
                f"{result.macro_f1:.6f}",
                "",
            ]
        )
        writer.writerow(
            [
                "WEIGHTED",
                "Weighted Average",
                "Weighted Avg",
                result.total_samples,
                result.total_samples,
                result.correct_samples,
                f"{result.accuracy:.6f}",
                "",
                f"{result.weighted_precision:.6f}",
                f"{result.weighted_recall:.6f}",
                f"{result.weighted_f1:.6f}",
                "",
            ]
        )

        writer.writerow([])
        writer.writerow(["CONFUSION MATRIX (Rows = True Label, Cols = Predicted Label)"])
        writer.writerow(["True \\ Pred"] + list(result.short_class_names))
        for idx, row_vals in enumerate(result.confusion_matrix):
            lbl = result.short_class_names[idx] if idx < len(result.short_class_names) else f"Class {idx}"
            writer.writerow([lbl] + list(row_vals))

    return str(out_path)


def export_evaluation_json(result: DatasetEvaluationResult, filepath: Union[str, Path]) -> str:
    """Export full evaluation result, per-class metrics, and confusion matrix to JSON."""
    out_path = Path(filepath).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2)
    return str(out_path)
