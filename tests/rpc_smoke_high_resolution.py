"""Optional subprocess smoke test with tiny synthetic NPZs; no dataset download.

Run from the repository root. Results are pipeline checks, never research results.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml


def verify_checkpoints(campaign):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from PIL import Image
    from experiments.predict import predict
    from models import get_model
    from models.utils import is_bn_key

    torch.set_num_threads(1)
    jobs = json.loads((Path(campaign) / "manifest.json").read_text())
    for job in jobs:
        marker = json.loads((Path(job["directory"]) / "completed.json").read_text())
        if job["kind"] != "federated":
            continue
        directory = Path(marker["artifact"]).parent
        cfg = job["config"]
        classes = 8 if cfg["dataset"] == "bloodmnist" else 11
        model = get_model("baseline_bn", classes, input_size=(cfg["image_size"],) * 2, adaptive_pool=True)
        shared = torch.load(directory / "final_model.pth", weights_only=True, map_location="cpu")
        paths = list((directory / "clients").glob("client_*/final_model.pth"))
        assert len(paths) == cfg["num_clients"]
        example = directory / "synthetic_example.png"
        Image.new("RGB", (cfg["image_size"],) * 2, (120, 130, 110)).save(example)
        for path in paths:
            metadata = json.loads(path.with_suffix(".metadata.json").read_text())
            assert metadata["checkpoint_round"] == cfg["rounds"]
            local = torch.load(path, weights_only=True, map_location="cpu")
            for name, tensor in shared.items():
                if cfg["strategies"][0] not in ("fedbn", "fedbns") or not is_bn_key(model, name):
                    assert torch.equal(tensor, local[name]), name
            assert len(predict(path, example)["scores"]) == classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", required=True, help="New directory under results/")
    parser.add_argument("--dataset", choices=["bloodmnist", "organamnist"], default="bloodmnist")
    parser.add_argument("--image_size", type=int, choices=[128, 224], default=128)
    parser.add_argument("--strategies", nargs="+", choices=["fedavg", "fedbn", "scaffold", "fedbns"],
                        default=["fedavg", "fedbns"])
    args = parser.parse_args()
    root = Path(args.output_dir).resolve()
    if root.exists():
        raise ValueError("Use a new output directory for this synthetic smoke test")
    data = root / "synthetic_data"
    data.mkdir(parents=True)
    rng = np.random.default_rng(42)
    arrays = {}
    classes = 8 if args.dataset == "bloodmnist" else 11
    channels = (3,) if args.dataset == "bloodmnist" else ()
    for split, n in (("train", classes * 4), ("val", classes), ("test", classes * 2)):
        arrays[f"{split}_images"] = rng.integers(0, 256, (n, args.image_size, args.image_size, *channels), dtype=np.uint8)
        arrays[f"{split}_labels"] = (np.arange(n) % classes).reshape(-1, 1)
    np.savez_compressed(data / f"{args.dataset}_{args.image_size}.npz", **arrays)
    config = yaml.safe_load(Path("configs/high_resolution.yaml").read_text())
    config["data_root"] = str(data)
    config["batch_size"] = 4
    config["stages"]["smoke"].update({"datasets": [args.dataset], "image_sizes": [args.image_size],
                                       "partitions": ["iid"], "client_counts": [2], "rounds": 2})
    config["stages"]["smoke"]["strategies"] = args.strategies
    config_path = root / "synthetic_config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    campaign = root / "campaign"
    subprocess.run([sys.executable, "-m", "experiments.run_high_resolution", "--config", str(config_path),
                    "--stage", "smoke", "--output_dir", str(campaign), "--execute"], check=True)
    subprocess.run([sys.executable, "-m", "experiments.summarize_high_resolution", str(campaign)], check=True)
    jobs = json.loads((campaign / "manifest.json").read_text())
    assert all((Path(job["directory"]) / "completed.json").exists() for job in jobs)
    verify_checkpoints(campaign)
    print(f"Synthetic centralized + {', '.join(args.strategies)} RPC smoke passed.")


if __name__ == "__main__":
    main()
