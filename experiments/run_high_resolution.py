"""Prepare reproducible native-resolution campaigns; training requires --execute."""

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

import yaml
from utils.dependency_check import require_training_dependencies

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def prepare_jobs(config, stage, output, overrides=None):
    base = {k: v for k, v in config.items() if k != "stages"}
    # Include the protocol in signatures, even for callers with an older YAML.
    base.setdefault("control_aggregation", "sample_weighted")
    if base["control_aggregation"] not in ("sample_weighted", "legacy_uniform"):
        raise ValueError("Unknown control_aggregation")
    grid = {**config["stages"][stage], **(overrides or {})}
    output = Path(output).resolve()
    if base.get("model") != "baseline_bn" or not base.get("adaptive_pool"):
        raise ValueError("This campaign requires baseline_bn with adaptive_pool=true for every method")
    rounds = int(grid.get("rounds", base["rounds"]))
    if rounds < 1:
        raise ValueError("rounds must be positive")
    jobs = []
    for dataset, size, seed in itertools.product(grid["datasets"], grid["image_sizes"], grid["seeds"]):
        if dataset not in ("bloodmnist", "organamnist") or size not in (128, 224):
            raise ValueError("Expected BloodMNIST/OrganAMNIST at native 128 or 224")
        cell = f"{dataset}_{size}_seed{seed}"
        cfg = {**base, "dataset": dataset, "datasets": [dataset], "image_size": size,
               "seed": seed, "rounds": rounds,
               "partition_dir": str(output / "partitions" / f"{dataset}_{size}")}
        if grid.get("centralized", False):
            directory = output / cell / "centralized"
            jobs.append(_job("centralized", directory, cfg, ["-m", "experiments.train_centralized",
                         "--epochs", str(rounds * int(base["local_epochs"])), "--track_test_each_epoch",
                         "--save_dir", str(directory)]))
        for clients, partition, strategy in itertools.product(grid["client_counts"], grid["partitions"], grid["strategies"]):
            if clients < 2 or strategy not in ("fedavg", "fedbn", "scaffold", "fedbns"):
                raise ValueError("Expected >=2 clients and FedAvg/FedBN/SCAFFOLD/FedBNS")
            if partition not in ("iid", "dirichlet_0.1", "dirichlet_0.3", "dirichlet_1.0"):
                raise ValueError("Unsupported campaign partition")
            directory = output / cell / f"clients{clients}" / partition / strategy
            run_cfg = {**cfg, "num_clients": clients, "min_clients": clients,
                       "partitions": [partition], "strategies": [strategy]}
            jobs.append(_job("federated", directory, run_cfg, ["-m", "experiments.run_simulation",
                         "--output_dir", str(directory)]))
    return jobs


def _job(kind, directory, config, arguments):
    config_path = directory / "run_config.yaml"
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return {"kind": kind, "directory": str(directory), "signature": signature,
            "config": config, "config_path": str(config_path),
            "command": [sys.executable, *arguments, "--config", str(config_path)]}


def completed_artifact(job):
    root = Path(job["directory"])
    if job["kind"] == "centralized":
        path = root / "centralized_results.json"
        if not path.exists():
            return None
        report = json.loads(path.read_text(encoding="utf-8"))
        expected = job["config"]["rounds"] * job["config"]["local_epochs"]
        return path if report["training_summary"]["total_epochs_run"] == expected else None
    candidates = list(root.rglob("experiment_metrics.json"))
    if len(candidates) != 1:
        return None
    report = json.loads(candidates[0].read_text(encoding="utf-8"))
    expected_control = job["config"].get("control_aggregation")
    if (job["config"]["strategies"][0] in ("scaffold", "fedbns") and expected_control is not None
            and report.get("metadata", {}).get("control_aggregation") != expected_control):
        return None
    final = report.get("final_round") or {}
    expected = job["config"]["num_clients"]
    # Do not silently treat a partial federation as a completed comparison.
    valid = (len(report["rounds"]) == job["config"]["rounds"] and
             all(r.get("fit_clients") == expected and r.get("evaluation_responses", r.get("evaluated_clients")) == expected
                 and len({c["client_id"] for c in report["clients"] if c["round"] == r["round"]}) == expected
                 and r.get("fit_failures") == 0 and r.get("eval_failures") == 0 for r in report["rounds"]) and
             final.get("round") == job["config"]["rounds"])
    return candidates[0] if valid else None


def copy_partition_for_jobs(jobs, source):
    """Copy a matched archived partition into the new campaign; preserve source."""
    payload = Path(source).read_bytes()
    partition = json.loads(payload)
    digest = hashlib.sha256(payload).hexdigest()
    destinations = set()
    for job in jobs:
        if job["kind"] != "federated":
            continue
        cfg = job["config"]
        if any(partition.get(key) != expected for key, expected in (
            ("dataset", cfg["dataset"]), ("seed", cfg["seed"]),
            ("num_clients", cfg["num_clients"]), ("partition_mode", cfg["partitions"][0]))):
            raise ValueError("Archived partition does not match every selected federated job")
        if cfg.get("expected_partition_sha256") not in (None, digest):
            raise ValueError("Archived partition SHA256 does not match the diagnostic configuration")
        if cfg.get("local_test") and not all("test_indices" in c for c in partition["clients"].values()):
            raise ValueError("Archived partition has no local test indices")
        tag = "_localtest" if cfg.get("local_test") else ""
        name = (f"partition_{cfg['dataset']}_{cfg['partitions'][0]}{tag}"
                f"_seed{cfg['seed']}_clients{cfg['num_clients']}.json")
        destination = Path(cfg["partition_dir"]) / name
        if destination.exists() and destination.read_bytes() != payload:
            raise ValueError(f"Different partition already exists at {destination}; use a new output directory")
        destinations.add(destination)
    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    print(f"Verified archived partition {digest}; copied to {len(destinations)} campaign location(s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/high_resolution.yaml")
    parser.add_argument("--stage", choices=["smoke", "core", "ablation", "iid", "clients"], default="smoke")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--datasets", nargs="+", choices=["bloodmnist", "organamnist"])
    parser.add_argument("--image_sizes", nargs="+", type=int, choices=[128, 224])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--control_aggregation", choices=["sample_weighted", "legacy_uniform"])
    parser.add_argument("--partition_file", help="Copy a matched archived partition into the fresh campaign")
    parser.add_argument("--execute", action="store_true", help="Run training; default only writes manifest/configs")
    parser.add_argument("--resume", action="store_true", help="Skip only verified complete jobs with matching configuration")
    args = parser.parse_args()
    if args.execute:
        try:
            require_training_dependencies()
        except RuntimeError as exc:
            parser.exit(2, f"{exc}\n")
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.data_root:
        config["data_root"] = str(Path(args.data_root).resolve())
    if args.control_aggregation:
        config["control_aggregation"] = args.control_aggregation
    output = Path(args.output_dir or f"results/high_resolution/{args.stage}").resolve()
    overrides = {k: getattr(args, k) for k in ("datasets", "image_sizes", "seeds", "rounds") if getattr(args, k) is not None}
    jobs = prepare_jobs(config, args.stage, output, overrides)
    output.mkdir(parents=True, exist_ok=True)
    # Preserve the previous configuration so a dry run cannot mask a changed run.
    for job in jobs:
        path = Path(job["config_path"])
        if path.exists() and yaml.safe_load(path.read_text(encoding="utf-8")) != job["config"]:
            raise ValueError(f"Configuration changed in {path}; use a new output directory")
    if args.partition_file:
        copy_partition_for_jobs(jobs, args.partition_file)
    for job in jobs:
        path = Path(job["config_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(job["config"], sort_keys=False), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    print(f"Prepared {len(jobs)} jobs ({sum(j['kind'] == 'federated' for j in jobs)} FL) in {output}")
    if not args.execute:
        print("No downloads or training started. Add --execute to run, then summarize with experiments.summarize_high_resolution.")
        return
    for index, job in enumerate(jobs, 1):
        marker = Path(job["directory"]) / "completed.json"
        if marker.exists():
            previous = json.loads(marker.read_text(encoding="utf-8"))
            if args.resume and previous["signature"] == job["signature"] and completed_artifact(job):
                print(f"[{index}/{len(jobs)}] Skipped verified complete {job['directory']}")
                continue
            raise RuntimeError(f"Output already completed: {job['directory']}; use --resume or a new output_dir")
        if list(Path(job["directory"]).rglob("experiment_metrics.json")) or (Path(job["directory"]) / "centralized_results.json").exists():
            raise RuntimeError(f"Unverified previous results in {job['directory']}; use a new output_dir")
        print(f"[{index}/{len(jobs)}] Running {job['directory']}", flush=True)
        subprocess.run(job["command"], cwd=PROJECT_ROOT, check=True)
        artifact = completed_artifact(job)
        if artifact is None:
            raise RuntimeError(f"Incomplete run: inspect logs in {job['directory']}")
        marker.write_text(json.dumps({"signature": job["signature"], "artifact": str(artifact)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
