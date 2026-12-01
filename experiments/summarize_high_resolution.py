"""Summarize verified campaign runs, seed variation and final-round error counts."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from experiments.run_high_resolution import completed_artifact


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    root = Path(root)
    jobs = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows, errors, missing = [], [], []
    for job in jobs:
        marker = Path(job["directory"]) / "completed.json"
        artifact = completed_artifact(job)
        if not marker.exists() or artifact is None or json.loads(marker.read_text())["signature"] != job["signature"]:
            missing.append({"directory": job["directory"], "status": "missing_or_incomplete"})
            continue
        report = json.loads(artifact.read_text(encoding="utf-8"))
        cfg = job["config"]
        strategy = "centralized" if job["kind"] == "centralized" else cfg["strategies"][0]
        control_aggregation = (report.get("metadata", {}).get("control_aggregation", "legacy_uniform")
                               if strategy in ("scaffold", "fedbns") else "not_applicable")
        row = {"dataset": cfg["dataset"], "image_size": cfg["image_size"], "seed": cfg["seed"],
               "strategy": strategy, "control_aggregation": control_aggregation,
               "aggregation_protocol": report.get("metadata", {}).get("aggregation_protocol",
                   "legacy_uniform_controls_v0" if strategy in ("scaffold", "fedbns") else "not_applicable"),
               "num_clients": None if job["kind"] == "centralized" else cfg["num_clients"],
               "partition": "pooled_train" if job["kind"] == "centralized" else cfg["partitions"][0],
               "artifact": str(artifact)}
        if job["kind"] == "centralized":
            # Final-epoch endpoint matches the FL final-round reporting rule.
            metrics = report["final_model_metrics"]
            row.update({k: metrics[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "balanced_accuracy")})
            row.update({"elapsed_seconds": report["resource_metrics"]["training_time_seconds"],
                        "total_parameter_payload_bytes": 0})
            row.update(report["convergence"])
            cm = metrics["confusion_matrix"]
        else:
            row.update(report["final_round"])
            row.update(report["communication"])
            row.update(report["convergence"])
            cm = next(c["matrix"] for c in report["confusion_matrices"]
                      if c["round"] == row["round"] and c["client_id"] == "pooled")
        rows.append(row)
        confusions = sorted(((count, true, pred) for true, line in enumerate(cm)
                             for pred, count in enumerate(line) if true != pred and count), reverse=True)
        errors.extend({"dataset": row["dataset"], "image_size": row["image_size"], "seed": row["seed"],
                       "strategy": row["strategy"], "partition": row["partition"], "num_clients": row["num_clients"],
                       "control_aggregation": control_aggregation, "aggregation_protocol": row["aggregation_protocol"],
                       "true_class": true, "predicted_class": pred, "count": count}
                      for count, true, pred in confusions[:10])
    write_csv(root / "capstone_summary.csv", rows)
    write_csv(root / "top_confusions.csv", errors)
    write_csv(root / "incomplete_runs.csv", missing)
    groups = defaultdict(list)
    group_keys = ("dataset", "image_size", "strategy", "num_clients", "partition", "control_aggregation", "aggregation_protocol")
    for row in rows:
        groups[tuple(row[k] for k in group_keys)].append(row)
    summaries = []
    measures = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "worst_client_accuracy",
                "client_accuracy_std", "client_accuracy_variance", "elapsed_seconds", "total_parameter_payload_bytes",
                "rounds_to_target", "epochs_to_target", "seconds_to_target", "parameter_payload_bytes_to_target")
    for key, records in groups.items():
        summary = dict(zip(group_keys, key))
        summary["seeds_completed"] = len(records)
        for metric in measures:
            values = [r[metric] for r in records if isinstance(r.get(metric), (int, float))]
            summary[metric + "_n"] = len(values)
            summary[metric + "_mean"] = mean(values) if values else None
            summary[metric + "_std"] = stdev(values) if len(values) > 1 else None
        summary["target_reached_runs"] = sum(bool(r.get("target_reached")) for r in records)
        summaries.append(summary)
    write_csv(root / "capstone_mean_std.csv", summaries)
    print(f"Summarized {len(rows)} verified runs; {len(missing)} missing/incomplete. "
          "Target statistics include reached runs only; inspect metric_n and target_reached_runs.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir")
    args = parser.parse_args()
    summarize(args.output_dir)


if __name__ == "__main__":
    main()
