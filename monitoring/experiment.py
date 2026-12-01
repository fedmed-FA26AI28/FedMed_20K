"""Capstone evaluation records, independent of the legacy BTA/BMCTA report.

Communication counts serialized parameter tensor bytes at the strategy boundary.
They include model/control updates and evaluation broadcasts, but exclude gRPC,
configuration/metric messages, initialization RPCs, and retransmissions below the
application boundary. Counts are therefore a payload measurement, not wire traffic.
"""

import csv
import json
import time
from pathlib import Path

from monitoring.classification import aggregate_evaluation_metrics, metrics_from_confusion_matrix


def parameter_bytes(parameters):
    return sum(len(tensor) for tensor in parameters.tensors)


def _write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class ExperimentMetrics:
    def __init__(self, target_accuracy=0.9):
        if not 0 <= target_accuracy <= 1:
            raise ValueError("target_accuracy must be a fraction in [0, 1]")
        self.target_accuracy = float(target_accuracy)
        self.started = None
        self.rounds = []
        self.clients = []
        self.confusions = []
        self.traffic = []
        self.fit_times = {}

    def record_dispatch(self, server_round, phase, instructions):
        if self.started is None:
            self.started = time.perf_counter()
        if phase == "fit":
            self.fit_times[server_round] = time.perf_counter()
        self.traffic.append({"round": server_round, "phase": phase, "direction": "downlink",
                             "messages": len(instructions),
                             "parameter_payload_bytes": sum(parameter_bytes(ins.parameters) for _, ins in instructions)})

    def attach(self, strategy):
        """Instrument the actual selected strategy, including custom overrides."""
        for phase in ("fit", "evaluate"):
            name = "configure_" + phase
            original = getattr(strategy, name)

            def configure(server_round, parameters, client_manager, _original=original, _phase=phase):
                instructions = _original(server_round, parameters, client_manager)
                self.record_dispatch(server_round, _phase, instructions)
                return instructions

            setattr(strategy, name, configure)

        original_fit = strategy.aggregate_fit

        def aggregate_fit(server_round, results, failures):
            self.traffic.append({"round": server_round, "phase": "fit", "direction": "uplink",
                                 "messages": len(results),
                                 "parameter_payload_bytes": sum(parameter_bytes(res.parameters) for _, res in results)})
            value = original_fit(server_round, results, failures)
            times = [float(res.metrics["training_time"]) for _, res in results if "training_time" in res.metrics]
            self.fit_times[(server_round, "summary")] = {
                "fit_round_seconds": time.perf_counter() - self.fit_times.get(server_round, time.perf_counter()),
                "client_train_seconds_sum": sum(times),
                "client_train_seconds_max": max(times) if times else None,
                "fit_clients": len(results), "fit_failures": len(failures),
            }
            # Keep the control diagnostic alongside the classification curve.
            if value[1]:
                for key in ("control_aggregation", "control_population_weight_sum", "server_c_norm"):
                    if key in value[1]:
                        self.fit_times[(server_round, "summary")][key] = value[1][key]
            return value

        strategy.aggregate_fit = aggregate_fit
        original_evaluate = strategy.aggregate_evaluate

        def aggregate_evaluate(server_round, results, failures):
            value = original_evaluate(server_round, results, failures)
            metrics = aggregate_evaluation_metrics([(res.num_examples, res.metrics) for _, res in results])
            if not metrics:
                return value
            row = {"round": server_round,
                   "elapsed_seconds": time.perf_counter() - self.started if self.started is not None else None,
                   **self.fit_times.get((server_round, "summary"), {}),
                   **{k: v for k, v in metrics.items() if k != "confusion_matrix_json"},
                   "evaluation_responses": len(results),
                   "eval_failures": len(failures)}
            row["cumulative_parameter_payload_bytes"] = sum(t["parameter_payload_bytes"] for t in self.traffic)
            row["parameter_payload_bytes"] = sum(t["parameter_payload_bytes"] for t in self.traffic if t["round"] == server_round)
            self.rounds.append(row)
            if "confusion_matrix_json" in metrics:
                self.confusions.append({"round": server_round, "client_id": "pooled",
                                        "matrix": json.loads(metrics["confusion_matrix_json"])})
            for proxy, res in results:
                m = res.metrics
                client = {"round": server_round, "client_id": m.get("client_id", proxy.cid),
                          "num_examples": res.num_examples, "loss": res.loss}
                client.update({k: m[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "balanced_accuracy") if k in m})
                self.clients.append(client)
                if "confusion_matrix_json" in m:
                    self.confusions.append({"round": server_round, "client_id": client["client_id"],
                                            "matrix": json.loads(m["confusion_matrix_json"])})
            return value

        strategy.aggregate_evaluate = aggregate_evaluate
        return strategy

    def export(self, save_dir, metadata):
        root = Path(save_dir)
        root.mkdir(parents=True, exist_ok=True)
        reached = next((r for r in self.rounds if r["accuracy"] >= self.target_accuracy), None)
        final = self.rounds[-1] if self.rounds else None
        total = sum(t["parameter_payload_bytes"] for t in self.traffic)
        per_class = []
        for record in self.confusions:
            metrics = metrics_from_confusion_matrix(record["matrix"])
            for index, support in enumerate(metrics["support_class"]):
                per_class.append({"round": record["round"], "client_id": record["client_id"],
                                  "class_id": index, "support": support,
                                  "precision": metrics["precision_class"][index],
                                  "recall": metrics["recall_class"][index],
                                  "f1": metrics["f1_score_class"][index]})
        report = {
            "metadata": metadata,
            "definitions": {
                "macro_average": "All dataset classes; undefined scores are zero",
                "pooled_metrics": "Computed from summed confusion counts, not averaged client F1",
                "fairness": "Population variance/std and worst accuracy over nonempty evaluated clients; not patient-demographic fairness",
                "communication": "Serialized parameter tensor bytes incl. model/control payloads and eval broadcasts; excludes metrics/config, gRPC framing, initial RPCs and transport retransmissions",
                "inference": metadata.get("bn_policy"),
                "checkpoint_endpoint": "Final scheduled round; BTA/BMCTA remain separate best-observed test metrics",
            },
            "final_round": final,
            "convergence": {
                "target_accuracy": self.target_accuracy,
                "evaluation_split": "test",
                "interpretation": "Descriptive test trajectory; not a tuning or checkpoint-selection criterion",
                "target_reached": reached is not None,
                "rounds_to_target": reached["round"] if reached else None,
                "seconds_to_target": reached["elapsed_seconds"] if reached else None,
                "parameter_payload_bytes_to_target": reached["cumulative_parameter_payload_bytes"] if reached else None,
            },
            "communication": {
                "total_parameter_payload_bytes": total,
                "uplink_parameter_payload_bytes": sum(t["parameter_payload_bytes"] for t in self.traffic if t["direction"] == "uplink"),
                "downlink_parameter_payload_bytes": sum(t["parameter_payload_bytes"] for t in self.traffic if t["direction"] == "downlink"),
            },
            "rounds": self.rounds, "clients": self.clients,
            "confusion_matrices": self.confusions,
        }
        _write_csv(root / "classification_round_metrics.csv", self.rounds)
        _write_csv(root / "classification_client_metrics.csv", self.clients)
        _write_csv(root / "per_class_metrics.csv", per_class)
        _write_csv(root / "communication_metrics.csv", self.traffic)
        (root / "experiment_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
