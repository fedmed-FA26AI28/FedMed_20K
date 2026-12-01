"""Fixed-population control weights for the sample-weighted FL objective.

With c = sum_i p_i c_i, update c by sum_{i in S} p_i delta_c_i.
Unlike model averaging over responding clients, these weights must not be
renormalized over S. The legacy mode retains the previous hybrid protocol.
"""

import json
from pathlib import Path

import numpy as np


CONTROL_AGGREGATIONS = ("sample_weighted", "legacy_uniform")


def client_id(result):
    proxy, response = result
    # Flower proxy IDs can change on reconnect; prefer the logical site ID.
    return str(response.metrics.get("client_id", proxy.cid))


def load_client_train_examples(partition_path):
    """Read training counts only; never use local test sizes for weights."""
    partition = json.loads(Path(partition_path).read_text(encoding="utf-8"))
    counts = {}
    for cid, entry in partition["clients"].items():
        indices = entry.get("indices", entry.get("train_indices"))
        if indices is None:
            raise ValueError(f"Missing training indices for client {cid}")
        counts[str(cid)] = len(indices)
        if entry.get("num_samples", len(indices)) != len(indices):
            raise ValueError(f"Training count disagrees with indices for client {cid}")
    if len(counts) != partition["num_clients"]:
        raise ValueError("Partition client count does not match its entries")
    return counts


class ControlAggregation:
    def __init__(self, num_total_clients, mode="sample_weighted", client_train_examples=None):
        if mode not in CONTROL_AGGREGATIONS:
            raise ValueError(f"control_aggregation must be one of {CONTROL_AGGREGATIONS}")
        if num_total_clients < 1:
            raise ValueError("num_total_clients must be positive")
        self.mode = mode
        self.num_total_clients = int(num_total_clients)
        self.counts = None
        if client_train_examples is not None:
            self._set_counts(client_train_examples)

    def _set_counts(self, counts):
        normalized = {}
        for cid, n in counts.items():
            if int(n) != n or n <= 0:
                raise ValueError("Expected positive integer population training counts")
            normalized[str(cid)] = int(n)
        if len(normalized) != self.num_total_clients:
            raise ValueError("Expected a positive integer training count for every population client")
        self.counts = normalized

    def order(self, results):
        # Fix floating-point accumulation order independently of RPC arrival.
        if self.mode == "legacy_uniform":
            return results
        ids = [client_id(result) for result in results]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate logical client_id in control updates")
        return sorted(results, key=client_id)

    def weights(self, results):
        if self.mode == "legacy_uniform":
            return [1.0 / max(self.num_total_clients, len(results))] * len(results)
        ids = [client_id(result) for result in results]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate logical client_id in control updates")
        if self.counts is None:
            # Direct Python users may establish counts in a full first round.
            # A partial first round cannot reveal the population denominator.
            if len(results) != self.num_total_clients:
                raise ValueError("Partial participation requires population training counts; pass client_train_examples")
            self._set_counts({client_id(result): result[1].num_examples for result in results})
        for cid, (_, response) in zip(ids, results):
            if cid not in self.counts or response.num_examples != self.counts[cid]:
                raise ValueError(f"Training count or client_id changed for client {cid}; start a fresh run")
        total = sum(self.counts.values())
        return [self.counts[cid] / total for cid in ids]

    def metadata(self):
        return {
            "control_aggregation": self.mode,
            "aggregation_protocol": ("sample_weighted_controls_v1" if self.mode == "sample_weighted"
                                     else "legacy_uniform_controls_v0"),
            "model_aggregation": "sample_weighted_responding_clients",
            "client_train_examples": self.counts,
            "control_population_weights": (
                {cid: n / sum(self.counts.values()) for cid, n in self.counts.items()}
                if self.mode == "sample_weighted" and self.counts else None),
        }


def validate_control_payload(arrays, global_parameters):
    """Fail before mutating state when a corrected-protocol update is unusable.

    Silently dropping an already committed client delta would break c=sum p_i c_i.
    Recovering failed/dropped client state needs a fresh run (or an explicit
    transactional resume protocol), rather than silently continuing.
    """
    if len(arrays) != 2 * len(global_parameters):
        raise ValueError("Control methods require both model and delta-control arrays (2M payload)")
    for i, array in enumerate(arrays):
        reference = global_parameters[i % len(global_parameters)]
        if array.shape != reference.shape or not np.isfinite(array).all():
            raise ValueError("Invalid model/control payload: wrong shape or NaN/Inf; start a fresh run")
