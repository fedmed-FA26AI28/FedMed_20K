"""Analytical regressions for unequal-size client control aggregation.

No dataset downloads, GPU or training runs. Exercise the actual strategy entry
points and serialized Flower payloads, including partial participation.
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from flwr.common import Code, Status, FitRes, ndarrays_to_parameters, parameters_to_ndarrays

from algorithms import get_strategy
from algorithms.control_variates import ControlAggregation, load_client_train_examples
from experiments.run_high_resolution import completed_artifact, copy_partition_for_jobs, prepare_jobs
from experiments.summarize_high_resolution import summarize
from models.utils import get_parameters, get_bn_mask


class ControlWeightingTests(unittest.TestCase):
    def strategy(self, method, mode="sample_weighted", counts=None, infer_counts=False, model=None):
        model = model if model is not None else torch.nn.Linear(1, 1, bias=False)
        strategy = get_strategy(
            method, model=model, num_total_clients=2, min_fit_clients=2,
            min_evaluate_clients=2, min_available_clients=2, early_stop_patience=0,
            control_aggregation=mode,
            client_train_examples=None if infer_counts else (counts or {"0": 90, "1": 10}),
        )
        strategy._current_global_params = get_parameters(model)
        # Isolate the numerical aggregation from unrelated plot/history I/O.
        strategy._finalize_fit_aggregation = lambda **kwargs: {
            **kwargs["metrics_aggregated"], "round_time_seconds": 0.0}
        return strategy

    def response(self, strategy, cid, delta, n=None, model_value=None):
        model = [np.full_like(g, model_value if model_value is not None else 10 * (cid + 1))
                 for g in strategy._current_global_params]
        controls = [np.full(g.shape, delta, dtype=np.float64) for g in model]
        return (SimpleNamespace(cid=f"random-proxy-{cid}"), FitRes(
            Status(Code.OK, "ok"), ndarrays_to_parameters(model + controls),
            n if n is not None else (90 if cid == 0 else 10), {"client_id": cid}))

    def test_population_mean_preserved_across_full_and_partial_rounds(self):
        for method in ("scaffold", "fedbns"):
            with self.subTest(method=method):
                strategy = self.strategy(method)
                local_c = {0: 0.0, 1: 0.0}
                rounds = [([1, 0], {0: 1.0, 1: 3.0}), ([1], {1: 5.0}), ([0], {0: 2.0})]
                for rnd, (participants, updates) in enumerate(rounds, 1):
                    replies = [self.response(strategy, cid, updates[cid] - local_c[cid])
                               for cid in participants]
                    local_c.update(updates)
                    parameters, metrics = strategy.aggregate_fit(rnd, replies, [])
                    expected = .9 * local_c[0] + .1 * local_c[1]
                    np.testing.assert_allclose(strategy.server_control_variate[0], [[expected]], atol=1e-12)
                    # The weighted correction directions cancel at the server.
                    self.assertAlmostEqual(.9 * (expected - local_c[0]) + .1 * (expected - local_c[1]), 0)
                    expected_model = sum((90 if cid == 0 else 10) * 10 * (cid + 1) for cid in participants)
                    expected_model /= sum(90 if cid == 0 else 10 for cid in participants)
                    np.testing.assert_allclose(parameters_to_ndarrays(parameters)[0], [[expected_model]])
                    self.assertAlmostEqual(metrics["control_population_weight_sum"],
                                           sum(.9 if cid == 0 else .1 for cid in participants))
                    self.assertEqual(metrics["control_aggregation"], "sample_weighted")
                metadata = strategy.get_summary()
                self.assertEqual(metadata["aggregation_protocol"], "sample_weighted_controls_v1")
                self.assertEqual(metadata["control_population_weights"], {"0": .9, "1": .1})

    def test_full_first_round_can_establish_fixed_counts(self):
        for method in ("scaffold", "fedbns"):
            with self.subTest(method=method):
                strategy = self.strategy(method, infer_counts=True)
                strategy.aggregate_fit(1, [self.response(strategy, 0, 1), self.response(strategy, 1, 3)], [])
                strategy.aggregate_fit(2, [self.response(strategy, 1, 2)], [])
                np.testing.assert_allclose(strategy.server_control_variate[0], [[1.4]])
                self.assertEqual(strategy.control_aggregation.counts, {"0": 90, "1": 10})

    def test_partial_first_round_requires_population_counts(self):
        for method in ("scaffold", "fedbns"):
            with self.subTest(method=method):
                strategy = self.strategy(method, infer_counts=True)
                with self.assertRaisesRegex(ValueError, "Partial participation"):
                    strategy.aggregate_fit(1, [self.response(strategy, 1, 3)], [])
                np.testing.assert_array_equal(strategy.server_control_variate[0], [[0]])

    def test_arrival_order_does_not_change_corrected_result(self):
        for method in ("scaffold", "fedbns"):
            with self.subTest(method=method):
                a, b = self.strategy(method), self.strategy(method)
                replies = [self.response(a, 0, 1.123456789), self.response(a, 1, -3.123456789)]
                pa, _ = a.aggregate_fit(1, replies, [])
                pb, _ = b.aggregate_fit(1, replies[::-1], [])
                np.testing.assert_array_equal(a.server_control_variate[0], b.server_control_variate[0])
                np.testing.assert_array_equal(parameters_to_ndarrays(pa)[0], parameters_to_ndarrays(pb)[0])

    def test_legacy_mode_retains_uniform_controls_and_sample_weighted_model(self):
        for method in ("scaffold", "fedbns"):
            with self.subTest(method=method):
                strategy = self.strategy(method, mode="legacy_uniform")
                parameters, _ = strategy.aggregate_fit(1,
                    [self.response(strategy, 0, 1), self.response(strategy, 1, 3)], [])
                np.testing.assert_allclose(strategy.server_control_variate[0], [[2]])
                np.testing.assert_allclose(parameters_to_ndarrays(parameters)[0], [[11]])
                self.assertEqual(strategy.get_summary()["aggregation_protocol"], "legacy_uniform_controls_v0")

    def test_corrected_fedbns_does_not_clip_server_control_mean(self):
        for mode, expected in (("sample_weighted", 8.4), ("legacy_uniform", 5.0)):
            with self.subTest(mode=mode):
                strategy = self.strategy("fedbns", mode=mode)
                strategy.aggregate_fit(1,
                    [self.response(strategy, 0, 8), self.response(strategy, 1, 12)], [])
                np.testing.assert_allclose(strategy.server_control_variate[0], [[expected]])

    def test_fedbns_keeps_bn_local_and_its_controls_zero(self):
        model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.BatchNorm1d(1))
        strategy = self.strategy("fedbns", model=model)
        before = [a.copy() for a in strategy._current_global_params]
        parameters, _ = strategy.aggregate_fit(1,
            [self.response(strategy, 0, 1), self.response(strategy, 1, 3)], [])
        for original, actual, control, bn in zip(before, parameters_to_ndarrays(parameters),
                                                 strategy.server_control_variate, get_bn_mask(model)):
            if bn:
                np.testing.assert_array_equal(original, actual)
                np.testing.assert_array_equal(control, np.zeros_like(control))
            else:
                np.testing.assert_allclose(control, np.full_like(control, 1.2))

    def test_bad_counts_ids_and_payloads_fail_before_control_mutation(self):
        for method in ("scaffold", "fedbns"):
            for corruption in ("count", "zero_counts", "duplicate", "unknown", "missing_control", "nan", "shape"):
                with self.subTest(method=method, corruption=corruption):
                    strategy = self.strategy(method)
                    replies = [self.response(strategy, 0, 1), self.response(strategy, 1, 3)]
                    if corruption == "count":
                        replies[1][1].num_examples = 11
                    elif corruption == "zero_counts":
                        for _, response in replies:
                            response.num_examples = 0
                    elif corruption == "duplicate":
                        replies[1][1].metrics["client_id"] = 0
                    elif corruption == "unknown":
                        replies[1][1].metrics["client_id"] = 2
                    else:
                        arrays = parameters_to_ndarrays(replies[1][1].parameters)
                        if corruption == "missing_control":
                            arrays = arrays[:1]
                        elif corruption == "nan":
                            arrays[-1][:] = np.nan
                        else:
                            arrays[-1] = np.zeros(3)
                        replies[1][1].parameters = ndarrays_to_parameters(arrays)
                    before = [c.copy() for c in strategy.server_control_variate]
                    with self.assertRaises(ValueError):
                        strategy.aggregate_fit(1, replies, [])
                    for a, b in zip(before, strategy.server_control_variate):
                        np.testing.assert_array_equal(a, b)

    def test_partition_uses_training_indices_and_validates_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partition.json"
            data = {"num_clients": 2, "clients": {
                "0": {"indices": [0, 1, 2], "num_samples": 3, "test_indices": [0]},
                "1": {"train_indices": [3], "test_indices": [1, 2, 3]}}}
            path.write_text(json.dumps(data))
            self.assertEqual(load_client_train_examples(path), {"0": 3, "1": 1})
            data["clients"]["0"]["num_samples"] = 99
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "disagrees"):
                load_client_train_examples(path)
        for counts in ({"0": 1}, {"0": 0, "1": 2}, {"0": 1.5, "1": 2}):
            with self.assertRaises(ValueError):
                ControlAggregation(2, client_train_examples=counts)


class ProtocolReportingTests(unittest.TestCase):
    def test_archived_partition_copy_checks_hash_and_preserves_source(self):
        config = yaml.safe_load(Path("configs/diagnostic_seed45.yaml").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {"dataset": "bloodmnist", "seed": 45, "num_clients": 4,
                    "partition_mode": "dirichlet_0.1", "clients": {
                        str(cid): {"indices": [cid], "test_indices": [cid]} for cid in range(4)}}
            source = root / "source.json"
            source.write_text(json.dumps(data))
            jobs = prepare_jobs(config, "ablation", root / "campaign")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                copy_partition_for_jobs(jobs, source)
            # Use a synthetic hash for the small fixture, never the real pin.
            import hashlib
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            for job in jobs:
                job["config"]["expected_partition_sha256"] = digest
            original = source.read_bytes()
            copy_partition_for_jobs(jobs, source)
            copied = list((root / "campaign" / "partitions").rglob("*.json"))
            self.assertEqual(len(copied), 1)
            self.assertEqual(copied[0].read_bytes(), original)
            self.assertEqual(source.read_bytes(), original)
            data["seed"] = 46
            source.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "does not match"):
                copy_partition_for_jobs(jobs, source)

    def test_summary_does_not_pool_legacy_and_corrected_runs(self):
        config = yaml.safe_load(Path("configs/diagnostic_seed45.yaml").read_text())
        config["rounds"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = []
            for mode in ("sample_weighted", "legacy_uniform"):
                cfg = copy.deepcopy(config)
                cfg["control_aggregation"] = mode
                job = prepare_jobs(cfg, "ablation", root / mode)[-1]
                directory = Path(job["directory"])
                directory.mkdir(parents=True)
                protocol = f"{mode}_controls_" + ("v1" if mode == "sample_weighted" else "v0")
                row = {"round": 1, "fit_clients": 4, "evaluation_responses": 4,
                       "fit_failures": 0, "eval_failures": 0, "accuracy": .5}
                report = {"metadata": {"control_aggregation": mode, "aggregation_protocol": protocol},
                          "final_round": row, "rounds": [row], "communication": {}, "convergence": {},
                          "clients": [{"round": 1, "client_id": cid} for cid in range(4)],
                          "confusion_matrices": [{"round": 1, "client_id": "pooled", "matrix": [[1, 0], [1, 0]]}]}
                artifact = directory / "experiment_metrics.json"
                artifact.write_text(json.dumps(report))
                (directory / "completed.json").write_text(json.dumps({"signature": job["signature"], "artifact": str(artifact)}))
                jobs.append(job)
            (root / "manifest.json").write_text(json.dumps(jobs))
            rows = summarize(root)
            self.assertEqual({r["control_aggregation"] for r in rows}, {"sample_weighted", "legacy_uniform"})
            import csv
            with (root / "capstone_mean_std.csv").open(newline="") as stream:
                groups = list(csv.DictReader(stream))
            self.assertEqual(len(groups), 2)
            self.assertTrue(all(r["seeds_completed"] == "1" for r in groups))

    def test_campaign_signature_and_completion_distinguish_protocols(self):
        config = yaml.safe_load(Path("configs/diagnostic_seed45.yaml").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            jobs = prepare_jobs(config, "ablation", tmp)
            self.assertEqual(len(jobs), 4)
            legacy = copy.deepcopy(config)
            legacy["control_aggregation"] = "legacy_uniform"
            old_jobs = prepare_jobs(legacy, "ablation", tmp)
            self.assertTrue(all(a["signature"] != b["signature"] for a, b in zip(jobs, old_jobs)))
            job = jobs[-1]
            root = Path(job["directory"])
            root.mkdir(parents=True)
            report_path = root / "experiment_metrics.json"
            report = {"metadata": {"control_aggregation": "legacy_uniform"},
                      "final_round": {"round": 30}, "rounds": [], "clients": []}
            for rnd in range(1, 31):
                report["rounds"].append({"round": rnd, "fit_clients": 4, "evaluation_responses": 4,
                                         "fit_failures": 0, "eval_failures": 0})
                report["clients"].extend({"round": rnd, "client_id": cid} for cid in range(4))
            report_path.write_text(json.dumps(report))
            self.assertIsNone(completed_artifact(job))
            report["metadata"]["control_aggregation"] = "sample_weighted"
            report_path.write_text(json.dumps(report))
            self.assertEqual(completed_artifact(job), report_path)


if __name__ == "__main__":
    unittest.main()
