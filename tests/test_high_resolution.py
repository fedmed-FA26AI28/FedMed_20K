"""Offline regression tests; all images and labels here are synthetic."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml
from flwr.common import Code, Status, FitRes, EvaluateRes, ndarrays_to_parameters, parameters_to_ndarrays
from torch.utils.data import DataLoader, TensorDataset

from algorithms import get_strategy
from client.client import FedMedAIClient
from client.train import train
from datasets.medmnist_code import get_medmnist_datasets
from datasets.partition import iid_partition
from experiments.predict import predict
from experiments.run_high_resolution import prepare_jobs
from models import get_model
from models.utils import get_parameters, get_bn_mask
from monitoring.classification import metrics_from_confusion_matrix, aggregate_evaluation_metrics
from monitoring.experiment import ExperimentMetrics, parameter_bytes
from monitoring.metrics import FLMetricsRecorder


torch.set_num_threads(1)


class ClassificationTests(unittest.TestCase):
    def test_missing_classes_and_pooled_f1(self):
        a = [[9, 1, 0], [0, 0, 0], [0, 0, 0]]
        b = [[0, 0, 0], [9, 1, 0], [0, 0, 0]]
        records = [(10, {"accuracy": metrics_from_confusion_matrix(cm)["accuracy"],
                          "confusion_matrix_json": json.dumps(cm)}) for cm in (a, b)]
        pooled = aggregate_evaluation_metrics(records + [(0, {"accuracy": 0})])
        expected = metrics_from_confusion_matrix(np.array(a) + b)
        self.assertAlmostEqual(pooled["f1_macro"], expected["f1_macro"])
        self.assertNotAlmostEqual(pooled["f1_macro"], np.mean([metrics_from_confusion_matrix(c)["f1_macro"] for c in (a, b)]))
        self.assertEqual(pooled["evaluated_clients"], 2)
        self.assertAlmostEqual(pooled["client_accuracy_variance"], .16)
        self.assertEqual(len(expected["support_class"]), 3)
        with self.assertRaises(ValueError):
            aggregate_evaluation_metrics([(999, records[0][1])])

    def test_iid_exhaustive_and_repeatable(self):
        data = SimpleNamespace(labels=np.repeat(np.arange(8), 20))
        train_part, test_part = iid_partition(data, 4, 42, data)
        self.assertEqual(train_part, iid_partition(data, 4, 42))
        self.assertEqual(sorted(sum(train_part, [])), list(range(160)))
        for indices in train_part + test_part:
            self.assertEqual(np.bincount(data.labels[indices]).tolist(), [5] * 8)

    def test_campaign_covers_required_axes(self):
        config = yaml.safe_load(Path("configs/high_resolution.yaml").read_text())
        jobs = prepare_jobs(config, "core", "results/test_manifest")
        self.assertEqual(len(jobs), 84)
        self.assertEqual(len({j["directory"] for j in jobs}), len(jobs))
        self.assertTrue(all(j["config"]["adaptive_pool"] for j in jobs))

    def test_target_not_reached_is_not_reported_as_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = ExperimentMetrics(.9)
            recorder.rounds = [{"round": 1, "accuracy": .5, "elapsed_seconds": 2,
                                "cumulative_parameter_payload_bytes": 123}]
            report = recorder.export(tmp, {})
            self.assertFalse(report["convergence"]["target_reached"])
            self.assertIsNone(report["convergence"]["rounds_to_target"])
            self.assertIsNone(report["convergence"]["seconds_to_target"])


class NativeDatasetTests(unittest.TestCase):
    def test_official_npz_shape_and_mapped_storage(self):
        for dataset, size, channels in (("bloodmnist", 128, 3), ("organamnist", 224, 1)):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                shape = (2, size, size, 3) if channels == 3 else (2, size, size)
                arrays = {f"{split}_images": np.full(shape, 127, np.uint8) for split in ("train", "val", "test")}
                arrays.update({f"{split}_labels": np.array([[0], [1]]) for split in ("train", "val", "test")})
                np.savez_compressed(Path(tmp) / f"{dataset}_{size}.npz", **arrays)
                train_set, val, test, classes = get_medmnist_datasets(dataset, download=False, data_root=tmp, image_size=size)
                self.assertIsInstance(train_set.imgs, np.memmap)
                self.assertEqual(tuple(train_set[0][0].shape), (3, size, size))
                self.assertTrue(torch.equal(test[0][0], test[0][0]))
                self.assertEqual(classes, 8 if channels == 3 else 11)
                self.assertEqual(len(val), 2)
                del train_set, val, test


class TrainingTests(unittest.TestCase):
    def test_validation_selects_checkpoint_even_when_test_is_tracked(self):
        model = torch.nn.Linear(2, 2)
        loader = DataLoader(TensorDataset(torch.ones(2, 2), torch.tensor([0, 1])), batch_size=2)
        values = [(.2, .9), (.5, .1), (.3, .1), (.1, 1.0)]
        with patch("client.train._evaluate_split", side_effect=values):
            result = train(model, loader, torch.optim.SGD(model.parameters(), lr=.01), 2, "cpu",
                           val_loader=loader, test_loader=loader, early_stop_patience=0, lr_patience=0)
        self.assertEqual(result["best_epoch"], 1)
        self.assertEqual(result["bta_epoch"], 2)
        self.assertEqual(len(result["history"]["epoch_time_seconds"]), 2)

    def test_cnn_parameter_count_and_legacy_compatibility(self):
        legacy = get_model("baseline_bn", 8)
        counts = []
        for size in (28, 128, 224):
            model = get_model("baseline_bn", 8, input_size=(size, size), adaptive_pool=True)
            model.load_state_dict(legacy.state_dict(), strict=True)
            counts.append(sum(p.numel() for p in model.parameters()))
            model.eval()
            self.assertEqual(tuple(model(torch.zeros(1, 3, size, size)).shape), (1, 8))
        self.assertEqual(len(set(counts)), 1)

    def test_two_client_round_all_methods_and_resolutions(self):
        status = Status(code=Code.OK, message="ok")
        with tempfile.TemporaryDirectory() as tmp, patch("torch.cuda.is_available", return_value=False), \
             patch("client.client.ClientPingLogger") as ping, patch.object(FedMedAIClient, "_save_client_plots"):
            ping.return_value.log_ping.return_value = {}
            for size, dataset, classes in ((128, "bloodmnist", 8), (224, "organamnist", 11)):
                for method in ("fedavg", "fedbn", "scaffold", "fedbns"):
                    with self.subTest(size=size, method=method):
                        directory = Path(tmp) / f"{method}_{size}"
                        model = get_model("baseline_bn", classes, input_size=(size, size), adaptive_pool=True)
                        initial = ndarrays_to_parameters(get_parameters(model))
                        bn_mask = get_bn_mask(model)
                        clients = []
                        for cid in range(2):
                            loader = DataLoader(TensorDataset(torch.randn(2, 3, size, size) + cid,
                                                              torch.tensor([cid, cid + 1])), batch_size=2)
                            client = FedMedAIClient(cid, loader, loader, num_classes=classes, local_epochs=1,
                                      learning_rate=.01, lr_mode="fixed", optimizer_name="sgd", auto_resume=False,
                                      save_local_metrics=True, device_type="pc", strategy=method,
                                      client_dir=directory / str(cid), image_size=size, adaptive_pool=True, dataset_name=dataset)
                            clients.append(client)
                        proxies = [SimpleNamespace(cid=str(cid)) for cid in range(2)]
                        manager = SimpleNamespace(num_available=lambda: 2,
                                                  sample=lambda **kwargs: proxies[:kwargs["num_clients"]])
                        recorder = FLMetricsRecorder(model=model)
                        kwargs = {"model": model, "num_total_clients": 2} if method in ("scaffold", "fedbns") else ({"model": model} if method == "fedbn" else {})
                        strategy = get_strategy(method, min_fit_clients=2, min_evaluate_clients=2, min_available_clients=2,
                                   initial_parameters=initial, early_stop_patience=0, local_test=True, metrics_recorder=recorder,
                                   evaluate_metrics_aggregation_fn=aggregate_evaluation_metrics,
                                   on_fit_config_fn=lambda r: {"server_round": r, "total_rounds": 1, "local_epochs": 1,
                                                              "learning_rate": .01, "lr_mode": "fixed", "optimizer": "sgd"},
                                   **kwargs)
                        metrics = ExperimentMetrics(target_accuracy=1.0)
                        metrics.attach(strategy)
                        instructions = strategy.configure_fit(1, initial, manager)
                        fits = []
                        for proxy, ins in instructions:
                            arrays, n, values = clients[int(proxy.cid)].fit(parameters_to_ndarrays(ins.parameters), ins.config)
                            fits.append((proxy, FitRes(status, ndarrays_to_parameters(arrays), n, values)))
                        shared, _ = strategy.aggregate_fit(1, fits, [])
                        self.assertIsNotNone(shared)
                        evaluations = []
                        for proxy, ins in strategy.configure_evaluate(1, shared, manager):
                            loss, n, values = clients[int(proxy.cid)].evaluate(parameters_to_ndarrays(ins.parameters), ins.config)
                            evaluations.append((proxy, EvaluateRes(status, loss, n, values)))
                        strategy.aggregate_evaluate(1, evaluations, [])
                        report = metrics.export(directory, {"bn_policy": "client_local" if method in ("fedbn", "fedbns") else "global"})
                        self.assertEqual(report["final_round"]["evaluated_examples"], 4)
                        self.assertEqual(report["final_round"]["fit_clients"], 2)
                        self.assertGreater(report["final_round"]["client_train_seconds_sum"], 0)
                        self.assertEqual(len(recorder.parameter_client_records), 2)
                        self.assertEqual(len(recorder.parameter_layer_records), sum(recorder.parameter_metric_mask))
                        self.assertEqual(report["communication"]["total_parameter_payload_bytes"],
                                         2 * parameter_bytes(instructions[0][1].parameters) +
                                         sum(parameter_bytes(r.parameters) for _, r in fits) + 2 * parameter_bytes(shared))
                        if method in ("fedbn", "fedbns"):
                            for before, after, is_bn in zip(parameters_to_ndarrays(initial), parameters_to_ndarrays(shared), bn_mask):
                                if is_bn:
                                    np.testing.assert_array_equal(before, after)
                            self.assertFalse(torch.equal(clients[0].model.bn1.running_mean, model.bn1.running_mean))
                        client = clients[0]
                        checkpoint = client._save_checkpoint("final_model.pth")
                        from PIL import Image
                        image = directory / "example.png"
                        Image.new("RGB", (size, size), color=(130, 120, 100)).save(image)
                        result = predict(checkpoint, image)
                        self.assertEqual(len(result["scores"]), classes)
                        self.assertAlmostEqual(sum(s["probability"] for s in result["scores"]), 1.0, places=5)
                        metadata_path = checkpoint.with_suffix(".metadata.json")
                        metadata = json.loads(metadata_path.read_text())
                        metadata["complete_model"] = False
                        metadata_path.write_text(json.dumps(metadata))
                        with self.assertRaisesRegex(ValueError, "site-specific BN"):
                            predict(checkpoint, image)


if __name__ == "__main__":
    unittest.main()
