"""Offline prediction checks using explicitly synthetic checkpoints and images."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image

from experiments.predict import predict
from gui.runners.prediction_runner import PredictionRunner
from models import get_model
from utils.prediction_metadata import read_prediction_metadata


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.checkpoint = self.directory / "final_model.pth"
        self.image = self.directory / "image.png"
        self.metadata = {
            "dataset": "bloodmnist", "model": "baseline_bn", "num_classes": 8,
            "image_size": 128, "adaptive_pool": True, "bn_policy": "client_local",
            "client_id": 0, "strategy": "fedbns", "checkpoint_round": 30,
            "checkpoint_selection": "final_round", "complete_model": True,
            "normalization_mean": [.5] * 3, "normalization_std": [.5] * 3,
            "synthetic_test": True,
        }
        self.checkpoint.touch()

    def write_metadata(self):
        self.checkpoint.with_suffix(".metadata.json").write_text(json.dumps(self.metadata), encoding="utf-8")

    def test_rejects_incomplete_bn_and_missing_metadata(self):
        with self.assertRaisesRegex(ValueError, "Copy the checkpoint"):
            read_prediction_metadata(self.checkpoint)
        self.metadata["complete_model"] = False
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "site-specific BN"):
            read_prediction_metadata(self.checkpoint)

    def test_requires_site_and_valid_label_map(self):
        del self.metadata["client_id"]
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "client_id"):
            read_prediction_metadata(self.checkpoint)
        self.metadata.update(client_id=0, num_classes=11)
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "class count"):
            predict(self.checkpoint, self.image)

    def test_real_cpu_worker_both_datasets_and_resolutions(self):
        # No training or downloads: verify complete inference, not accuracy.
        torch.set_num_threads(1)
        for dataset, size, classes in (("bloodmnist", 128, 8), ("organamnist", 224, 11)):
            with self.subTest(dataset=dataset):
                self.metadata.update(dataset=dataset, image_size=size, num_classes=classes)
                model = get_model("baseline_bn", classes, input_size=(size, size), adaptive_pool=True)
                torch.save(model.state_dict(), self.checkpoint)
                self.write_metadata()
                Image.new("L" if dataset == "organamnist" else "RGB", (size, size), 128).save(self.image)
                runner = PredictionRunner()
                try:
                    result = runner.predict(sys.executable, self.checkpoint, self.image)
                finally:
                    runner.close()
                self.assertEqual(result["dataset"], dataset)
                self.assertEqual(result["client_id"], 0)
                self.assertEqual(result["checkpoint_round"], 30)
                self.assertEqual({row["class_id"] for row in result["scores"]}, set(range(classes)))
                self.assertAlmostEqual(sum(row["probability"] for row in result["scores"]), 1, places=5)

    @patch("gui.runners.prediction_runner.subprocess.Popen")
    def test_worker_surfaces_process_errors(self, popen):
        process = popen.return_value
        process.communicate.return_value = ("", "Traceback\nValueError: wrong model\n")
        process.returncode = 1
        with self.assertRaisesRegex(RuntimeError, "wrong model"):
            PredictionRunner().predict(sys.executable, self.checkpoint, self.image)

    @patch("gui.runners.prediction_runner.subprocess.Popen")
    def test_worker_rejects_invalid_json_and_kills_timeout(self, popen):
        process = popen.return_value
        process.communicate.return_value = ("not JSON", "")
        process.returncode = 0
        with self.assertRaisesRegex(RuntimeError, "unreadable"):
            PredictionRunner().predict(sys.executable, self.checkpoint, self.image)
        process.communicate.side_effect = [subprocess.TimeoutExpired("predict", 1), ("", "")]
        with self.assertRaisesRegex(RuntimeError, "exceeded"):
            PredictionRunner().predict(sys.executable, self.checkpoint, self.image, timeout=1)
        process.kill.assert_called_once()

    def test_close_stops_only_owned_process_and_prevents_relaunch(self):
        runner = PredictionRunner()
        runner.process = process = Mock()
        process.poll.return_value = None
        runner.close()
        process.terminate.assert_called_once()
        with patch("gui.runners.prediction_runner.subprocess.Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "closed"):
                runner.predict(sys.executable, self.checkpoint, self.image)
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
