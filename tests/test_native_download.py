"""Offline regressions for transient download errors and partial archives."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import numpy as np

from datasets.native_cache import _download_archive, prepare_native_cache


class NativeDownloadTests(unittest.TestCase):
    def test_504_retries_then_atomically_publishes_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bloodmnist_128.npz"
            calls = []

            def download(url, root, filename, md5):
                calls.append((url, root, filename, md5))
                self.assertFalse(archive.exists())
                if len(calls) < 3:
                    raise HTTPError(url, 504, "Gateway Time-out", {}, None)
                (Path(root) / filename).write_bytes(b"verified-fixture")

            with patch("torchvision.datasets.utils.download_url", side_effect=download), \
                 patch("datasets.native_cache.time.sleep") as sleep:
                _download_archive("https://example.invalid/official.npz", archive, "official-md5")
            self.assertEqual(len(calls), 3)
            self.assertTrue(all(c[2:] == ("bloodmnist_128.npz.part", "official-md5") for c in calls))
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 4])
            self.assertEqual(archive.read_bytes(), b"verified-fixture")
            self.assertFalse(archive.with_suffix(".npz.part").exists())

    def test_exhausted_retries_explain_local_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bloodmnist_128.npz"
            error = HTTPError("https://example.invalid", 504, "Gateway Time-out", {}, None)
            with patch("torchvision.datasets.utils.download_url", side_effect=error) as download, \
                 patch("datasets.native_cache.time.sleep"), \
                 self.assertRaisesRegex(RuntimeError, "--data_root") as result:
                _download_archive(error.url, archive, "official-md5")
            self.assertEqual(download.call_count, 3)
            self.assertIs(result.exception.__cause__, error)
            self.assertFalse(archive.exists())

    def test_permanent_http_error_does_not_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            error = HTTPError("https://example.invalid", 404, "Not Found", {}, None)
            with patch("torchvision.datasets.utils.download_url", side_effect=error) as download, \
                 patch("datasets.native_cache.time.sleep") as sleep, \
                 self.assertRaisesRegex(RuntimeError, "404"):
                _download_archive(error.url, Path(tmp) / "bloodmnist_128.npz", "official-md5")
            self.assertEqual(download.call_count, 1)
            sleep.assert_not_called()

    def test_interrupted_transfer_keeps_partial_file_out_of_archive_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bloodmnist_128.npz"

            def download(url, root, filename, md5):
                (Path(root) / filename).write_bytes(b"partial")
                raise URLError("connection interrupted")

            with patch("torchvision.datasets.utils.download_url", side_effect=download), \
                 patch("datasets.native_cache.time.sleep"), self.assertRaises(RuntimeError):
                _download_archive("https://example.invalid", archive, "official-md5")
            self.assertFalse(archive.exists())
            self.assertTrue(archive.with_suffix(".npz.part").exists())

    def test_existing_local_npz_avoids_network_and_still_maps_native_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bloodmnist_128.npz"
            arrays = {f"{split}_images": np.zeros((1, 128, 128, 3), np.uint8)
                      for split in ("train", "val", "test")}
            arrays.update({f"{split}_labels": np.zeros((1, 1), np.int64)
                           for split in ("train", "val", "test")})
            np.savez_compressed(archive, **arrays)
            with patch("datasets.native_cache._download_archive") as download:
                cache = prepare_native_cache("bloodmnist", 128, tmp)
            download.assert_not_called()
            mapped = np.load(cache / "train_images.npy", mmap_mode="r")
            self.assertIsInstance(mapped, np.memmap)
            self.assertEqual(mapped.shape, (1, 128, 128, 3))
            del mapped


if __name__ == "__main__":
    unittest.main()
