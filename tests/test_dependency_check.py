"""Dependency errors should identify the worker interpreter before training."""

import io
import unittest
from unittest.mock import patch

from utils.dependency_check import require_training_dependencies


class DependencyCheckTests(unittest.TestCase):
    def test_missing_package_names_exact_interpreter(self):
        with patch("utils.dependency_check.importlib.util.find_spec",
                   side_effect=lambda module: None if module in ("medmnist", "sklearn") else object()), \
             patch("utils.dependency_check.sys.executable", "/example/env/bin/python"):
            with self.assertRaises(RuntimeError) as error:
                require_training_dependencies()
        self.assertIn("/example/env/bin/python -m pip install", str(error.exception))
        self.assertIn("medmnist>=3.0.0", str(error.exception))
        self.assertIn("scikit-learn>=1.0.0", str(error.exception))

    def test_present_dependencies_do_not_import_torch(self):
        with patch("utils.dependency_check.importlib.util.find_spec", return_value=object()):
            self.assertIsNone(require_training_dependencies())

    def test_execute_checks_before_preparing_jobs(self):
        from experiments.run_high_resolution import main
        with patch("sys.argv", ["run_high_resolution", "--execute"]), \
             patch("experiments.run_high_resolution.require_training_dependencies", side_effect=RuntimeError("missing medmnist")), \
             patch("experiments.run_high_resolution.prepare_jobs") as prepare, \
             patch("sys.stderr", new_callable=io.StringIO) as errors:
            with self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("missing medmnist", errors.getvalue())
        prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
