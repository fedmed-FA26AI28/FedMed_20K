"""CPU inference in the dashboard's selected Python environment."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PredictionRunner:
    def __init__(self):
        self.process = None
        self._lock = threading.Lock()
        self._closed = False

    def predict(self, python, checkpoint, image, timeout=120):
        command = [str(python or sys.executable), "-m", "experiments.predict",
                   "--checkpoint", str(checkpoint), "--image", str(image), "--device", "cpu"]
        env = os.environ.copy()
        env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        with self._lock:
            if self._closed:
                raise RuntimeError("Prediction was closed")
            if self.process is not None and self.process.poll() is None:
                raise RuntimeError("A prediction is already running")
            self.process = process = subprocess.Popen(
                command, cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.communicate()
            raise RuntimeError(f"Prediction exceeded {timeout} seconds. Check the selected Python environment and model.") from exc
        if process.returncode:
            detail = next((line.strip() for line in reversed(stderr.splitlines()) if line.strip()), "Prediction process failed")
            raise RuntimeError(detail)
        try:
            result = json.loads(stdout)
        except ValueError as exc:
            raise RuntimeError("Prediction returned unreadable results. Check the selected Python environment.") from exc
        if not isinstance(result, dict) or not result.get("scores"):
            raise RuntimeError("Prediction did not return class scores")
        return result

    def close(self):
        with self._lock:
            self._closed = True
            process = self.process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
