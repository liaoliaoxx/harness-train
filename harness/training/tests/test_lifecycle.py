import json
import os
import tempfile
import unittest
from pathlib import Path

from harness.training.lifecycle import LaunchRecorder, reconcile_stale_launches, write_json


class FakeExperiment:
    def __init__(self, root):
        self.output_root = root
        self.config_path = root / "source-config.json"
        self.config = {"experimentId": "test"}
        self.training = {"actorConcurrency": 5}
        write_json(self.config_path, self.config)
        write_json(root / "manifests" / "experiment.json", {"status": "prepared"})


class LifecycleTest(unittest.TestCase):
    def test_launch_freezes_config_and_records_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = FakeExperiment(Path(directory))
            recorder = LaunchRecorder(experiment, "train-rl", ["runner", "train-rl"])
            recorder.start()
            recorder.finish(RuntimeError("boom"))
            launch = json.loads(recorder.path.read_text(encoding="utf-8"))
            manifest = json.loads((experiment.output_root / "manifests" / "experiment.json").read_text())
            self.assertEqual(launch["status"], "failed")
            self.assertEqual(launch["effectiveTraining"]["actorConcurrency"], 5)
            self.assertTrue((recorder.root / "experiment-config.json").is_file())
            self.assertTrue((recorder.root / "effective-config.json").is_file())
            self.assertEqual(len(launch["effectiveConfigSha256"]), 64)
            self.assertEqual(manifest["status"], "failed")

    def test_reconciles_dead_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launch_path = root / "manifests" / "launches" / "dead" / "launch.json"
            write_json(root / "manifests" / "experiment.json", {
                "status": "running",
                "activeLaunch": "dead",
            })
            write_json(launch_path, {
                "launchId": "dead",
                "status": "running",
                "pid": max(os.getpid() + 1000000, 99999999),
                "processStartTicks": "missing",
            })
            self.assertEqual(reconcile_stale_launches(root), ["dead"])
            self.assertEqual(json.loads(launch_path.read_text())["status"], "failed")
            manifest = json.loads((root / "manifests" / "experiment.json").read_text())
            self.assertEqual(manifest["status"], "failed")
            self.assertNotIn("activeLaunch", manifest)

    def test_successful_relaunch_clears_previous_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = FakeExperiment(Path(directory))
            manifest_path = experiment.output_root / "manifests" / "experiment.json"
            write_json(manifest_path, {
                "status": "failed",
                "failure": {"type": "RuntimeError", "message": "old failure"},
                "failedAt": "2026-09-15T00:00:00+00:00",
            })
            recorder = LaunchRecorder(experiment, "train-rl", ["runner", "train-rl"])
            recorder.start()
            running = json.loads(manifest_path.read_text())
            self.assertEqual(running["status"], "running")
            self.assertNotIn("failure", running)
            self.assertNotIn("failedAt", running)

            recorder.finish()
            completed = json.loads(manifest_path.read_text())
            self.assertEqual(completed["status"], "partial_complete")
            self.assertNotIn("failure", completed)
            self.assertNotIn("failedAt", completed)


if __name__ == "__main__":
    unittest.main()
