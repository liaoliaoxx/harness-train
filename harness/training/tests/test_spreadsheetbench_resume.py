import json
import shutil
import tempfile
import unittest
from pathlib import Path

from experiments.spreadsheet_sft_rl.run_experiment import Experiment as BaseExperiment
from harness.training.runners.spreadsheetbench import SpreadsheetExperiment

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class SpreadsheetbenchResumeTest(unittest.TestCase):
    def make_parent(self, root):
        parent = root / "parent"
        write_json(parent / "manifest.json", {"harnessId": "parent"})
        write_json(parent / "proposal.json", {"targetComponent": "S"})
        (parent / "components" / "S").mkdir(parents=True)
        return parent

    def test_create_child_does_not_inherit_parent_proposal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_parent(root)
            experiment = BaseExperiment.__new__(BaseExperiment)
            experiment.candidate_root = lambda method: root

            child = experiment.create_child("method", "parent", "child", ["P"])

            self.assertFalse((child / "proposal.json").exists())
            self.assertEqual("child", json.loads((child / "manifest.json").read_text())["harnessId"])

    def test_invalid_cached_proposal_rebuilds_from_parent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_parent(root)
            stale = root / "child"
            write_json(stale / "manifest.json", {"harnessId": "child"})
            write_json(stale / "proposal.json", {"targetComponent": "S"})
            (stale / "stale.txt").write_text("partial", encoding="utf-8")
            experiment = SpreadsheetExperiment.__new__(SpreadsheetExperiment)
            experiment.candidate_root = lambda method: root

            def validate_p(value):
                if value.get("targetComponent") != "P":
                    raise ValueError("wrong component")

            child, patch = experiment.prepare_child_with_cached_proposal(
                "method", "parent", "child", ["P"], validate_p
            )

            self.assertIsNone(patch)
            self.assertFalse((child / "proposal.json").exists())
            self.assertFalse((child / "stale.txt").exists())

    def test_codex_candidate_rejects_max_turns_before_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary) / "candidate"
            shutil.copytree(
                PROJECT_ROOT / "harness" / "candidates" / "codex-initial-v1",
                candidate,
            )
            loop_path = candidate / "components" / "L" / "loop.json"
            loop = json.loads(loop_path.read_text(encoding="utf-8"))
            loop["maxTurns"] = 40
            loop_path.write_text(json.dumps(loop), encoding="utf-8")
            experiment = SpreadsheetExperiment.__new__(SpreadsheetExperiment)
            experiment.runtime_harness = "codex"

            error = experiment.candidate_runtime_error(candidate)

            self.assertEqual(
                "Codex exec exposes one agent turn; enforce L budgets with "
                "timeout/token limits",
                error,
            )

    def test_codex_candidate_rejects_retry_policy_before_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary) / "candidate"
            shutil.copytree(
                PROJECT_ROOT / "harness" / "candidates" / "codex-initial-v1",
                candidate,
            )
            middleware_path = candidate / "components" / "W" / "middleware.json"
            middleware = json.loads(middleware_path.read_text(encoding="utf-8"))
            middleware["retry"] = {
                "mode": "on-validation-failure",
                "maxAttempts": 1,
            }
            middleware_path.write_text(json.dumps(middleware), encoding="utf-8")
            experiment = SpreadsheetExperiment.__new__(SpreadsheetExperiment)
            experiment.runtime_harness = "codex"

            error = experiment.candidate_runtime_error(candidate)

            self.assertEqual(
                "Codex retry policy must be expressed through W.configOverrides",
                error,
            )

    def test_codex_candidate_rejects_multi_model_routing_before_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary) / "candidate"
            shutil.copytree(
                PROJECT_ROOT / "harness" / "candidates" / "codex-initial-v1",
                candidate,
            )
            middleware_path = candidate / "components" / "W" / "middleware.json"
            middleware = json.loads(middleware_path.read_text(encoding="utf-8"))
            middleware["routing"] = {"mode": "fallback"}
            middleware_path.write_text(json.dumps(middleware), encoding="utf-8")
            experiment = SpreadsheetExperiment.__new__(SpreadsheetExperiment)
            experiment.runtime_harness = "codex"

            error = experiment.candidate_runtime_error(candidate)

            self.assertEqual(
                "Codex adapter currently supports only W.routing.mode=single-model",
                error,
            )


if __name__ == "__main__":
    unittest.main()
