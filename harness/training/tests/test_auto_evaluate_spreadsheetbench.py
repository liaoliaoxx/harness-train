import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "auto_evaluate_spreadsheetbench.py"
)
SPEC = importlib.util.spec_from_file_location("auto_evaluate_spreadsheetbench", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CheckpointsTrainedTest(unittest.TestCase):
    def write_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_rl_checkpoint_does_not_require_validation_ned(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory)
            self.write_json(
                output_root / "checkpoints" / "rl_full.json",
                {"status": "trained", "currentCandidateId": "candidate-1"},
            )

            self.assertTrue(
                MODULE.checkpoints_trained(
                    {"outputRoot": output_root, "methods": ["rl_full"]}
                )
            )

    def test_sft_checkpoint_requires_matching_validation_ned(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory)
            self.write_json(
                output_root / "checkpoints" / "sft_only.json",
                {"status": "trained", "currentCandidateId": "candidate-1"},
            )
            item = {"outputRoot": output_root, "methods": ["sft_only"]}

            self.assertFalse(MODULE.checkpoints_trained(item))

            self.write_json(
                output_root / "runs" / "sft_only" / "validation-ned-summary.json",
                {"candidateId": "candidate-1"},
            )
            self.assertTrue(MODULE.checkpoints_trained(item))


if __name__ == "__main__":
    unittest.main()
