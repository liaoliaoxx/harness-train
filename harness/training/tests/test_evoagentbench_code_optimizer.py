import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


RUNNER = Path(__file__).resolve().parents[1] / "runners" / "evoagentbench_code.py"
SPEC = importlib.util.spec_from_file_location("evoagentbench_code_optimizer", RUNNER)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class EvoAgentBenchOptimizerTest(unittest.TestCase):
    def test_partition_is_deterministic_60_40_20(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            MODULE, "TABLE10_ROOT", Path(directory)
        ), mock.patch.object(
            MODULE, "split_ids", return_value={"train": [str(index) for index in range(182)], "test": ["t"]}
        ):
            first = MODULE.partition()
            second = MODULE.partition()
            self.assertEqual(first, second)
            self.assertEqual(len(first["patch_development"]), 60)
            self.assertEqual(len(first["online_selection"]), 40)
            self.assertEqual(len(first["internal_holdout"]), 20)
            self.assertEqual(len(first["unused_train"]), 62)

    def test_stht_autosaddler_does_not_repeat_stht_sft(self):
        self.assertEqual(MODULE.METHOD_PHASES["stht-autosaddler"], (("autosaddler", None),))

    def test_teacher_uses_only_training_partition(self):
        split = {
            "patch_development": ["a"],
            "online_selection": ["b"],
            "internal_holdout": ["c"],
        }
        fake_results = [
            {"task_name": task_id, "trial": 1, "verifier_result": {"reward": 1}}
            for task_id in ("a", "b", "c")
        ]
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            MODULE, "TABLE10_ROOT", Path(directory)
        ), mock.patch.object(MODULE, "partition", return_value=split), mock.patch.object(
            MODULE, "run_official", return_value=fake_results
        ) as run_official:
            summary = MODULE.collect_teacher()
            self.assertEqual(summary["taskCount"], 3)
            self.assertEqual(run_official.call_args.args[1], ["a", "b", "c"])

    def test_invalid_candidate_cache_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps({
                "exception_info": {"message": "invalid status: training_candidate"}
            }))
            self.assertTrue(MODULE.invalid_candidate_cache(path))

    def test_run_official_skips_complete_shared_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "evaluation"
            result = output / "runtime/jobs/results/task-1__trial_1/result.json"
            result.parent.mkdir(parents=True)
            result.write_text(json.dumps({"task_name": "task-1"}))
            with mock.patch.object(MODULE, "TABLE10_ROOT", root / "table10"), mock.patch.object(
                MODULE, "agent_config"
            ) as agent_config, mock.patch.object(MODULE.subprocess, "run") as run:
                records = MODULE.run_official(root / "candidate", ["task-1"], output)
            self.assertEqual([{"task_name": "task-1"}], records)
            agent_config.assert_not_called()
            run.assert_not_called()

    def test_final_test_does_not_require_probe_cache(self):
        optimizer = MODULE.Optimizer.__new__(MODULE.Optimizer)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / "candidate"
            candidate.mkdir()
            (candidate / "manifest.json").write_text(json.dumps({
                "harnessId": "pi-initial-v1",
                "contentDigest": "digest",
                "status": "frozen",
            }))
            optimizer.root = root / "method"
            optimizer.stage_initial = lambda: candidate
            fake = {"task_name": "test", "trial": 1, "verifier_result": {"reward": 1}}
            with mock.patch.object(MODULE, "run_official", return_value=[fake]) as run_official:
                summary = optimizer.evaluate(candidate, "final_test", ["test"], "final-test")
            self.assertEqual(summary["successCount"], 1)
            run_official.assert_called_once()


if __name__ == "__main__":
    unittest.main()
