import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evoagentbench_code.py"
SPEC = importlib.util.spec_from_file_location("evoagentbench_code", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class EvoAgentBenchCodeTest(unittest.TestCase):
    def test_table10_matrix_is_two_harnesses_by_seven_methods(self):
        self.assertEqual(MODULE.HARNESSES, ("pi", "codex"))
        self.assertEqual(len(MODULE.METHODS), 7)
        self.assertEqual(set(MODULE.METHOD_DEPENDENCIES), set(MODULE.METHODS))

    def test_probe_cache_reuses_trial_one_as_initial(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            MODULE, "TABLE10_ROOT", Path(directory)
        ), mock.patch.object(MODULE, "split_ids", return_value=["a", "b"]):
            for task in ("a", "b"):
                path = MODULE.probe_root("pi") / f"{task}__trial_1" / "result.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")
            ready, detail = MODULE.dependency_state("pi", "initial")
            self.assertTrue(ready)
            self.assertEqual(detail, "Initial cache 2/2")

    def test_prepare_contains_no_openai_key(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            MODULE, "TABLE10_ROOT", Path(directory)
        ), tempfile.TemporaryDirectory() as benchmark_directory:
            benchmark_root = Path(benchmark_directory)
            manifest = benchmark_root / "data" / "splits" / "manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}\n", encoding="utf-8")
            with mock.patch.object(MODULE, "BENCHMARK_ROOT", benchmark_root), mock.patch.object(
                MODULE, "split_ids", side_effect=lambda split: ["task"]
            ):
                MODULE.prepare_configs()
            serialized = "\n".join(path.read_text() for path in Path(directory).rglob("*.json"))
            self.assertNotIn("OPENAI_API_KEY", serialized)
            self.assertNotIn("78becba7", serialized)
            plan = json.loads((Path(directory) / "plan.json").read_text())
            self.assertEqual(plan["seed"], 20260916)
            self.assertEqual(plan["probeTrialsPerTask"], 8)

    def test_runtime_uses_required_gpt_key(self):
        with mock.patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            with mock.patch.object(MODULE, "GPT_KEY", "test-key"):
                self.assertEqual(MODULE.runtime_env()["OPENAI_API_KEY"], "test-key")


if __name__ == "__main__":
    unittest.main()
