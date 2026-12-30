import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from harness.runtime.codex_adapter import build_command
from harness.runtime.codex_adapter import DEFAULT_CODEX_BINARY
from harness.runtime.codex_adapter import prepare_runtime
from harness.runtime.codex_adapter import resolve_codex_binary
from harness.runtime.codex_adapter import run_candidate
from harness.runtime.codex_adapter import toml_literal


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CANDIDATE = PROJECT_ROOT / "harness" / "candidates" / "codex-initial-v1"


class CodexAdapterTest(unittest.TestCase):
    def test_toml_literal_supports_nested_hook_values(self):
        value = {"PreToolUse": [{"matcher": "exec", "hooks": [{"type": "prompt"}]}]}
        rendered = toml_literal(value)
        self.assertIn("PreToolUse", rendered)
        self.assertIn('type = "prompt"', rendered)

    def test_prepare_runtime_isolates_home_and_copies_skill(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            local_runtime = root / "local-runtime"
            source_home = root / "source-codex"
            source_home.mkdir()
            (source_home / "config.toml").write_text('model = "test-model"\n', encoding="utf-8")
            (source_home / "state_5.sqlite").write_text("must not copy", encoding="utf-8")
            previous = os.environ.get("HARNESS_CODEX_RUNTIME_ROOT")
            os.environ["HARNESS_CODEX_RUNTIME_ROOT"] = str(local_runtime)
            try:
                runtime = prepare_runtime(CANDIDATE, root / "run", source_codex_home=source_home)
            finally:
                if previous is None:
                    os.environ.pop("HARNESS_CODEX_RUNTIME_ROOT", None)
                else:
                    os.environ["HARNESS_CODEX_RUNTIME_ROOT"] = previous
            self.assertEqual(runtime["harnessId"], "codex-initial-v1")
            self.assertTrue(Path(runtime["codexHome"]).is_relative_to(local_runtime))
            self.assertTrue((Path(runtime["codexHome"]) / "config.toml").is_file())
            self.assertFalse((Path(runtime["codexHome"]) / "state_5.sqlite").exists())
            self.assertTrue((Path(runtime["codexHome"]) / "skills" / "harness-01-trainable-skill" / "SKILL.md").is_file())
            self.assertFalse(runtime["configOverrides"]["agents.enabled"])

    def test_build_command_contains_strict_reproducible_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake = root / "fake-codex"
            fake.write_text("#!/bin/sh\n", encoding="utf-8")
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            source_home = root / "source-codex"
            source_home.mkdir()
            runtime = prepare_runtime(CANDIDATE, root / "run", source_codex_home=source_home)
            command = build_command(runtime, root, "secret prompt", codex_binary=fake)
            self.assertEqual(command[-1], "-")
            self.assertNotIn("secret prompt", command)
            self.assertIn("--strict-config", command)
            self.assertIn("--ephemeral", command)

    def test_binary_override_rejects_path_lookup(self):
        with self.assertRaisesRegex(ValueError, "absolute path"):
            resolve_codex_binary("codex")

    @unittest.skipUnless(DEFAULT_CODEX_BINARY.is_file(), "project-local Codex CLI is not installed")
    def test_default_binary_is_project_local(self):
        previous = os.environ.pop("HARNESS_CODEX_BINARY", None)
        try:
            binary = resolve_codex_binary()
        finally:
            if previous is not None:
                os.environ["HARNESS_CODEX_BINARY"] = previous
        self.assertEqual(binary, DEFAULT_CODEX_BINARY.resolve())
        self.assertTrue(binary.is_relative_to(PROJECT_ROOT / ".runtime" / "codex-cli"))

    def test_run_candidate_records_fake_jsonl_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_home = root / "source-codex"
            source_home.mkdir()
            fake = root / "fake-codex"
            fake.write_text(
                "#!/bin/sh\nprintf '%s\\n' '{\"type\":\"thread.started\"}' '{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":3,\"output_tokens\":2}}'\n",
                encoding="utf-8",
            )
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            result = run_candidate(
                CANDIDATE,
                root,
                root / "run",
                "test prompt",
                codex_binary=str(fake),
                source_codex_home=source_home,
            )
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["events"]["eventCount"], 2)
            self.assertEqual(result["events"]["usage"]["input_tokens"], 3)
            command = json.loads((root / "run" / "command.json").read_text())
            self.assertEqual(command["argv"][-1], "-")
            self.assertTrue((root / "run" / "prompt.txt").is_file())
            self.assertNotIn("prompt", command)

    def test_prepare_runtime_accepts_generated_child_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = root / "candidates"
            parent = candidates / "codex-initial-v1"
            child = candidates / "rl-full-iter-01-s01"
            import shutil
            shutil.copytree(CANDIDATE, parent)
            shutil.copytree(CANDIDATE, child)
            manifest_path = child / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["harnessId"] = child.name
            manifest["parentId"] = parent.name
            manifest["status"] = "draft"
            manifest["allowedMutations"] = ["S"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            runtime = prepare_runtime(child, root / "run")
            self.assertEqual(runtime["harnessId"], child.name)


if __name__ == "__main__":
    unittest.main()
