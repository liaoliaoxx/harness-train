import json
import stat
import tempfile
import unittest
from pathlib import Path

from harness.runtime.opencode_adapter import build_command
from harness.runtime.opencode_adapter import OPENCODE_VERSION
from harness.runtime.opencode_adapter import prepare_runtime
from harness.runtime.opencode_adapter import resolve_opencode_binary
from harness.runtime.opencode_adapter import run_candidate


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CANDIDATE = PROJECT_ROOT / "harness" / "candidates" / "opencode-initial-v1"


class OpenCodeAdapterTest(unittest.TestCase):
    @unittest.skipUnless(
        (PROJECT_ROOT / ".runtime" / "opencode-cli" / "node_modules" / "opencode-ai" / "package.json").is_file(),
        "project-local OpenCode CLI is not installed",
    )
    def test_default_binary_is_project_local_1_18_31(self):
        binary = Path(resolve_opencode_binary())
        binary.relative_to(PROJECT_ROOT / ".runtime" / "opencode-cli")
        package = json.loads((binary.parents[1] / "package.json").read_text())
        self.assertEqual(package["version"], OPENCODE_VERSION)

    def test_prepare_runtime_maps_all_components(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_home = root / "source-home"
            source_home.mkdir()
            runtime = prepare_runtime(CANDIDATE, root / "run", source_home=source_home)
            config = runtime["config"]
            self.assertEqual(config["permission"], {"*": "allow"})
            self.assertEqual(config["default_agent"], "build")
            self.assertNotIn("subagent_depth", config)
            self.assertEqual(config["compaction"], {"auto": True, "prune": False})
            self.assertTrue(Path(config["skills"]["paths"][0]).is_dir())

    def test_build_command_uses_json_and_stdin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_home = root / "source-home"
            source_home.mkdir()
            fake = root / "fake-opencode"
            fake.write_text("#!/bin/sh\n", encoding="utf-8")
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            runtime = prepare_runtime(CANDIDATE, root / "run", source_home=source_home)
            command = build_command(runtime, root, opencode_binary=fake, model="openai/test")
            self.assertIn("--format", command)
            self.assertIn("json", command)
            self.assertIn("--pure", command)
            self.assertIn("openai/test", command)

    def test_binary_override_rejects_path_lookup(self):
        with self.assertRaisesRegex(ValueError, "absolute path"):
            resolve_opencode_binary("opencode")

    @unittest.skipUnless(
        (PROJECT_ROOT / ".runtime" / "opencode-cli" / "node_modules" / "opencode-ai" / "package.json").is_file(),
        "project-local OpenCode CLI is not installed",
    )
    def test_build_command_defaults_to_project_local_binary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_home = root / "source-home"
            source_home.mkdir()
            runtime = prepare_runtime(CANDIDATE, root / "run", source_home=source_home)
            command = build_command(runtime, root)
            self.assertEqual(command[0], resolve_opencode_binary())
            self.assertNotEqual(command[0], "opencode")

    def test_runtime_provider_uses_environment_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_home = root / "source-home"
            source_home.mkdir()
            runtime = prepare_runtime(
                CANDIDATE,
                root / "run",
                source_home=source_home,
                provider={
                    "id": "openai",
                    "baseURL": "http://gateway.test/v1",
                    "apiKeyEnv": "OPENAI_API_KEY",
                    "modelName": "gateway-model",
                    "modelId": "upstream-model",
                },
            )
            provider = runtime["config"]["provider"]["openai"]
            options = provider["options"]
            self.assertEqual(options["baseURL"], "http://gateway.test/v1")
            self.assertEqual(options["apiKey"], "{env:OPENAI_API_KEY}")
            self.assertEqual(
                provider["models"]["gateway-model"],
                {
                    "id": "upstream-model",
                    "name": "gateway-model",
                    "tool_call": True,
                },
            )

    def test_run_candidate_registers_selected_gateway_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_home = root / "source-home"
            source_home.mkdir()
            fake = root / "fake-opencode"
            fake.write_text("#!/bin/sh\n", encoding="utf-8")
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            result = run_candidate(
                CANDIDATE,
                root,
                root / "run",
                "test prompt",
                model="openai/GPT-5.5-joybuilder",
                source_home=source_home,
                provider_base_url="http://gateway.test/v1",
                provider_api_key_env="OPENAI_API_KEY",
                opencode_binary=str(fake),
                dry_run=True,
            )
            self.assertEqual(result["status"], "prepared")
            config = json.loads((root / "run" / "opencode-config.json").read_text())
            model = config["provider"]["openai"]["models"]["GPT-5.5-joybuilder"]
            self.assertEqual(model["id"], "GPT-5.5-joybuilder")
            self.assertTrue(model["tool_call"])

    def test_run_candidate_records_fake_events(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_home = root / "source-home"
            source_home.mkdir()
            fake = root / "fake-opencode"
            fake.write_text(
                "#!/bin/sh\nprintf '%s\\n' '{\"type\":\"step_finish\",\"part\":{\"tokens\":{\"input\":4,\"output\":2,\"reasoning\":1,\"cache\":{\"read\":3,\"write\":0}},\"cost\":0.1}}' '{\"type\":\"text\",\"part\":{\"text\":\"OK\"}}'\n",
                encoding="utf-8",
            )
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            result = run_candidate(
                CANDIDATE,
                root,
                root / "run",
                "test prompt",
                opencode_binary=str(fake),
                source_home=source_home,
            )
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["events"]["usage"]["input"], 4)
            self.assertEqual(result["events"]["usage"]["cacheRead"], 3)
            self.assertEqual((root / "run" / "last-message.txt").read_text(), "OK")
            command = json.loads((root / "run" / "command.json").read_text())
            self.assertNotIn("test prompt", command["argv"])


if __name__ == "__main__":
    unittest.main()
