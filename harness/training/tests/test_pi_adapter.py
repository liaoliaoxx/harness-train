import tempfile
import unittest
from pathlib import Path

from harness.runtime.pi_adapter import run_candidate


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CANDIDATE = PROJECT_ROOT / "harness" / "candidates" / "pi-initial-v1"


class PiAdapterTest(unittest.TestCase):
    def test_run_candidate_copies_skills_inside_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            workspace = root / "workspace"
            workspace.mkdir()
            result = run_candidate(
                CANDIDATE,
                workspace,
                root / "output",
                "solve",
                dry_run=True,
            )
            command = result["command"]
            skill_path = Path(command[command.index("--skill") + 1])
            self.assertTrue(skill_path.is_file())
            self.assertTrue(skill_path.is_relative_to(workspace))
            self.assertEqual(skill_path.read_text(), (
                CANDIDATE / "components" / "S" / "skills" / "trainable-skill" / "SKILL.md"
            ).read_text())


if __name__ == "__main__":
    unittest.main()
