import json
import tempfile
import unittest
from pathlib import Path

from harness.training.usage import recover_usage


class UsageRecoveryTest(unittest.TestCase):
    def write_events(self, root, events):
        path = root / "events.jsonl"
        path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        return path

    def test_estimates_when_provider_returns_zero_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = [
                {"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "x" * 40}]}},
                {"type": "message_end", "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "y" * 20}],
                    "usage": {"input": 0, "output": 0},
                }},
            ]
            usage = recover_usage(self.write_events(root, events))
            self.assertEqual(usage["input"], 10)
            self.assertEqual(usage["output"], 5)
            self.assertTrue(usage["estimated"])
            self.assertFalse(usage["costAvailable"])

    def test_prefers_nonzero_provider_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = [{"type": "message_end", "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "response"}],
                "usage": {"input": 100, "output": 20, "cacheRead": 5, "cacheWrite": 0, "cost": {"total": 0}},
            }}]
            usage = recover_usage(self.write_events(root, events))
            self.assertEqual((usage["input"], usage["output"], usage["cacheRead"]), (100, 20, 5))
            self.assertTrue(usage["reported"])
            self.assertFalse(usage["estimated"])
            self.assertFalse(usage["costAvailable"])


if __name__ == "__main__":
    unittest.main()
