import unittest

from harness.semantic_actions import key_action_prf
from harness.training.profile_matching import profile_distance, select_profile_match


class ProfileMatchingTest(unittest.TestCase):
    def summary(self, values):
        scores = [
            {"taskId": task_id, "accuracy": accuracy, "hardSuccess": int(accuracy >= 0.5)}
            for task_id, accuracy in values.items()
        ]
        return {
            "meanAccuracy": sum(values.values()) / len(values),
            "taskScores": scores,
        }

    def test_profile_distance_uses_per_task_accuracy(self):
        distance = profile_distance(
            self.summary({"a": 1.0, "b": 0.0}),
            self.summary({"a": 0.5, "b": 0.5}),
        )
        self.assertEqual(distance["meanAccuracyGap"], 0.0)
        self.assertEqual(distance["profileGap"], 0.5)
        self.assertEqual(distance["hardSuccessDisagreementRate"], 0.5)

    def test_selection_rejects_close_mean_with_bad_profile(self):
        target = self.summary({"a": 1.0, "b": 0.0})
        result = select_profile_match(
            target,
            [
                {"candidateId": "bad-profile", "iteration": 1, "summary": self.summary({"a": 0.5, "b": 0.5})},
                {"candidateId": "matched", "iteration": 2, "summary": self.summary({"a": 0.9, "b": 0.1})},
            ],
            max_mean_gap=0.01,
            max_profile_gap=0.2,
        )
        self.assertEqual(result["selected"]["candidateId"], "matched")

    def test_key_action_f1_penalizes_missing_and_extra_actions(self):
        result = key_action_prf(
            [
                {"action": "OCR_DOCUMENT", "target": "document"},
                {"action": "ANSWER", "target": "user"},
                {"action": "VERIFY_ANSWER", "target": "answer"},
            ],
            [
                {"action": "OCR_DOCUMENT", "target": "document"},
                {"action": "ANSWER", "target": "user"},
            ],
            ["OCR_DOCUMENT", "VERIFY_ANSWER", "ANSWER"],
        )
        self.assertAlmostEqual(result["precision"], 2.0 / 3.0)
        self.assertEqual(result["recall"], 1.0)
        self.assertAlmostEqual(result["f1"], 0.8)


if __name__ == "__main__":
    unittest.main()
