import unittest
from pathlib import Path

from harness.training.stht import (
    classify_candidate_group,
    resolve_probe_summary_path,
    select_teacher_tasks,
    summarize_probe_candidate_budgets,
    summarize_probe_records,
)
from harness.training.runners.spreadsheetbench import retained_candidate_timeline


class SthtTest(unittest.TestCase):
    def test_retained_candidate_timeline_reuses_parent_after_rejection(self):
        state = {
            "history": [
                {"iteration": 1, "child": "candidate-1", "accepted": True},
                {"iteration": 2, "child": "candidate-2", "accepted": False},
                {"iteration": 3, "child": "candidate-3", "accepted": True},
            ]
        }
        self.assertEqual(
            [point["candidateId"] for point in retained_candidate_timeline(state)],
            ["pi-initial-v1", "candidate-1", "candidate-1", "candidate-3"],
        )

    def test_probe_summary_can_be_shared_across_experiment_roots(self):
        self.assertEqual(
            resolve_probe_summary_path("/runs/uniform", "/runs/shared-probe"),
            Path("/runs/shared-probe/artifacts/stht/probe/summary.json"),
        )
        self.assertEqual(
            resolve_probe_summary_path("/runs/local"),
            Path("/runs/local/artifacts/stht/probe/summary.json"),
        )

    def test_candidate_groups_are_partitioned_by_success_pattern(self):
        self.assertEqual(
            classify_candidate_group([{"hardSuccess": 0}, {"hardSuccess": 0}])["category"],
            "all_failure",
        )
        self.assertEqual(
            classify_candidate_group([{"hardSuccess": 0}, {"hardSuccess": 1}])["category"],
            "mixed_outcome",
        )
        self.assertEqual(
            classify_candidate_group([{"hardSuccess": 1}, {"hardSuccess": 1}])["category"],
            "all_success",
        )

    def test_probe_summary_reports_update_availability(self):
        records = [
            {"category": "all_failure", "candidateCount": 2, "successCount": 0, "updateAvailable": False},
            {"category": "mixed_outcome", "candidateCount": 2, "successCount": 1, "updateAvailable": True},
        ]
        summary = summarize_probe_records(records)
        self.assertEqual(summary["updateAvailableTaskCount"], 1)
        self.assertEqual(summary["updateAvailability"], 0.5)
        self.assertEqual(summary["marginalCandidateSuccessRate"], 0.25)

    def test_probe_candidate_budgets_use_nested_candidate_prefixes(self):
        records = [{
            "taskId": "a",
            "candidates": [
                {"score": {"hardSuccess": 0}},
                {"score": {"hardSuccess": 1}},
                {"score": {"hardSuccess": 0}},
            ],
        }]
        summaries = summarize_probe_candidate_budgets(records, [1, 2, 3])
        self.assertEqual(summaries["1"]["updateAvailability"], 0.0)
        self.assertEqual(summaries["2"]["updateAvailability"], 1.0)
        self.assertEqual(summaries["3"]["candidateCount"], 3)

    def test_all_failure_selector_uses_verified_primary_then_fallback(self):
        probe = [
            {"taskId": "a", "category": "all_failure", "parentScore": {"hardSuccess": 0}, "parentTeacherNed": 0.8},
            {"taskId": "b", "category": "mixed_outcome", "parentScore": {"hardSuccess": 0}, "parentTeacherNed": 0.5},
            {"taskId": "c", "category": "all_failure", "parentScore": {"hardSuccess": 0}, "parentTeacherNed": 0.7},
        ]
        teachers = [
            {"taskId": "a", "score": {"hardSuccess": 1}},
            {"taskId": "b", "score": {"hardSuccess": 1}},
            {"taskId": "c", "score": {"hardSuccess": 0}},
        ]
        selection = select_teacher_tasks(probe, teachers, 2, "all_failure", 7)
        self.assertEqual(selection["taskIds"][0], "a")
        self.assertEqual(set(selection["taskIds"]), {"a", "b"})
        self.assertEqual(selection["fallbackCount"], 1)

    def test_high_ned_selector_ranks_verified_tasks(self):
        probe = [
            {"taskId": "a", "category": "all_failure", "parentScore": {"hardSuccess": 0}, "parentTeacherNed": 0.2},
            {"taskId": "b", "category": "mixed_outcome", "parentScore": {"hardSuccess": 0}, "parentTeacherNed": 0.9},
        ]
        teachers = [
            {"taskId": "a", "score": {"hardSuccess": 1}},
            {"taskId": "b", "score": {"hardSuccess": 1}},
        ]
        selection = select_teacher_tasks(probe, teachers, 1, "high_ned", 11)
        self.assertEqual(selection["taskIds"], ["b"])


if __name__ == "__main__":
    unittest.main()
