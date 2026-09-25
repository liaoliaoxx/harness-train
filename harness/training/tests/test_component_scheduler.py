import unittest

from harness.training.search import (
    build_selection_folds,
    candidate_plan,
    deterministic_partition,
    fold_for_iteration,
    shortlist_candidates,
)


class ComponentSchedulerTest(unittest.TestCase):
    def test_full_search_covers_every_component(self):
        plan = candidate_plan("full", iteration=1, candidates_per_iteration=5)
        self.assertEqual([item["component"] for item in plan], ["P", "S", "T", "W", "L"])

    def test_skill_search_uses_equal_candidate_budget(self):
        plan = candidate_plan("skill", iteration=1, candidates_per_iteration=5)
        self.assertEqual([item["component"] for item in plan], ["S", "S", "S", "S", "S"])

    def test_staged_search_unlocks_full_components(self):
        early = candidate_plan("staged", iteration=5, candidates_per_iteration=5, staged_skill_iterations=5)
        late = candidate_plan("staged", iteration=6, candidates_per_iteration=5, staged_skill_iterations=5)
        self.assertEqual({item["component"] for item in early}, {"S"})
        self.assertEqual({item["component"] for item in late}, {"P", "S", "T", "W", "L"})

    def test_full_search_rejects_insufficient_budget(self):
        with self.assertRaises(ValueError):
            candidate_plan("full", iteration=1, candidates_per_iteration=4)

    def test_partition_is_deterministic_and_disjoint(self):
        tasks = [{"id": str(index)} for index in range(12)]
        first = deterministic_partition(tasks, 6, 4, 2, seed=42)
        second = deterministic_partition(list(reversed(tasks)), 6, 4, 2, seed=42)
        self.assertEqual(first, second)
        ids = [{task["id"] for task in first[name]} for name in ("development", "selection", "holdout")]
        self.assertFalse(ids[0] & ids[1])
        self.assertFalse(ids[0] & ids[2])
        self.assertFalse(ids[1] & ids[2])

    def test_selection_folds_rotate(self):
        folds = build_selection_folds([{"id": str(index)} for index in range(10)], 5, seed=43)
        self.assertEqual([len(fold) for fold in folds], [2, 2, 2, 2, 2])
        self.assertEqual(fold_for_iteration(folds, 1)[0], "fold-01")
        self.assertEqual(fold_for_iteration(folds, 6)[0], "fold-01")

    def test_shortlist_respects_objective_direction(self):
        candidates = [
            {"candidateId": "a", "decision": "patch", "developmentSummary": {"score": 0.3}},
            {"candidateId": "b", "decision": "patch", "developmentSummary": {"score": 0.8}},
            {"candidateId": "c", "decision": "no_change", "developmentSummary": {"score": 1.0}},
        ]
        self.assertEqual(
            [item["candidateId"] for item in shortlist_candidates(candidates, "score", "maximize", 1)],
            ["b"],
        )
        self.assertEqual(
            [item["candidateId"] for item in shortlist_candidates(candidates, "score", "minimize", 1)],
            ["a"],
        )


if __name__ == "__main__":
    unittest.main()
