import unittest
import tempfile
import json
from pathlib import Path

from harness.training.runners.spreadsheetbench import (
    SpreadsheetExperiment,
    build_positive_training_schedule,
    component_relative_path,
    distinct_successful_strategies,
    fix_regression_table,
    load_self_contrast_records,
    prepare_sft_supervision,
)


class RewardPolicyTest(unittest.TestCase):
    def test_conflict_strategy_deduplication_uses_semantic_actions(self):
        def result(success, actions):
            return {
                "score": {"hardSuccess": int(success), "accuracy": float(success)},
                "trace": {"semanticActions": actions, "events": []},
            }

        records = [
            result(True, [{"action": "READ"}]),
            result(True, [{"action": "READ"}]),
            result(True, [{"action": "READ"}, {"action": "VERIFY"}]),
            result(False, [{"action": "WRITE"}]),
        ]
        self.assertEqual(len(distinct_successful_strategies(records)), 2)

    def test_fix_regression_table_records_all_transitions(self):
        parent = {"taskScores": [
            {"taskId": "a", "hardSuccess": 0},
            {"taskId": "b", "hardSuccess": 1},
            {"taskId": "c", "hardSuccess": 0},
            {"taskId": "d", "hardSuccess": 1},
        ]}
        child = {"taskScores": [
            {"taskId": "a", "hardSuccess": 1},
            {"taskId": "b", "hardSuccess": 0},
            {"taskId": "c", "hardSuccess": 0},
            {"taskId": "d", "hardSuccess": 1},
        ]}
        table = fix_regression_table(parent, child)
        self.assertEqual(table["fixed"], ["a"])
        self.assertEqual(table["regressed"], ["b"])
        self.assertEqual(table["stillFailing"], ["c"])
        self.assertEqual(table["stillPassing"], ["d"])
        self.assertEqual(table["netGain"], 0)

    def test_self_contrast_loader_keeps_only_paired_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paired = {
                "taskId": "paired",
                "hasPairedContrast": True,
                "attemptCount": 5,
                "successCount": 2,
                "failureCount": 3,
                "bestSuccess": {
                    "taskId": "paired",
                    "score": {"hardSuccess": 1},
                    "trace": {"events": [], "semanticActions": []},
                },
                "bestFailure": {
                    "taskId": "paired",
                    "score": {"hardSuccess": 0},
                    "trace": {"events": [], "semanticActions": []},
                },
            }
            unpaired = {
                "taskId": "unpaired",
                "hasPairedContrast": False,
                "bestSuccess": paired["bestSuccess"],
                "bestFailure": None,
            }
            for task_id, evidence in (("paired", paired), ("unpaired", unpaired)):
                task_root = root / task_id
                task_root.mkdir(parents=True)
                (task_root / "evidence.json").write_text(
                    json.dumps(evidence), encoding="utf-8"
                )

            records = load_self_contrast_records(
                root, [{"id": "paired"}, {"id": "unpaired"}, {"id": "missing"}]
            )

            self.assertEqual([record["taskId"] for record in records], ["paired"])
            self.assertEqual(records[0]["score"]["hardSuccess"], 1)
            self.assertEqual(records[0]["contrastFailure"]["score"]["hardSuccess"], 0)

    def test_positive_training_schedule_uses_nested_prefix_and_fixed_exposure(self):
        tasks = [{"id": str(index)} for index in range(1, 58)]
        teacher_ids = {task["id"] for task in tasks}
        schedule_15 = build_positive_training_schedule(tasks, teacher_ids, 15, 57)
        schedule_30 = build_positive_training_schedule(tasks, teacher_ids, 30, 57)
        self.assertEqual(len(schedule_15), 57)
        self.assertEqual(len(schedule_30), 57)
        self.assertEqual({task["id"] for task in schedule_15}, {str(index) for index in range(1, 16)})
        self.assertTrue(
            {task["id"] for task in schedule_15}.issubset(
                {task["id"] for task in schedule_30}
            )
        )

    def experiment(self, rl_policy="success_first_lexicographic", sft_guard=True,
                   sft_policy="mean_ned"):
        experiment = SpreadsheetExperiment.__new__(SpreadsheetExperiment)
        experiment.reward_policy = {
            "rl": rl_policy,
            "sft": sft_policy,
            "sftSuccessNonRegression": sft_guard,
            "recordPairedSuccessTransitions": True,
        }
        return experiment

    def test_success_first_rejects_accuracy_gain_with_success_regression(self):
        experiment = self.experiment()
        parent = {"hardSuccessRate": 0.75, "meanAccuracy": 0.80}
        child = {"hardSuccessRate": 0.50, "meanAccuracy": 0.95}
        self.assertFalse(experiment.rl_candidate_better(child, parent))

    def test_success_first_uses_accuracy_to_break_success_tie(self):
        experiment = self.experiment()
        parent = {"hardSuccessRate": 0.75, "meanAccuracy": 0.80}
        child = {"hardSuccessRate": 0.75, "meanAccuracy": 0.82}
        self.assertTrue(experiment.rl_candidate_better(child, parent))

    def test_accuracy_first_control_preserves_v2_behavior(self):
        experiment = self.experiment(rl_policy="accuracy_first")
        parent = {"hardSuccessRate": 0.75, "meanAccuracy": 0.80}
        child = {"hardSuccessRate": 0.50, "meanAccuracy": 0.82}
        self.assertTrue(experiment.rl_candidate_better(child, parent))

    def test_cost_aware_preserves_success_then_reduces_tool_calls(self):
        experiment = self.experiment(rl_policy="cost_aware_lexicographic")
        parent = {"hardSuccessRate": 0.75, "meanAccuracy": 0.80, "meanToolCalls": 8.0}
        cheaper = {"hardSuccessRate": 0.75, "meanAccuracy": 0.79, "meanToolCalls": 6.0}
        lower_success = {"hardSuccessRate": 0.50, "meanAccuracy": 0.95, "meanToolCalls": 1.0}
        self.assertTrue(experiment.rl_candidate_better(cheaper, parent))
        self.assertFalse(experiment.rl_candidate_better(lower_success, parent))

    def test_step_aware_preserves_success_then_reduces_semantic_steps(self):
        experiment = self.experiment(rl_policy="step_aware_lexicographic")
        parent = {"hardSuccessRate": 0.75, "meanAccuracy": 0.80, "meanSemanticActionCount": 8.0}
        shorter = {"hardSuccessRate": 0.75, "meanAccuracy": 0.79, "meanSemanticActionCount": 6.0}
        self.assertTrue(experiment.rl_candidate_better(shorter, parent))

    def test_verification_aware_preserves_success_then_increases_coverage(self):
        experiment = self.experiment(rl_policy="verification_aware_lexicographic")
        parent = {"hardSuccessRate": 0.75, "meanAccuracy": 0.80, "verificationCoverage": 0.50}
        verified = {"hardSuccessRate": 0.75, "meanAccuracy": 0.79, "verificationCoverage": 0.75}
        self.assertTrue(experiment.rl_candidate_better(verified, parent))

    def test_sft_success_guard_blocks_regression(self):
        experiment = self.experiment(sft_guard=True)
        parent = {"hardSuccessRate": 0.75, "meanNed": 0.30}
        child = {"hardSuccessRate": 0.50, "meanNed": 0.20}
        self.assertFalse(experiment.sft_candidate_better(child, parent))
        experiment.reward_policy["sftSuccessNonRegression"] = False
        self.assertTrue(experiment.sft_candidate_better(child, parent))

    def test_trace_sft_can_use_success_first_selection(self):
        experiment = self.experiment(sft_policy="success_first_lexicographic")
        self.assertEqual(
            experiment.sft_selection_objective(no_trace=False),
            "success_first_lexicographic",
        )
        self.assertEqual(
            experiment.sft_selection_objective(no_trace=True),
            "success_first_lexicographic",
        )

    def test_paired_success_transitions_are_recorded(self):
        experiment = self.experiment()
        parent = {"taskScores": [
            {"taskId": "a", "hardSuccess": 0, "accuracy": 0.5},
            {"taskId": "b", "hardSuccess": 1, "accuracy": 1.0},
            {"taskId": "c", "hardSuccess": 1, "accuracy": 1.0},
            {"taskId": "d", "hardSuccess": 0, "accuracy": 0.2},
        ]}
        child = {"taskScores": [
            {"taskId": "a", "hardSuccess": 1, "accuracy": 1.0},
            {"taskId": "b", "hardSuccess": 0, "accuracy": 0.8},
            {"taskId": "c", "hardSuccess": 1, "accuracy": 1.0},
            {"taskId": "d", "hardSuccess": 0, "accuracy": 0.4},
        ]}
        self.assertEqual(experiment.paired_success_transitions(parent, child), {
            "failToSuccess": 1,
            "successToFail": 1,
            "successToSuccess": 1,
            "failToFail": 1,
            "netSuccess": 0,
        })

    def test_summary_separates_tool_failures_and_marks_estimated_cost(self):
        experiment = self.experiment()
        results = [{
            "taskId": "a",
            "score": {"accuracy": 0.5, "hardSuccess": 0},
            "trace": {
                "semanticActions": [],
                "usage": {
                    "input": 100,
                    "output": 20,
                    "cost": 0.0,
                    "reported": False,
                    "estimated": True,
                    "costAvailable": False,
                },
                "events": [
                    {"type": "tool_call", "tool": "bash"},
                    {"type": "tool_result", "isError": True, "result": "Command violates the benchmark workspace policy"},
                    {"type": "tool_call", "tool": "bash"},
                    {"type": "tool_result", "isError": True, "result": "Traceback (most recent call last)"},
                ],
            },
        }]
        summary = experiment.summarize_results(results)
        self.assertEqual(summary["workspacePolicyErrorCount"], 1)
        self.assertEqual(summary["pythonTracebackCount"], 1)
        self.assertEqual(summary["meanToolCalls"], 2.0)
        self.assertEqual(summary["meanSemanticActionCount"], 0.0)
        self.assertEqual(summary["verificationCoverage"], 0.0)
        self.assertEqual(summary["usageSources"]["estimated"], 1)
        self.assertIsNone(summary["reportedCost"])

    def test_summary_computes_semantic_ned_with_teacher_trace(self):
        experiment = self.experiment()
        student = [{
            "taskId": "a",
            "score": {"accuracy": 1.0, "hardSuccess": 1},
            "trace": {
                "semanticActions": [
                    {"family": "OBSERVE", "action": "LOAD_WORKBOOK", "target": "input_workbook", "arguments": {}},
                    {"family": "ACT", "action": "WRITE_CELLS", "target": "workbook_cells", "arguments": {}},
                ],
                "usage": {"input": 10, "output": 5, "cost": 0.0, "reported": False, "estimated": True, "costAvailable": False},
                "events": [],
            },
        }]
        teacher = [{
            "taskId": "a",
            "score": {"accuracy": 1.0, "hardSuccess": 1},
            "trace": {
                "semanticActions": [
                    {"family": "OBSERVE", "action": "LOAD_WORKBOOK", "target": "input_workbook", "arguments": {}},
                    {"family": "ACT", "action": "WRITE_CELLS", "target": "workbook_cells", "arguments": {}},
                ],
            },
        }]
        summary = experiment.summarize_results(student, teacher)
        self.assertEqual(summary["nedCount"], 1)
        self.assertEqual(summary["meanNed"], 0.0)
        self.assertEqual(summary["nedVersion"], "semantic-actions-v1")

    def test_component_patch_path_accepts_component_prefixed_model_output(self):
        self.assertEqual(
            component_relative_path("components/S/skills/trainable-skill/SKILL.md", "S"),
            "skills/trainable-skill/SKILL.md",
        )
        self.assertEqual(component_relative_path("skills/trainable-skill/SKILL.md", "S"),
                         "skills/trainable-skill/SKILL.md")

    def test_component_patch_path_rejects_wrong_component(self):
        with self.assertRaises(ValueError):
            component_relative_path("components/T/tools.json", "S")

    def test_teacher_concurrency_is_independent_from_actor_concurrency(self):
        experiment = SpreadsheetExperiment.__new__(SpreadsheetExperiment)
        experiment.training = {"actorConcurrency": 1, "teacherConcurrency": 5}
        self.assertEqual(experiment.teacher_concurrency(), 5)

    def test_teacher_task_reuses_selected_cache(self):
        experiment = SpreadsheetExperiment.__new__(SpreadsheetExperiment)
        experiment.training = {"teacherAttempts": 3}
        calls = []

        def run_rollout(task, candidate, model_role, output_dir, attempt):
            calls.append(attempt)
            return {
                "taskId": task["id"],
                "attempt": attempt,
                "score": {"hardSuccess": int(attempt == 2), "accuracy": attempt / 2},
            }

        experiment.run_rollout = run_rollout
        with tempfile.TemporaryDirectory() as temporary:
            split_root = Path(temporary)
            chosen, cached = experiment.collect_teacher_task(
                {"id": "task-1"}, Path("candidate"), split_root
            )
            self.assertFalse(cached)
            self.assertEqual(chosen["attempt"], 2)
            self.assertEqual(calls, [1, 2])

            reused, cached = experiment.collect_teacher_task(
                {"id": "task-1"}, Path("candidate"), split_root
            )
            self.assertTrue(cached)
            self.assertEqual(reused, chosen)
            self.assertEqual(calls, [1, 2])

    def test_shuffled_supervision_is_deterministic_and_preserves_failures(self):
        teachers = [
            {"taskId": "a", "score": {"hardSuccess": 1}, "trace": {"events": [{"eventId": "a"}], "semanticActions": [{"action": "A"}]}},
            {"taskId": "b", "score": {"hardSuccess": 1}, "trace": {"events": [{"eventId": "b"}], "semanticActions": [{"action": "B"}]}},
            {"taskId": "c", "score": {"hardSuccess": 0}, "trace": {"events": [{"eventId": "c"}], "semanticActions": [{"action": "C"}]}},
        ]
        first, report = prepare_sft_supervision(teachers, "shuffled", 7)
        second, _ = prepare_sft_supervision(teachers, "shuffled", 7)
        self.assertEqual(first, second)
        by_id = {item["taskId"]: item for item in first}
        self.assertEqual(by_id["a"]["trace"]["semanticActions"][0]["action"], "B")
        self.assertEqual(by_id["b"]["trace"]["semanticActions"][0]["action"], "A")
        self.assertEqual(by_id["c"]["trace"]["semanticActions"][0]["action"], "C")
        self.assertEqual(len(report), 3)

    def test_corrupted_supervision_changes_successful_trace_only(self):
        teachers = [
            {
                "taskId": "a",
                "score": {"hardSuccess": 1},
                "trace": {
                    "events": [
                        {"eventId": "e1", "type": "tool_call", "tool": "bash"},
                        {"eventId": "e2", "type": "tool_result", "tool": "bash"},
                        {"eventId": "e3", "type": "tool_call", "tool": "read"},
                        {"eventId": "e4", "type": "tool_result", "tool": "read"},
                    ],
                    "semanticActions": [
                        {"action": "LOAD_WORKBOOK", "target": "input"},
                        {"action": "WRITE_CELLS", "target": "cells"},
                        {"action": "VERIFY_OUTPUT", "target": "output"},
                    ],
                },
            },
            {"taskId": "b", "score": {"hardSuccess": 0}, "trace": {"events": [], "semanticActions": []}},
        ]
        transformed, _ = prepare_sft_supervision(teachers, "corrupted", 11)
        by_id = {item["taskId"]: item for item in transformed}
        self.assertNotEqual(by_id["a"]["trace"], teachers[0]["trace"])
        self.assertEqual(by_id["b"]["trace"], teachers[1]["trace"])
        self.assertEqual(teachers[0]["trace"]["semanticActions"][0]["action"], "LOAD_WORKBOOK")

    def test_candidate_runtime_rejects_structured_or_python_extensions(self):
        experiment = SpreadsheetExperiment.__new__(SpreadsheetExperiment)
        experiment.runtime_harness = "pi"
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary)
            tools_path = candidate / "components" / "T" / "tools.json"
            tools_path.parent.mkdir(parents=True)
            tools_path.write_text(
                '{"activeTools":["read","bash","edit","write"]}',
                encoding="utf-8",
            )
            middleware_path = candidate / "components" / "W" / "middleware.json"
            middleware_path.parent.mkdir(parents=True)
            middleware_path.write_text(
                '{"extensions":[{"path":"extensions/gate.py","runtime":"python"}]}',
                encoding="utf-8",
            )
            self.assertIn("relative string paths", experiment.candidate_runtime_error(candidate))
            middleware_path.write_text(
                '{"extensions":["extensions/gate.py"]}', encoding="utf-8"
            )
            self.assertIn("JavaScript or TypeScript", experiment.candidate_runtime_error(candidate))
            middleware_path.write_text(
                '{"extensions":["extensions/gate.ts"]}', encoding="utf-8"
            )
            self.assertIsNone(experiment.candidate_runtime_error(candidate))
            tools_path.write_text(
                '{"activeTools":["read","bash","python"]}', encoding="utf-8"
            )
            self.assertIn("unsupported tools", experiment.candidate_runtime_error(candidate))

    def test_codex_candidate_runtime_rejects_explicit_tool_selection(self):
        experiment = SpreadsheetExperiment.__new__(SpreadsheetExperiment)
        experiment.runtime_harness = "codex"
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary)
            tools_path = candidate / "components" / "T" / "tools.json"
            tools_path.parent.mkdir(parents=True)
            tools_path.write_text(
                '{"selectionMode":"explicit","activeTools":["read","bash"]}',
                encoding="utf-8",
            )
            self.assertIn(
                "arbitrary built-in tool allow-list",
                experiment.candidate_runtime_error(candidate),
            )


if __name__ == "__main__":
    unittest.main()
