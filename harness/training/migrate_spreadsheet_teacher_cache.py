#!/usr/bin/env python3

import argparse
import json
import shutil
from pathlib import Path

from experiments.spreadsheet_sft_rl.run_experiment import (
    evaluate_workbook,
    read_json,
    utc_now,
    write_json,
)
from harness.semantic_actions import pi_trace_actions
from harness.training.runners.spreadsheetbench import SpreadsheetExperiment


def legacy_selected_path(root, task_id):
    matches = sorted(Path(root).glob("*/{}/selected.json".format(task_id)))
    if len(matches) != 1:
        raise RuntimeError(
            "expected one legacy selected trajectory for {}, found {}".format(
                task_id, len(matches)
            )
        )
    return matches[0]


def coverage_report(experiment, selected_by_split):
    splits = {}
    for split, selected in selected_by_split.items():
        tasks_by_id = {task["id"]: task for task in experiment.tasks[split]}
        solved = [item for item in selected if item["score"]["hardSuccess"]]
        unsolved = [item for item in selected if not item["score"]["hardSuccess"]]
        by_instruction_type = {}
        for item in selected:
            instruction_type = tasks_by_id[item["taskId"]]["publicMetadata"].get(
                "instructionType", "unknown"
            )
            stratum = by_instruction_type.setdefault(
                instruction_type, {"taskCount": 0, "verifiedSuccessCount": 0}
            )
            stratum["taskCount"] += 1
            stratum["verifiedSuccessCount"] += int(item["score"]["hardSuccess"])
        for stratum in by_instruction_type.values():
            stratum["verifiedSuccessRate"] = (
                stratum["verifiedSuccessCount"] / float(stratum["taskCount"])
            )
        splits[split] = {
            "taskCount": len(selected),
            "verifiedSuccessCount": len(solved),
            "verifiedSuccessRate": len(solved) / float(len(selected)),
            "teacherUnsolvedTaskIds": sorted(item["taskId"] for item in unsolved),
            "selectedAttemptByTask": {
                item["taskId"]: item.get("attempt") for item in selected
            },
            "byInstructionType": by_instruction_type,
        }
    return {
        "schemaVersion": 1,
        "teacherPolicy": experiment.teacher_policy,
        "source": "legacy-cache-migrated-and-current-evaluator-verified",
        "splits": splits,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="harness/training/configs/spreadsheetbench-v3.json",
    )
    parser.add_argument("--legacy-root", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()

    experiment = SpreadsheetExperiment(args.config)
    legacy_root = Path(args.legacy_root).resolve()
    destination = Path(args.destination).resolve()
    staging = destination.with_name(destination.name + ".migrating")
    timestamp = utc_now().replace(":", "").replace("+00:00", "Z")
    backup = destination.with_name(destination.name + "-concurrent-backup-" + timestamp)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    selected_by_split = {}
    migration_records = []
    for split in ("train", "validation"):
        selected_by_split[split] = []
        for task in experiment.tasks[split]:
            source_selected_path = legacy_selected_path(legacy_root, task["id"])
            source_selected = read_json(source_selected_path)
            source_attempt = source_selected_path.parent / "attempt-{}".format(
                source_selected.get("attempt", 1)
            )
            target_task_root = staging / split / task["id"]
            target_attempt = target_task_root / "migrated-legacy-v1"
            shutil.copytree(source_attempt, target_attempt)
            events_path = target_attempt / "events.jsonl"
            output_path = target_attempt / "workspace" / "output.xlsx"
            if not events_path.exists() or not output_path.exists():
                raise RuntimeError("legacy trajectory is incomplete: {}".format(source_attempt))

            case = experiment.task_case(task)
            score = evaluate_workbook(output_path, case["golden"], case["answerPosition"])
            migrated = json.loads(json.dumps(source_selected))
            migrated["taskId"] = task["id"]
            migrated["score"] = score
            migrated["trace"]["semanticActions"] = pi_trace_actions(
                events_path, "spreadsheetbench"
            )
            migrated["trace"]["semanticActionVersion"] = "semantic-actions-v1"
            migrated["migration"] = {
                "source": str(source_selected_path),
                "sourceExperiment": "harness-sft-rl-v1",
                "migratedAt": utc_now(),
                "evaluator": "current-spreadsheetbench-evaluator",
                "semanticActionAdapter": "semantic-actions-v1",
            }
            write_json(target_attempt / "result.json", migrated)
            write_json(target_task_root / "selected.json", migrated)
            selected_by_split[split].append(migrated)
            migration_records.append({
                "split": split,
                "taskId": task["id"],
                "hardSuccess": score["hardSuccess"],
                "accuracy": score["accuracy"],
                "semanticActionCount": len(migrated["trace"]["semanticActions"]),
                "source": str(source_selected_path),
            })
        write_json(
            staging / split / "summary.json",
            experiment.summarize_results(selected_by_split[split]),
        )

    if any(not record["semanticActionCount"] for record in migration_records):
        raise RuntimeError("at least one migrated trajectory has no semantic actions")
    if destination.exists():
        destination.rename(backup)
    staging.rename(destination)

    report = {
        "schemaVersion": 1,
        "generatedAt": utc_now(),
        "legacyRoot": str(legacy_root),
        "destination": str(destination),
        "backup": str(backup),
        "records": migration_records,
        "coverage": coverage_report(experiment, selected_by_split),
    }
    write_json(experiment.output_root / "artifacts" / "teacher-migration.json", report)
    write_json(
        experiment.output_root / "artifacts" / "teacher-coverage.json",
        report["coverage"],
    )
    print(json.dumps({
        "backup": str(backup),
        "trainSuccess": report["coverage"]["splits"]["train"]["verifiedSuccessCount"],
        "validationSuccess": report["coverage"]["splits"]["validation"]["verifiedSuccessCount"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
