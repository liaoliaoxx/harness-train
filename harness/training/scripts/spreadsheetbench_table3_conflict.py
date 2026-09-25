#!/usr/bin/env python3
import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = PROJECT_ROOT / "harness" / "training" / "configs"
RUNNER = PROJECT_ROOT / "harness" / "training" / "runners" / "spreadsheetbench.py"
COLLECTION_CONFIG = CONFIG_ROOT / "spreadsheetbench-v3-teacher-reward-conflict-collection.json"
ROOT = Path("outputs/harness-sft-rl-v3-teacher-reward-conflict")
TEACHER_ROOT = ROOT / "teacher-collection" / "runs" / "shared" / "teacher"
TRAIN_TASKS = ROOT / "teacher-collection" / "artifacts" / "conflict-train-task-ids.json"
VALIDATION_TASKS = ROOT / "teacher-collection" / "artifacts" / "conflict-validation-task-ids.json"
COLLECTION_SUMMARY = ROOT / "teacher-collection" / "artifacts" / "teacher-conflict-summary.json"

VARIANTS = {
    "initial": {"methods": [], "command": None, "components": ["S"]},
    "skill-sft": {"methods": ["sft_only"], "command": "train-sft", "components": ["S"]},
    "skill-rl": {"methods": ["rl_only"], "command": "train-rl", "components": ["S"]},
    "full-rl": {"methods": ["rl_full"], "command": "train-rl-full", "components": ["P", "S", "T", "W", "L"]},
    "autosaddler": {"methods": ["autosaddler"], "command": "train-autosaddler", "components": ["P", "S", "T", "W", "L"]},
}


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def config_path(name):
    return CONFIG_ROOT / "spreadsheetbench-v3-table3-conflict-{}.json".format(name)


def output_root(name):
    return ROOT / name


def prepare_configs(require_manifests=False):
    if require_manifests and (not TRAIN_TASKS.is_file() or not VALIDATION_TASKS.is_file()):
        raise RuntimeError("teacher-conflict task manifests are not complete")
    base = read_json(COLLECTION_CONFIG)
    for name, variant in VARIANTS.items():
        config = copy.deepcopy(base)
        config.pop("teacherConflictPolicy", None)
        config["experimentId"] = "spreadsheetbench-v3-table3-conflict-{}".format(name)
        config["outputRoot"] = str(output_root(name))
        config["teacherSourceRoot"] = str(TEACHER_ROOT)
        config["sftSupervision"].update({
            "condition": "correct",
            "positiveOnly": True,
            "trainingSourceRoot": str(TEACHER_ROOT),
            "validationSourceRoot": str(TEACHER_ROOT),
            "taskIdsPath": str(TRAIN_TASKS),
            "trainingExampleCount": 60,
        })
        config["training"].update({
            "candidatesPerIteration": 8,
            "prefilterTopK": 2,
            "modifierAttempts": 8,
            "allowedComponents": variant["components"],
            "stagedSkillIterations": 10,
            "taskIdsPath": str(TRAIN_TASKS),
            "selectionTaskIdsPath": str(VALIDATION_TASKS),
            "trainingExampleCount": 60,
            "searchPolicy": "table3-teacher-reward-conflict-{}-v1".format(name),
        })
        config["rewardPolicy"] = {
            "rl": "cost_aware_lexicographic",
            "sft": "mean_ned",
            "sftSuccessNonRegression": True,
            "recordPairedSuccessTransitions": True,
        }
        config["evaluationPolicy"] = {
            "methods": variant["methods"],
            "includeInitial": name == "initial",
            "actorConcurrency": 5,
            "validationTaskIdsPath": str(VALIDATION_TASKS),
        }
        config["reporting"] = {
            "rewardFormula": "hardSuccessRate - 0.01 * meanToolCalls",
            "teacherNedSplit": "conflict-validation",
        }
        write_json(config_path(name), config)


def process_alive(path):
    if not path.is_file():
        return False
    try:
        os.kill(int(path.read_text(encoding="utf-8").strip()), 0)
        return True
    except (OSError, ValueError):
        return False


def collection_ready():
    if not COLLECTION_SUMMARY.is_file():
        return False
    summary = read_json(COLLECTION_SUMMARY)
    return all(summary["splits"][split]["qualifiedCount"] > 0 for split in ("train", "validation"))


def status(name):
    root = output_root(name)
    pid_path = root / "table3-pipeline.pid"
    validation = root / "artifacts" / "validation-ned-comparison.json"
    final = root / "artifacts" / "final-comparison.json"
    if validation.is_file() and final.is_file():
        state = "complete"
    elif process_alive(pid_path):
        state = "running"
    elif root.exists():
        state = "partial"
    else:
        state = "waiting"
    return {"name": name, "state": state, "validation": validation.is_file(), "final": final.is_file()}


def launch_ready():
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("missing OPENAI_API_KEY")
    if not collection_ready():
        print(json.dumps({"launched": [], "reason": "teacher-conflict collection incomplete"}, indent=2))
        return []
    prepare_configs(require_manifests=True)
    launched = []
    for name, variant in VARIANTS.items():
        current = status(name)
        if current["state"] in {"running", "complete"}:
            continue
        commands = []
        if variant["command"]:
            commands.append(variant["command"])
        commands.extend(["evaluate-validation-ned", "evaluate-final"])
        command = "set -e; " + "; ".join(
            "{python} {runner} {command} --config {config}".format(
                python=sys.executable,
                runner=RUNNER,
                command=command_name,
                config=config_path(name),
            )
            for command_name in commands
        )
        root = output_root(name)
        root.mkdir(parents=True, exist_ok=True)
        log_handle = (root / "table3-pipeline.log").open("ab")
        process = subprocess.Popen(
            ["/bin/bash", "-c", command],
            cwd=PROJECT_ROOT,
            env=os.environ.copy(),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_handle.close()
        (root / "table3-pipeline.pid").write_text("{}\n".format(process.pid), encoding="utf-8")
        launched.append({"name": name, "pid": process.pid})
    print(json.dumps({"launched": launched}, indent=2))
    return launched


def wait_and_run():
    while not collection_ready():
        collection_pid = ROOT / "teacher-collection" / "collect-conflict-teachers.pid"
        if collection_pid.is_file() and not process_alive(collection_pid):
            raise RuntimeError("teacher-conflict collection stopped before producing manifests")
        time.sleep(60)
    launch_ready()


def summarize():
    rows = {}
    for name, variant in VARIANTS.items():
        root = output_root(name)
        validation_path = root / "artifacts" / "validation-ned-comparison.json"
        label = "initial" if name == "initial" else variant["methods"][0]
        row = {"status": status(name)["state"]}
        if validation_path.is_file():
            summary = read_json(validation_path).get(label)
            if summary:
                row.update({
                    "ned": summary.get("meanNed"),
                    "nedCount": summary.get("nedCount"),
                    "hardSuccessRate": summary.get("hardSuccessRate"),
                    "toolCalls": summary.get("meanToolCalls"),
                    "reward": (
                        summary.get("hardSuccessRate", 0.0)
                        - 0.01 * summary.get("meanToolCalls", 0.0)
                    ),
                    "candidateId": summary.get("candidateId"),
                })
        rows[name] = row
    report = {
        "schemaVersion": 1,
        "rewardFormula": "hardSuccessRate - 0.01 * meanToolCalls",
        "rows": rows,
    }
    write_json(ROOT / "artifacts" / "table3-summary.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "status", "run-ready", "wait-and-run", "summarize"])
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_configs()
        print(json.dumps({"configs": [str(config_path(name)) for name in VARIANTS]}, indent=2))
    elif args.command == "status":
        print(json.dumps({
            "collectionReady": collection_ready(),
            "variants": [status(name) for name in VARIANTS],
        }, indent=2))
    elif args.command == "run-ready":
        launch_ready()
    elif args.command == "wait-and-run":
        wait_and_run()
    else:
        summarize()


if __name__ == "__main__":
    main()
