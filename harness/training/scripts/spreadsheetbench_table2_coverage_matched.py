#!/usr/bin/env python3
import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = PROJECT_ROOT / "harness" / "training" / "configs"
RUNNER = PROJECT_ROOT / "harness" / "training" / "runners" / "spreadsheetbench.py"
BASE_CONFIG = CONFIG_ROOT / "spreadsheetbench-v3-sft-self-success-16-matched.json"
TASK_IDS_PATH = PROJECT_ROOT / "datasets" / "splits" / "spreadsheetbench" / "table2-coverage-matched-14.json"
OUTPUT_ROOT = Path("outputs/harness-sft-rl-v3-table2-coverage-matched")

VARIANTS = {
    "self-success": {
        "condition": "correct",
        "trainingSourceRoot": "outputs/harness-sft-rl-v3-self-traces/runs/shared/self-success",
    },
    "self-contrast": {
        "condition": "self_contrast",
        "trainingSourceRoot": "outputs/harness-sft-rl-v3-self-traces/runs/shared/self-contrast",
    },
    "gpt-teacher": {
        "condition": "correct",
        "trainingSourceRoot": "outputs/harness-sft-rl-v3/runs/shared/teacher",
    },
    "shuffled-teacher": {
        "condition": "shuffled",
        "trainingSourceRoot": "outputs/harness-sft-rl-v3/runs/shared/teacher",
    },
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
    return CONFIG_ROOT / "spreadsheetbench-v3-table2-matched-{}.json".format(name)


def variant_root(name):
    return OUTPUT_ROOT / name


def prepare_configs():
    base = read_json(BASE_CONFIG)
    task_manifest = read_json(TASK_IDS_PATH)
    if len(task_manifest["taskIds"]) != 14:
        raise ValueError("Table 2 coverage manifest must contain exactly 14 tasks")
    generated = []
    for name, supervision in VARIANTS.items():
        config = copy.deepcopy(base)
        config["experimentId"] = "spreadsheetbench-v3-table2-matched-{}".format(name)
        config["outputRoot"] = str(variant_root(name))
        config["sftSupervision"].update(supervision)
        config["sftSupervision"]["positiveOnly"] = True
        config["sftSupervision"]["taskIdsPath"] = str(TASK_IDS_PATH)
        config["sftSupervision"]["trainingExampleCount"] = 60
        config["training"]["searchPolicy"] = "table2-coverage-matched-14-v1"
        write_json(config_path(name), config)
        generated.append(str(config_path(name)))
    write_json(OUTPUT_ROOT / "artifacts" / "design.json", {
        "schemaVersion": 1,
        "taskIdsPath": str(TASK_IDS_PATH),
        "taskCount": 14,
        "trainingExampleCount": 60,
        "baseConfig": str(BASE_CONFIG),
        "variants": list(VARIANTS),
        "fixedControls": {
            "actor": base["models"]["actor"],
            "modifier": base["models"]["modifier"],
            "splitProtocol": base["splitProtocol"],
            "training": {key: value for key, value in base["training"].items() if key != "searchPolicy"},
        },
    })
    return generated


def is_process_alive(pid_path):
    if not pid_path.is_file():
        return False
    try:
        os.kill(int(pid_path.read_text(encoding="utf-8").strip()), 0)
        return True
    except (OSError, ValueError):
        return False


def variant_status(name):
    root = variant_root(name)
    checkpoint = root / "checkpoints" / "sft_only.json"
    validation = root / "runs" / "sft_only" / "validation-ned-summary.json"
    final = root / "runs" / "sft_only" / "final-test-summary.json"
    pid_path = root / "table2-pipeline.pid"
    trained = checkpoint.is_file() and read_json(checkpoint).get("status") == "trained"
    if final.is_file() and validation.is_file():
        state = "complete"
    elif is_process_alive(pid_path):
        state = "running"
    elif trained:
        state = "trained-awaiting-evaluation"
    elif root.exists():
        state = "partial"
    else:
        state = "not-started"
    return {"name": name, "state": state, "trained": trained, "validation": validation.is_file(), "final": final.is_file()}


def launch_ready():
    prepare_configs()
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("missing OPENAI_API_KEY")
    launched = []
    for name in VARIANTS:
        status = variant_status(name)
        if status["state"] in {"complete", "running"}:
            continue
        root = variant_root(name)
        root.mkdir(parents=True, exist_ok=True)
        log_path = root / "table2-pipeline.log"
        command = [
            "/bin/bash",
            "-c",
            "set -e; "
            "{python} -u {runner} train-sft --config {config}; "
            "{python} -u {runner} evaluate-validation-ned --config {config}; "
            "{python} -u {runner} evaluate-final --config {config}".format(
                python=sys.executable,
                runner=RUNNER,
                config=config_path(name),
            ),
        ]
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        environment["HARNESS_EVENT_STDOUT"] = "1"
        log_handle = log_path.open("ab")
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_handle.close()
        (root / "table2-pipeline.pid").write_text("{}\n".format(process.pid), encoding="utf-8")
        launched.append({"name": name, "pid": process.pid, "log": str(log_path)})
    print(json.dumps({"launched": launched, "status": [variant_status(name) for name in VARIANTS]}, ensure_ascii=False, indent=2))


def summarize():
    rows = {
        "initial": {
            "coverageMatchedNed": 0.4771,
            "coverageMatchedSuccess": 0.7321,
            "successCount": 205,
            "count": 280,
            "note": "same frozen initialization and held-out protocol",
        }
    }
    for name in VARIANTS:
        root = variant_root(name)
        validation_path = root / "runs" / "sft_only" / "validation-ned-summary.json"
        final_path = root / "runs" / "sft_only" / "final-test-summary.json"
        row = {"status": variant_status(name)["state"]}
        if validation_path.is_file():
            validation = read_json(validation_path)
            row.update({"coverageMatchedNed": validation.get("meanNed"), "nedCount": validation.get("nedCount")})
        if final_path.is_file():
            final = read_json(final_path)
            row.update({
                "coverageMatchedSuccess": final.get("hardSuccessRate"),
                "successCount": sum(item["hardSuccess"] for item in final.get("taskScores", [])),
                "count": final.get("count"),
                "candidateId": final.get("candidateId"),
            })
        rows[name] = row
    report = {
        "schemaVersion": 1,
        "definition": "Matched SFT training on the same 14-task support with 60 examples and identical modifier, initialization, and search budget; evaluation remains on the standard held-out splits.",
        "rows": rows,
    }
    write_json(OUTPUT_ROOT / "artifacts" / "table2-coverage-matched-summary.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run-ready", "status", "summarize"])
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps({"configs": prepare_configs()}, ensure_ascii=False, indent=2))
    elif args.command == "run-ready":
        launch_ready()
    elif args.command == "status":
        prepare_configs()
        print(json.dumps([variant_status(name) for name in VARIANTS], ensure_ascii=False, indent=2))
    else:
        prepare_configs()
        summarize()


if __name__ == "__main__":
    main()
