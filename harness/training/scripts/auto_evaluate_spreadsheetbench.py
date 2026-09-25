#!/usr/bin/env python3

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNNER = PROJECT_ROOT / "harness" / "training" / "runners" / "spreadsheetbench.py"


def read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary.replace(path)


def experiment_info(config_path):
    config = read_json(config_path)
    output_root = Path(config["outputRoot"])
    methods = config.get("evaluationPolicy", {}).get("methods") or ["sft_only"]
    return {
        "config": config_path,
        "experimentId": config["experimentId"],
        "outputRoot": output_root,
        "methods": methods,
        "process": None,
        "logHandle": None,
        "status": "waiting",
    }


def final_summaries_exist(item):
    for method in item["methods"]:
        checkpoint = item["outputRoot"] / "checkpoints" / (method + ".json")
        summary = item["outputRoot"] / "runs" / method / "final-test-summary.json"
        if not checkpoint.is_file() or not summary.is_file():
            return False
        checkpoint_value = read_json(checkpoint)
        if checkpoint_value.get("status") != "trained":
            return False
        if read_json(summary).get("candidateId") != checkpoint_value.get("currentCandidateId"):
            return False
    return True


def checkpoints_trained(item):
    for method in item["methods"]:
        checkpoint = item["outputRoot"] / "checkpoints" / (method + ".json")
        if not checkpoint.is_file():
            return False
        checkpoint_value = read_json(checkpoint)
        if checkpoint_value.get("status") != "trained":
            return False
        if not method.startswith("sft"):
            continue
        validation_summary = (
            item["outputRoot"] / "runs" / method / "validation-ned-summary.json"
        )
        if not validation_summary.is_file():
            return False
        if (
            read_json(validation_summary).get("candidateId")
            != checkpoint_value.get("currentCandidateId")
        ):
            return False
    return True


def matching_evaluation_processes(config_path):
    matches = []
    config_name = config_path.name
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            arguments = (entry / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        decoded = [argument.decode("utf-8", errors="replace") for argument in arguments if argument]
        if "evaluate-final" not in decoded:
            continue
        if any(argument.endswith(config_name) for argument in decoded):
            matches.append(int(entry.name))
    return sorted(matches)


def launch_evaluation(item):
    log_path = item["outputRoot"] / "logs" / "auto-final-evaluation.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(log_path, "a", encoding="utf-8")
    command = [
        sys.executable,
        str(RUNNER),
        "evaluate-final",
        "--config",
        str(item["config"]),
    ]
    process = subprocess.Popen(
        command,
        cwd=str(PROJECT_ROOT),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    item["process"] = process
    item["logHandle"] = log_handle
    item["status"] = "evaluating"
    item["pid"] = process.pid
    item["log"] = str(log_path)


def snapshot(items, state_path):
    write_json(
        state_path,
        {
            "updatedAtUnix": time.time(),
            "experiments": [
                {
                    "experimentId": item["experimentId"],
                    "config": str(item["config"]),
                    "outputRoot": str(item["outputRoot"]),
                    "status": item["status"],
                    "pid": item.get("pid"),
                    "log": item.get("log"),
                }
                for item in items
            ],
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--max-active", type=int, default=1)
    parser.add_argument(
        "--state-file",
        default="outputs/harness-sft-rl-v3-ablations/auto-final-evaluation-state.json",
    )
    args = parser.parse_args()

    items = [experiment_info((PROJECT_ROOT / path).resolve()) for path in args.configs]
    state_path = Path(args.state_file)

    while True:
        unfinished = False
        active_count = 0
        for item in items:
            process = item["process"]
            if process is not None:
                return_code = process.poll()
                if return_code is None:
                    active_count += 1
                    unfinished = True
                    continue
                item["logHandle"].close()
                item["process"] = None
                item["status"] = "completed" if return_code == 0 else "failed"
                item["returnCode"] = return_code

            if item["status"] in {"completed", "failed"}:
                continue
            if final_summaries_exist(item):
                item["status"] = "completed"
                continue
            if checkpoints_trained(item):
                external_pids = matching_evaluation_processes(item["config"])
                item["externalPids"] = external_pids
                if external_pids:
                    item["status"] = "external_evaluating"
                    active_count += 1
                    unfinished = True
                    continue
                if active_count >= args.max_active:
                    item["status"] = "queued"
                    unfinished = True
                    continue
                launch_evaluation(item)
                active_count += 1
                unfinished = True
            else:
                item["status"] = "waiting"
                unfinished = True

        snapshot(items, state_path)
        if not unfinished:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
