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
    return {
        "config": config_path,
        "experimentId": config["experimentId"],
        "outputRoot": output_root,
        "checkpoint": output_root / "checkpoints" / "sft_only.json",
        "validationSummary": output_root / "runs" / "sft_only" / "validation-ned-summary.json",
        "process": None,
        "logHandle": None,
        "status": "waiting",
        "restartCount": 0,
        "nextLaunchAtUnix": 0.0,
    }


def training_complete(item):
    if not item["checkpoint"].is_file() or not item["validationSummary"].is_file():
        return False
    return read_json(item["checkpoint"]).get("status") == "trained"


def matching_processes(config_path):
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
        if "train-sft" not in decoded:
            continue
        if not any(argument.endswith(config_name) for argument in decoded):
            continue
        matches.append(int(entry.name))
    return sorted(matches)


def launch_training(item):
    log_path = item["outputRoot"] / "logs" / "auto-resume-training.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(log_path, "a", encoding="utf-8")
    process = subprocess.Popen(
        [
            sys.executable,
            str(RUNNER),
            "train-sft",
            "--config",
            str(item["config"]),
        ],
        cwd=str(PROJECT_ROOT),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    item["process"] = process
    item["logHandle"] = log_handle
    item["status"] = "running"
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
                    "externalPids": item.get("externalPids", []),
                    "restartCount": item["restartCount"],
                    "nextLaunchAtUnix": item["nextLaunchAtUnix"],
                    "lastReturnCode": item.get("lastReturnCode"),
                    "log": item.get("log"),
                }
                for item in items
            ],
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--restart-delay-seconds", type=int, default=30)
    parser.add_argument("--max-restart-delay-seconds", type=int, default=900)
    parser.add_argument("--max-active", type=int, default=5)
    parser.add_argument(
        "--state-file",
        default="outputs/harness-sft-rl-v3-ablations/sft-training-supervisor-state.json",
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
                    item["status"] = "running"
                    active_count += 1
                    unfinished = True
                    continue
                item["logHandle"].close()
                item["process"] = None
                item["lastReturnCode"] = return_code
                item["pid"] = None
                if return_code != 0:
                    item["restartCount"] += 1
                    delay = min(
                        args.max_restart_delay_seconds,
                        args.restart_delay_seconds * (2 ** (item["restartCount"] - 1)),
                    )
                    item["nextLaunchAtUnix"] = time.time() + delay
                    item["status"] = "restart_pending"
                    unfinished = True
                    continue

            if training_complete(item):
                item["status"] = "completed"
                item["externalPids"] = []
                continue

            external_pids = matching_processes(item["config"])
            item["externalPids"] = external_pids
            if external_pids:
                item["status"] = "external_running"
                active_count += 1
                unfinished = True
                continue

            if time.time() < item["nextLaunchAtUnix"]:
                item["status"] = "backing_off"
                unfinished = True
                continue
            if active_count >= args.max_active:
                item["status"] = "queued"
                unfinished = True
                continue
            launch_training(item)
            active_count += 1
            unfinished = True

        snapshot(items, state_path)
        if not unfinished:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
