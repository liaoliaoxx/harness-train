#!/usr/bin/env python3

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = PROJECT_ROOT / "harness" / "training" / "configs" / "generated"
BASE_CONFIG = PROJECT_ROOT / "harness" / "training" / "configs" / "spreadsheetbench-v3-stht-all-failure.json"
RUNNER = PROJECT_ROOT / "harness" / "training" / "runners" / "spreadsheetbench.py"
OUTPUT_ROOT = Path("outputs/harness-sft-rl-v3-table10/start-probes")
PYTHON = sys.executable
GPT_KEY = os.environ.get("OPENAI_API_KEY", "")


SPECS = {
    "self-sft": {
        "sourceRoot": Path("outputs/harness-sft-rl-v3-self-success/sft-self-success-54-success-nonreg-ned"),
        "sourceMethod": "sft_only",
        "serves": ["self-sft-full-rl"],
    },
    "uniform-sft": {
        "sourceRoot": Path("outputs/harness-sft-rl-v3-stht/uniform-k10"),
        "sourceMethod": "uniform_sft",
        "serves": ["uniform-sft-full-rl"],
    },
    "stht-sft": {
        "sourceRoot": Path("outputs/harness-sft-rl-v3-stht/all-failure"),
        "sourceMethod": "stht_sft",
        "serves": ["stht-all-failure", "stht-autosaddler"],
    },
    "skillgrad": {
        "sourceRoot": Path("outputs/harness-sft-rl-v3-table10/skillgrad-to-full-rl"),
        "sourceMethod": "skillgrad",
        "serves": ["skillgrad-full-rl"],
    },
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".{}.tmp".format(os.getpid()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def config_path(name):
    return CONFIG_ROOT / "spreadsheet-table10-start-probe-{}.json".format(name)


def output_path(name):
    return OUTPUT_ROOT / name


def prepare_one(name):
    spec = SPECS[name]
    source_state = read_json(spec["sourceRoot"] / "checkpoints" / (spec["sourceMethod"] + ".json"))
    if source_state.get("status") != "trained":
        raise RuntimeError("source checkpoint is not trained: {}".format(name))
    source_id = source_state["currentCandidateId"]
    config = copy.deepcopy(read_json(BASE_CONFIG))
    config["experimentId"] = "spreadsheet-table10-start-probe-{}".format(name)
    config["outputRoot"] = str(output_path(name))
    config["training"]["searchPolicy"] = "table10-start-probe-{}-v1".format(name)
    config["stht"]["probeMethod"] = "stht_probe"
    config["stht"]["probeCandidates"] = 5
    config["stht"]["reportCandidateBudgets"] = [5]
    config["armInitialization"] = {
        "stht_probe": {
            "sourceRoot": str(spec["sourceRoot"]),
            "sourceMethod": spec["sourceMethod"],
            "sourceCandidateId": source_id,
            "destinationCandidateId": "{}-probe-init".format(name),
        }
    }
    config["evaluationPolicy"]["methods"] = ["stht_probe"]
    write_json(config_path(name), config)
    return source_id


def summary_path(name):
    return output_path(name) / "artifacts" / "stht" / "probe" / "summary.json"


def pid_path(name):
    return output_path(name) / "start-probe.pid"


def pid_alive(path):
    try:
        pid = int(Path(path).read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def run_one(name):
    prepare_one(name)
    environment = os.environ.copy()
    environment["OPENAI_API_KEY"] = GPT_KEY
    environment["PYTHONUNBUFFERED"] = "1"
    environment["HARNESS_EVENT_STDOUT"] = "1"
    log = output_path(name) / "start-probe.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        return subprocess.call(
            [PYTHON, "-u", str(RUNNER), "stht-probe", "--config", str(config_path(name))],
            cwd=str(PROJECT_ROOT),
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )


def launch_one(name):
    source_id = prepare_one(name)
    if summary_path(name).is_file():
        return {"probe": name, "state": "complete", "sourceCandidateId": source_id, "serves": SPECS[name]["serves"]}
    running = pid_alive(pid_path(name))
    if running:
        return {"probe": name, "state": "running", "pid": running, "sourceCandidateId": source_id, "serves": SPECS[name]["serves"]}
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "run-one", name],
        cwd=str(PROJECT_ROOT),
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    output_path(name).mkdir(parents=True, exist_ok=True)
    pid_path(name).write_text(str(process.pid) + "\n", encoding="utf-8")
    return {"probe": name, "state": "launched", "pid": process.pid, "sourceCandidateId": source_id, "serves": SPECS[name]["serves"]}


def status_one(name):
    row = {
        "probe": name,
        "complete": summary_path(name).is_file(),
        "pid": pid_alive(pid_path(name)),
        "serves": SPECS[name]["serves"],
    }
    if row["complete"]:
        summary = read_json(summary_path(name))
        row.update({
            "taskCount": summary.get("taskCount"),
            "updateAvailableTaskCount": summary.get("updateAvailableTaskCount"),
            "updateAvailability": summary.get("updateAvailability"),
        })
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "launch", "run-one", "status"))
    parser.add_argument("probe", nargs="?", choices=tuple(SPECS))
    args = parser.parse_args()
    names = (args.probe,) if args.probe else tuple(SPECS)
    if args.command == "prepare":
        print(json.dumps([{"probe": name, "sourceCandidateId": prepare_one(name)} for name in names], indent=2))
    elif args.command == "launch":
        print(json.dumps([launch_one(name) for name in names], indent=2))
    elif args.command == "status":
        print(json.dumps([status_one(name) for name in names], indent=2))
    else:
        if not args.probe:
            raise SystemExit("run-one requires a probe")
        raise SystemExit(run_one(args.probe))


if __name__ == "__main__":
    main()
