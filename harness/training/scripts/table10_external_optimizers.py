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
CONFIG_ROOT = PROJECT_ROOT / "harness" / "training" / "configs" / "generated"
REQUIRED_GPT_KEY = os.environ.get("OPENAI_API_KEY", "")
PYTHON = sys.executable

SPECS = {
    "spreadsheet-skillgrad-rl": {
        "runner": PROJECT_ROOT / "harness/training/runners/spreadsheetbench.py",
        "base": PROJECT_ROOT / "harness/training/configs/spreadsheetbench-v3-rl-full.json",
        "output": Path("outputs/harness-sft-rl-v3-table10/skillgrad-to-full-rl"),
        "commands": ["train-skillgrad", "train-rl-full", "evaluate-final", "evaluate-rl-learning-curve"],
        "dependency": None,
        "kind": "skillgrad",
    },
    "spreadsheet-stht-autosaddler": {
        "runner": PROJECT_ROOT / "harness/training/runners/spreadsheetbench.py",
        "base": PROJECT_ROOT / "harness/training/configs/spreadsheetbench-v3-stht-all-failure.json",
        "output": Path("outputs/harness-sft-rl-v3-table10/stht-to-autosaddler"),
        "commands": ["train-autosaddler", "evaluate-final", "evaluate-autosaddler-learning-curve"],
        "dependency": Path("outputs/harness-sft-rl-v3-stht/all-failure/checkpoints/stht_sft.json"),
        "sourceRoot": Path("outputs/harness-sft-rl-v3-stht/all-failure"),
        "kind": "autosaddler",
    },
    "docvqa-skillgrad-rl": {
        "runner": PROJECT_ROOT / "harness/training/runners/docvqa.py",
        "base": PROJECT_ROOT / "harness/training/configs/docvqa-v1-rl-full.json",
        "output": Path("outputs/harness-sft-rl-v3-docvqa/table10-skillgrad-to-full-rl"),
        "commands": ["train-skillgrad", "train-rl-full", "evaluate-final", "evaluate-rl-learning-curve"],
        "dependency": None,
        "kind": "skillgrad",
    },
    "docvqa-stht-autosaddler": {
        "runner": PROJECT_ROOT / "harness/training/runners/docvqa.py",
        "base": PROJECT_ROOT / "harness/training/configs/docvqa-v1-stht-all-failure.json",
        "output": Path("outputs/harness-sft-rl-v3-docvqa/table10-stht-to-autosaddler"),
        "commands": ["train-autosaddler", "evaluate-final", "evaluate-autosaddler-learning-curve"],
        "dependency": Path("outputs/harness-sft-rl-v3-docvqa/stht-all-failure/checkpoints/stht_sft.json"),
        "sourceRoot": Path("outputs/harness-sft-rl-v3-docvqa/stht-all-failure"),
        "kind": "autosaddler",
    },
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def config_path(name):
    return CONFIG_ROOT / (name + ".json")


def prepare_config(name, spec):
    config = copy.deepcopy(read_json(spec["base"]))
    config["experimentId"] = name
    config["outputRoot"] = str(spec["output"])
    config["training"]["searchPolicy"] = name + "-v1"
    if spec["kind"] == "skillgrad":
        config["evaluationPolicy"]["methods"] = ["rl_full"]
        config["armInitialization"] = {
            "rl_full": {
                "sourceRoot": str(spec["output"]),
                "sourceMethod": "skillgrad",
                "destinationCandidateId": "skillgrad-init",
            }
        }
    else:
        config["evaluationPolicy"]["methods"] = ["autosaddler"]
        config["armInitialization"] = {
            "autosaddler": {
                "sourceRoot": str(spec["sourceRoot"]),
                "sourceMethod": "stht_sft",
                "destinationCandidateId": "stht-sft-autosaddler-init",
            }
        }
    write_json(config_path(name), config)


def checkpoint_complete(path):
    try:
        return read_json(path).get("status") == "trained"
    except (OSError, ValueError):
        return False


def pipeline_complete(spec):
    method = "rl_full" if spec["kind"] == "skillgrad" else "autosaddler"
    return checkpoint_complete(spec["output"] / "checkpoints" / (method + ".json")) and (
        spec["output"] / "runs" / method / "final-test-summary.json"
    ).is_file()


def run_pipeline(name, spec):
    output = spec["output"]
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "table10-pipeline.log"
    dependency = spec.get("dependency")
    while dependency and not checkpoint_complete(dependency):
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write("waiting for trained dependency: {}\n".format(dependency))
        time.sleep(60)
    environment = os.environ.copy()
    environment["OPENAI_API_KEY"] = REQUIRED_GPT_KEY
    environment["PYTHONUNBUFFERED"] = "1"
    environment["HARNESS_EVENT_STDOUT"] = "1"
    for command in spec["commands"]:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write("START {} {}\n".format(command, time.strftime("%Y-%m-%dT%H:%M:%S%z")))
            handle.flush()
            completed = subprocess.run(
                [PYTHON, "-u", str(spec["runner"]), command, "--config", str(config_path(name))],
                cwd=str(PROJECT_ROOT), env=environment, stdout=handle, stderr=subprocess.STDOUT,
            )
            handle.write("END {} rc={} {}\n".format(
                command, completed.returncode, time.strftime("%Y-%m-%dT%H:%M:%S%z")
            ))
        if completed.returncode:
            return completed.returncode
    return 0


def launch(name, spec):
    prepare_config(name, spec)
    if pipeline_complete(spec):
        return {"name": name, "state": "complete"}
    pid_path = spec["output"] / "table10-pipeline.pid"
    if pid_path.is_file():
        try:
            pid = int(pid_path.read_text().strip())
            os.kill(pid, 0)
            return {"name": name, "state": "running", "pid": pid}
        except (OSError, ValueError):
            pass
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "run-one", name],
        cwd=str(PROJECT_ROOT), env=os.environ.copy(), stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
    )
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(str(process.pid) + "\n", encoding="utf-8")
    return {"name": name, "state": "launched", "pid": process.pid}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "launch", "status", "run-one"])
    parser.add_argument("name", nargs="?", choices=sorted(SPECS))
    args = parser.parse_args()
    if args.command == "run-one":
        raise SystemExit(run_pipeline(args.name, SPECS[args.name]))
    for name, spec in SPECS.items():
        prepare_config(name, spec)
    if args.command == "prepare":
        return
    if args.command == "launch":
        names = [args.name] if args.name else list(SPECS)
        print(json.dumps([launch(name, SPECS[name]) for name in names], indent=2))
        return
    rows = []
    for name, spec in SPECS.items():
        pid_path = spec["output"] / "table10-pipeline.pid"
        pid = int(pid_path.read_text().strip()) if pid_path.is_file() else None
        alive = False
        if pid:
            try:
                os.kill(pid, 0)
                alive = True
            except OSError:
                pass
        rows.append({"name": name, "complete": pipeline_complete(spec), "alive": alive, "pid": pid})
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
