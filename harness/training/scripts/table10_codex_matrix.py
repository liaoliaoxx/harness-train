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
OUTPUT_ROOT = Path("outputs/harness-sft-rl-v3-table10-codex")
PYTHON = sys.executable
GPT_KEY = os.environ.get("OPENAI_API_KEY", "")

BENCHMARKS = {
    "spreadsheetbench": {
        "runner": PROJECT_ROOT / "harness/training/runners/spreadsheetbench.py",
        "base": PROJECT_ROOT / "harness/training/configs/spreadsheetbench-v3.json",
        "correct": PROJECT_ROOT / "harness/training/configs/spreadsheetbench-v3-sft-correct-57-success-nonreg-ned.json",
        "self": PROJECT_ROOT / "harness/training/configs/spreadsheetbench-v3-self-trace-collection.json",
        "uniform": PROJECT_ROOT / "harness/training/configs/spreadsheetbench-v3-stht-uniform.json",
        "stht": PROJECT_ROOT / "harness/training/configs/spreadsheetbench-v3-stht-all-failure.json",
    },
    "docvqa": {
        "runner": PROJECT_ROOT / "harness/training/runners/docvqa.py",
        "base": PROJECT_ROOT / "harness/training/configs/docvqa-v1.json",
        "correct": PROJECT_ROOT / "harness/training/configs/docvqa-v1-sft-correct-success-only.json",
        "self": PROJECT_ROOT / "harness/training/configs/docvqa-v1-self-trace-collection.json",
        "uniform": PROJECT_ROOT / "harness/training/configs/docvqa-v1-stht-uniform.json",
        "stht": PROJECT_ROOT / "harness/training/configs/docvqa-v1-stht-all-failure.json",
    },
}

METHODS = (
    "full-rl",
    "correct-sft",
    "self-sft-full-rl",
    "uniform-sft-full-rl",
    "stht-all-failure",
    "skillgrad-full-rl",
    "stht-autosaddler",
)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".{}.tmp".format(os.getpid()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)

def root_for(benchmark, method):
    return OUTPUT_ROOT / benchmark / method

def config_path(benchmark, method):
    return CONFIG_ROOT / "{}-codex-table10-{}.json".format(benchmark, method)

def common(config, benchmark, method):
    value = copy.deepcopy(config)
    value["experimentId"] = "{}-codex-table10-{}".format(benchmark, method)
    value["outputRoot"] = str(root_for(benchmark, method))
    value["runtimeHarness"] = "codex"
    value["initialCandidateId"] = "codex-initial-v1"
    value["armInitialization"] = value.get("armInitialization") or {}
    value["training"]["actorConcurrency"] = 1
    value["evaluationPolicy"]["actorConcurrency"] = 2
    value["training"]["searchPolicy"] = "{}-codex-table10-v1".format(method)
    return value

def prepare_configs():
    for benchmark, paths in BENCHMARKS.items():
        teacher_root = root_for(benchmark, "correct-sft") / "runs/shared/teacher"
        stht_root = root_for(benchmark, "stht-all-failure")

        full = common(read_json(paths["base"]), benchmark, "full-rl")
        full["evaluationPolicy"]["methods"] = ["rl_full"]
        write_json(config_path(benchmark, "full-rl"), full)

        correct = common(read_json(paths["correct"]), benchmark, "correct-sft")
        correct["teacherSourceRoot"] = str(teacher_root)
        correct["evaluationPolicy"]["methods"] = ["sft_only"]
        write_json(config_path(benchmark, "correct-sft"), correct)

        self_value = common(read_json(paths["self"]), benchmark, "self-sft-full-rl")
        self_value["teacherSourceRoot"] = str(teacher_root)
        self_value["sftSupervision"] = {
            "condition": "correct",
            "positiveOnly": True,
            "trainingSourceRoot": str(root_for(benchmark, "self-sft-full-rl") / "runs/shared/self-success"),
            "validationSourceRoot": str(teacher_root),
            "trainingExampleCount": (
                int(self_value["training"]["batchSize"])
                * int(self_value["training"]["iterations"])
            ),
            "seed": 20260916,
        }
        self_value["armInitialization"] = {
            "rl_full": {
                "sourceRoot": str(root_for(benchmark, "self-sft-full-rl")),
                "sourceMethod": "sft_only",
                "destinationCandidateId": "self-sft-init",
            }
        }
        self_value["evaluationPolicy"]["methods"] = ["rl_full"]
        write_json(config_path(benchmark, "self-sft-full-rl"), self_value)

        uniform = common(read_json(paths["uniform"]), benchmark, "uniform-sft-full-rl")
        uniform["teacherSourceRoot"] = str(teacher_root)
        uniform["stht"]["probeSourceRoot"] = str(stht_root)
        write_json(config_path(benchmark, "uniform-sft-full-rl"), uniform)

        stht = common(read_json(paths["stht"]), benchmark, "stht-all-failure")
        stht["teacherSourceRoot"] = str(teacher_root)
        write_json(config_path(benchmark, "stht-all-failure"), stht)

        skillgrad = common(read_json(paths["base"]), benchmark, "skillgrad-full-rl")
        skillgrad["evaluationPolicy"]["methods"] = ["rl_full"]
        skillgrad["armInitialization"] = {
            "rl_full": {
                "sourceRoot": str(root_for(benchmark, "skillgrad-full-rl")),
                "sourceMethod": "skillgrad",
                "destinationCandidateId": "skillgrad-init",
            }
        }
        write_json(config_path(benchmark, "skillgrad-full-rl"), skillgrad)

        autosaddler = common(read_json(paths["stht"]), benchmark, "stht-autosaddler")
        autosaddler["teacherSourceRoot"] = str(teacher_root)
        autosaddler["evaluationPolicy"]["methods"] = ["autosaddler"]
        autosaddler["armInitialization"] = {
            "autosaddler": {
                "sourceRoot": str(stht_root),
                "sourceMethod": "stht_sft",
                "destinationCandidateId": "stht-sft-autosaddler-init",
            }
        }
        write_json(config_path(benchmark, "stht-autosaddler"), autosaddler)

def trained(path):
    try:
        return read_json(path).get("status") == "trained"
    except (OSError, ValueError):
        return False

def teacher_ready(benchmark):
    root = root_for(benchmark, "correct-sft") / "runs/shared/teacher"
    return (root / "train/summary.json").is_file() and (root / "validation/summary.json").is_file()

def wait_for(predicate, message, log):
    while not predicate():
        with log.open("a", encoding="utf-8") as handle:
            handle.write("WAIT {} {}\n".format(time.strftime("%Y-%m-%dT%H:%M:%S%z"), message))
        time.sleep(60)

def run_command(benchmark, method, command, log):
    environment = os.environ.copy()
    environment["OPENAI_API_KEY"] = GPT_KEY
    environment["QWEN_API_KEY"] = "local"
    environment["PYTHONUNBUFFERED"] = "1"
    environment["HARNESS_EVENT_STDOUT"] = "1"
    with log.open("a", encoding="utf-8") as handle:
        handle.write("START {} {}\n".format(command, time.strftime("%Y-%m-%dT%H:%M:%S%z")))
        completed = subprocess.run(
            [PYTHON, "-u", str(BENCHMARKS[benchmark]["runner"]), command,
             "--config", str(config_path(benchmark, method))],
            cwd=str(PROJECT_ROOT), env=environment, stdout=handle, stderr=subprocess.STDOUT,
        )
        handle.write("END {} rc={} {}\n".format(
            command, completed.returncode, time.strftime("%Y-%m-%dT%H:%M:%S%z")
        ))
    if completed.returncode:
        raise SystemExit(completed.returncode)

def run_one(benchmark, method):
    root = root_for(benchmark, method)
    root.mkdir(parents=True, exist_ok=True)
    log = root / "table10-codex-pipeline.log"
    if method == "full-rl":
        commands = ["train-rl-full", "evaluate-final", "evaluate-rl-learning-curve"]
    elif method == "correct-sft":
        commands = ["collect-teachers", "train-sft", "evaluate-final", "evaluate-sft-learning-curve"]
    elif method == "self-sft-full-rl":
        run_command(benchmark, method, "collect-self-traces", log)
        wait_for(lambda: teacher_ready(benchmark), "shared GPT teacher train+validation", log)
        commands = ["train-sft", "train-rl-full", "evaluate-final", "evaluate-rl-learning-curve"]
    elif method == "stht-all-failure":
        wait_for(lambda: teacher_ready(benchmark), "shared GPT teacher train+validation", log)
        run_command(benchmark, method, "stht-probe", log)
        commands = ["run-stht-downstream", "evaluate-rl-learning-curve"]
    elif method == "uniform-sft-full-rl":
        wait_for(lambda: teacher_ready(benchmark), "shared GPT teacher train+validation", log)
        wait_for(lambda: (root_for(benchmark, "stht-all-failure") / "artifacts/stht/probe-summary.json").is_file(), "shared STHT probe", log)
        commands = ["run-stht-downstream", "evaluate-rl-learning-curve"]
    elif method == "skillgrad-full-rl":
        commands = ["train-skillgrad", "train-rl-full", "evaluate-final", "evaluate-rl-learning-curve"]
    else:
        wait_for(lambda: trained(root_for(benchmark, "stht-all-failure") / "checkpoints/stht_sft.json"), "STHT SFT checkpoint", log)
        commands = ["train-autosaddler", "evaluate-final", "evaluate-autosaddler-learning-curve"]
    for command in commands:
        run_command(benchmark, method, command, log)

def launch_one(benchmark, method):
    root = root_for(benchmark, method)
    pid_path = root / "table10-codex-pipeline.pid"
    if pid_path.is_file():
        try:
            pid = int(pid_path.read_text().strip())
            os.kill(pid, 0)
            return {"benchmark": benchmark, "method": method, "state": "running", "pid": pid}
        except (OSError, ValueError):
            pass
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "run-one", benchmark, method],
        cwd=str(PROJECT_ROOT), start_new_session=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    root.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(str(process.pid) + "\n", encoding="utf-8")
    return {"benchmark": benchmark, "method": method, "state": "launched", "pid": process.pid}

def status():
    rows = []
    for benchmark in BENCHMARKS:
        for method in METHODS:
            root = root_for(benchmark, method)
            pid_path = root / "table10-codex-pipeline.pid"
            pid = int(pid_path.read_text().strip()) if pid_path.is_file() else None
            alive = False
            if pid:
                try:
                    os.kill(pid, 0)
                    alive = True
                except OSError:
                    pass
            rows.append({"benchmark": benchmark, "method": method, "pid": pid, "alive": alive})
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "launch", "status", "run-one"))
    parser.add_argument("benchmark", nargs="?", choices=tuple(BENCHMARKS))
    parser.add_argument("method", nargs="?", choices=METHODS)
    args = parser.parse_args()
    if args.command != "run-one":
        prepare_configs()
    if args.command == "prepare":
        return
    if args.command == "run-one":
        run_one(args.benchmark, args.method)
        return
    if args.command == "launch":
        benchmarks = (args.benchmark,) if args.benchmark else tuple(BENCHMARKS)
        methods = (args.method,) if args.method else METHODS
        print(json.dumps([
            launch_one(benchmark, method)
            for benchmark in benchmarks for method in methods
        ], indent=2))
        return
    print(json.dumps(status(), indent=2))

if __name__ == "__main__":
    main()
