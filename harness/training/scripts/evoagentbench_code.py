#!/usr/bin/env python3
"""EvoAgentBench Code Implementation evaluation and Table 10 scheduler."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BENCHMARK_ROOT = PROJECT_ROOT / "datasets" / "EvoAgentBench" / "benchmark"
PYTHON = PROJECT_ROOT / ".envs" / "evoagentbench" / "bin" / "python"
SOURCE_CONFIG = BENCHMARK_ROOT / "config.yaml"
OUTPUT_ROOT = Path(
    os.environ.get(
        "EVOAGENTBENCH_OUTPUT_ROOT",
        "outputs/harness-sft-rl-v3-evoagentbench-code",
    )
)
TABLE10_ROOT = OUTPUT_ROOT / "table10"
HARNESSES = ("pi", "codex")
METHODS = (
    "full-rl",
    "correct-sft",
    "self-sft-full-rl",
    "uniform-sft-full-rl",
    "stht-all-failure",
    "skillgrad-full-rl",
    "stht-autosaddler",
)
PROBE_TRIALS = 8
POLL_SECONDS = 60
GPT_KEY = os.environ.get("OPENAI_API_KEY", "")
EXTRA_SITE_PACKAGES = tuple(
    Path(value)
    for value in os.environ.get("EVOAGENTBENCH_EXTRA_SITE_PACKAGES", "").split(os.pathsep)
    if value
)

METHOD_DEPENDENCIES = {
    "full-rl": ("initial", "trainer:full-rl"),
    "correct-sft": ("initial", "teacher", "trainer:sft"),
    "self-sft-full-rl": ("initial", "trainer:self-sft", "trainer:full-rl"),
    "uniform-sft-full-rl": ("initial", "teacher", "trainer:sft", "trainer:full-rl"),
    "stht-all-failure": ("initial", "teacher", "probe", "trainer:stht", "trainer:full-rl"),
    "skillgrad-full-rl": ("initial", "trainer:skillgrad", "trainer:full-rl"),
    "stht-autosaddler": (
        "initial", "teacher", "probe", "checkpoint:stht-sft", "trainer:autosaddler"
    ),
}

TRAINER = PROJECT_ROOT / "harness" / "training" / "runners" / "evoagentbench_code.py"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".{}.tmp".format(os.getpid()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def split_ids(split="train"):
    path = BENCHMARK_ROOT / "data" / "splits" / "code_implementation.json"
    return read_json(path)[split]


def stable_hash(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def training_partition_ids():
    partition_path = TABLE10_ROOT / "shared" / "partition.json"
    if partition_path.is_file():
        value = read_json(partition_path)
        return value["patch_development"] + value["online_selection"] + value["internal_holdout"]
    return sorted(
        split_ids("train"), key=lambda task_id: stable_hash("20260916\0" + task_id)
    )[:120]


def runtime_config_path(harness):
    return TABLE10_ROOT / "configs" / harness / "config.json"


def probe_root(harness):
    return TABLE10_ROOT / "shared" / harness / "probe"


def method_root(harness, method):
    return TABLE10_ROOT / harness / method


def local_codex_binary():
    candidates = (
        PROJECT_ROOT / ".runtime" / "codex-cli" / "node_modules" / "@openai" / "codex" / "bin" / "codex.js",
        PROJECT_ROOT / ".runtime" / "codex-cli" / "node_modules" / ".bin" / "codex",
    )
    return next((path for path in candidates if path.is_file()), candidates[-1])


def runtime_env():
    environment = os.environ.copy()
    configured = [str(path) for path in EXTRA_SITE_PACKAGES if path.is_dir()]
    if environment.get("PYTHONPATH"):
        configured.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(configured)
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    environment["OPENAI_API_KEY"] = GPT_KEY
    return environment


def prepare_configs():
    source = read_json(BENCHMARK_ROOT / "data" / "splits" / "manifest.json")
    plan = {
        "schemaVersion": 1,
        "benchmark": "EvoAgentBench Code Implementation",
        "seed": 20260916,
        "harnesses": list(HARNESSES),
        "methods": list(METHODS),
        "probeTrialsPerTask": PROBE_TRIALS,
        "trainTasks": len(split_ids("train")),
        "testTasks": len(split_ids("test")),
        "splitManifest": source,
        "deduplication": "stable job roots plus official result.json resume",
        "dependencies": METHOD_DEPENDENCIES,
        "implementation": str(TRAINER),
    }
    write_json(TABLE10_ROOT / "plan.json", plan)

    for harness in HARNESSES:
        config_dir = runtime_config_path(harness).parent
        agent_path = config_dir / "agent.json"
        candidate = PROJECT_ROOT / "harness" / "candidates" / f"{harness}-initial-v1"
        if harness == "pi":
            agent = {
                "name": "pi",
                "command": "node",
                "env": {"QWEN_API_KEY": "local"},
                "harness": {
                    "project_root": str(PROJECT_ROOT),
                    "candidate": str(candidate),
                    "node_binary": "node",
                    "provider": "qwen-local",
                    "model": "Qwen3.6-35B-A3B",
                },
            }
        else:
            agent = {
                "name": "codex",
                "command": str(local_codex_binary()),
                "env": {"QWEN_API_KEY": "local"},
                "harness": {
                    "project_root": str(PROJECT_ROOT),
                    "candidate": str(candidate),
                    "command": str(local_codex_binary()),
                    "provider": "qwen_local",
                    "model": "Qwen3.6-35B-A3B",
                    "base_url": "http://127.0.0.1:8000/v1",
                    "api_key_env": "QWEN_API_KEY",
                },
            }
        write_json(agent_path, agent)
        write_json(
            runtime_config_path(harness),
            {
                "agent_configs": {harness: str(agent_path)},
                "agent": harness,
                "domain": {
                    "name": "code_implementation",
                    "config": str(BENCHMARK_ROOT / "src/domains/code_implementation/code_implementation.yaml"),
                },
                "job_dir": str(probe_root(harness).parent),
                "trials": PROBE_TRIALS,
                "parallel": int(os.environ.get("EVOAGENTBENCH_PARALLEL", "4")),
                "max_retries": 2,
                "live": False,
            },
        )


def validate():
    required = [PYTHON, SOURCE_CONFIG, BENCHMARK_ROOT / "LiveCodeBench" / "lcb_runner"]
    required.extend(
        PROJECT_ROOT / "harness" / "candidates" / f"{harness}-initial-v1" / "manifest.json"
        for harness in HARNESSES
    )
    required.append(local_codex_binary())
    missing = [str(path) for path in required if not path.exists()]
    dependency_check = subprocess.run(
        [str(PYTHON), "-c", "import datasets, numpy, pandas, pyarrow, yaml"],
        env=runtime_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if dependency_check.returncode:
        missing.append("Python dependencies: " + dependency_check.stderr.strip().splitlines()[-1])
    if missing:
        raise RuntimeError("missing EvoAgentBench dependencies:\n- " + "\n- ".join(missing))


def result_count(harness, trial=None):
    root = probe_root(harness)
    suffix = f"*__trial_{trial}/result.json" if trial else "*__trial_*/result.json"
    return len(list(root.glob(suffix))) if root.is_dir() else 0


def dependency_state(harness, dependency):
    required_ids = training_partition_ids()
    if dependency == "initial":
        completed = sum(
            (probe_root(harness) / f"{task_id}__trial_1" / "result.json").is_file()
            for task_id in required_ids
        )
        return completed >= len(required_ids), f"Initial cache {completed}/{len(required_ids)}"
    if dependency == "probe":
        probe_ids = training_partition_ids()[:60]
        completed = sum(
            (probe_root(harness) / f"{task_id}__trial_{trial}" / "result.json").is_file()
            for task_id in probe_ids for trial in range(1, PROBE_TRIALS + 1)
        )
        total = len(probe_ids) * PROBE_TRIALS
        return completed >= total, f"Shared Probe {completed}/{total}"
    if dependency == "teacher":
        marker = TABLE10_ROOT / "shared" / "teacher" / "complete.json"
        if marker.is_file():
            summary = read_json(marker)
            return True, "GPT teacher {}/{}".format(
                summary.get("taskCount", 0), len(required_ids)
            )
        return False, f"waiting for {marker}"
    if dependency == "checkpoint:stht-sft":
        marker = method_root(harness, "stht-all-failure") / "checkpoints" / "stht_sft" / "manifest.json"
        return marker.is_file(), f"waiting for {marker}"
    if dependency.startswith("trainer:"):
        return TRAINER.is_file(), f"Code Implementation {dependency} interface ready"
    raise ValueError(dependency)


def pid_alive(path):
    try:
        pid = int(Path(path).read_text().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def launch_process(command, pid_path, log_path):
    existing = pid_alive(pid_path)
    if existing:
        return {"state": "running", "pid": existing, "log": str(log_path)}
    Path(pid_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    handle = Path(log_path).open("a", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=str(PROJECT_ROOT),
        env=runtime_env(),
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    handle.close()
    Path(pid_path).write_text(str(process.pid) + "\n", encoding="utf-8")
    return {"state": "launched", "pid": process.pid, "log": str(log_path)}


def run_probe(harness):
    command = [
        str(PYTHON),
        str(BENCHMARK_ROOT / "src/run.py"),
        "--config", str(runtime_config_path(harness)),
        "--agent", harness,
        "--domain", "code_implementation",
        "--split", "train",
        "--trials", str(PROBE_TRIALS),
        "--parallel", os.environ.get("EVOAGENTBENCH_PARALLEL", "4"),
        "--parallel-trials",
        "--job", "probe",
    ]
    return subprocess.call(command, cwd=str(BENCHMARK_ROOT), env=runtime_env())


def run_method(harness, method):
    root = method_root(harness, method)
    status_path = root / "status.json"
    root.mkdir(parents=True, exist_ok=True)
    dependencies = METHOD_DEPENDENCIES[method]
    while True:
        states = []
        for dependency in dependencies:
            ready, detail = dependency_state(harness, dependency)
            states.append({"dependency": dependency, "ready": ready, "detail": detail})
        pending_runtime = [state for state in states if not state["ready"]]
        state_name = "waiting" if pending_runtime else "running"
        write_json(status_path, {
            "schemaVersion": 1,
            "harness": harness,
            "method": method,
            "seed": 20260916,
            "state": state_name,
            "dependencies": states,
            "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        })
        if not pending_runtime:
            if harness != "pi":
                raise RuntimeError("EvoAgentBench optimizer currently supports only the Pi harness")
            return subprocess.call(
                [str(PYTHON), str(TRAINER), "run", "--method", method],
                cwd=str(PROJECT_ROOT), env=runtime_env(),
            )
        time.sleep(POLL_SECONDS)


def launch(harnesses=HARNESSES, methods=METHODS):
    rows = []
    script = str(Path(__file__).resolve())
    if "pi" in harnesses:
        teacher_root = TABLE10_ROOT / "shared" / "teacher"
        if (teacher_root / "complete.json").is_file():
            teacher = {"state": "complete", "pid": None, "log": str(teacher_root / "teacher.log")}
        else:
            teacher = launch_process(
                [str(PYTHON), str(TRAINER), "collect-teacher"],
                teacher_root / "teacher.pid",
                teacher_root / "teacher.log",
            )
        rows.append({"kind": "shared-teacher", "harness": "pi", **teacher})
    for harness in harnesses:
        root = probe_root(harness)
        if result_count(harness) >= len(split_ids("train")) * PROBE_TRIALS:
            probe = {"state": "complete", "pid": None, "log": str(root / "probe.log")}
        else:
            probe = launch_process(
                [sys.executable, script, "run-probe", harness],
                root / "probe.pid",
                root / "probe.log",
            )
        rows.append({"kind": "shared-probe", "harness": harness, **probe})
        for method in methods:
            root = method_root(harness, method)
            process = launch_process(
                [sys.executable, script, "run-one", harness, method],
                root / "pipeline.pid",
                root / "pipeline.log",
            )
            rows.append({"kind": "method", "harness": harness, "method": method, **process})
    return rows


def status():
    rows = []
    teacher_root = TABLE10_ROOT / "shared" / "teacher"
    teacher_row = {
        "kind": "shared-teacher",
        "harness": "pi",
        "pid": pid_alive(teacher_root / "teacher.pid"),
        "complete": (teacher_root / "complete.json").is_file(),
    }
    if teacher_row["complete"]:
        teacher_row.update(read_json(teacher_root / "complete.json"))
    rows.append(teacher_row)
    for harness in HARNESSES:
        root = probe_root(harness)
        rows.append({
            "kind": "shared-probe",
            "harness": harness,
            "pid": pid_alive(root / "probe.pid"),
            "completed": result_count(harness),
            "total": len(split_ids("train")) * PROBE_TRIALS,
        })
        for method in METHODS:
            root = method_root(harness, method)
            row = {"kind": "method", "harness": harness, "method": method, "pid": pid_alive(root / "pipeline.pid")}
            if (root / "status.json").is_file():
                row.update(read_json(root / "status.json"))
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("validate", "prepare", "launch", "status", "run-probe", "run-one"))
    parser.add_argument("harness", nargs="?", choices=HARNESSES)
    parser.add_argument("method", nargs="?", choices=METHODS)
    args = parser.parse_args()
    if args.command in {"validate", "prepare", "launch"}:
        validate()
        prepare_configs()
    if args.command == "validate":
        print("EvoAgentBench Code Implementation runtime is ready")
    elif args.command == "prepare":
        print(TABLE10_ROOT / "plan.json")
    elif args.command == "launch":
        harnesses = (args.harness,) if args.harness else HARNESSES
        methods = (args.method,) if args.method else METHODS
        print(json.dumps(launch(harnesses, methods), ensure_ascii=False, indent=2))
    elif args.command == "status":
        print(json.dumps(status(), ensure_ascii=False, indent=2))
    elif args.command == "run-probe":
        raise SystemExit(run_probe(args.harness))
    else:
        raise SystemExit(run_method(args.harness, args.method))


if __name__ == "__main__":
    main()
