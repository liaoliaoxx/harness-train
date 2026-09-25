#!/usr/bin/env python3

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODEX_ROOT = Path("outputs/harness-sft-rl-v3-table10-codex")
ALFWORLD_ROOT = Path("outputs/harness-sft-rl-v3-alfworld")
STATUS_PATH = Path("outputs/harness-sft-rl-v3-table10-expansion/status.json")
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

def pid_alive(path):
    try:
        pid = int(Path(path).read_text().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None

def codex_rows():
    rows = []
    for benchmark in ("spreadsheetbench", "docvqa"):
        for method in METHODS:
            root = CODEX_ROOT / benchmark / method
            pid = pid_alive(root / "table10-codex-pipeline.pid")
            rows.append({
                "benchmark": benchmark,
                "harness": "codex",
                "method": method,
                "state": "running" if pid else "stopped",
                "pid": pid,
                "log": str(root / "table10-codex-pipeline.log"),
            })
    return rows

def probe_progress(harness):
    path = ALFWORLD_ROOT / "pipeline/probe" / harness / "summary.json"
    if not path.is_file():
        return 0, 60
    value = read_json(path)
    return int(value.get("completedTasks") or 0), int(value.get("taskCount") or 60)

def alfworld_rows():
    rows = []
    for harness in ("pi", "codex"):
        completed, total = probe_progress(harness)
        for method in METHODS:
            rows.append({
                "benchmark": "alfworld",
                "harness": harness,
                "method": method,
                "state": "shared-prerequisite-running",
                "dependency": "Initial + Shared Probe {}/{}; downstream seven-method trainer pending".format(
                    completed, total
                ),
            })
    return rows

def evoagentbench_rows():
    ready = (PROJECT_ROOT / "datasets/EvoAgentBench/benchmark/LiveCodeBench/lcb_runner").is_dir()
    rows = []
    for harness in ("pi", "codex"):
        for method in METHODS:
            rows.append({
                "benchmark": "evoagentbench-code-implementation",
                "harness": harness,
                "method": method,
                "state": "ready-for-runner" if ready else "blocked",
                "dependency": None if ready else "LiveCodeBench checkout unavailable; GitHub timed out",
            })
    return rows

def main():
    rows = codex_rows() + alfworld_rows() + evoagentbench_rows()
    report = {
        "schemaVersion": 1,
        "requestedJobs": len(rows),
        "methodsPerCombination": len(METHODS),
        "rows": rows,
    }
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
