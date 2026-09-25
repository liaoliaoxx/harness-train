#!/usr/bin/env python3

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.training.runners.alfworld_pipeline import Pipeline, read_json, write_json  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "harness" / "training" / "configs" / "alfworld-v1.json"
PYTHON = Path(sys.executable)
RUNNER = PROJECT_ROOT / "harness" / "training" / "runners" / "alfworld.py"
PIPELINE = PROJECT_ROOT / "harness" / "training" / "runners" / "alfworld_pipeline.py"
OPTIMIZER = PROJECT_ROOT / "harness" / "training" / "runners" / "alfworld_optimizer.py"
GPT_KEY = os.environ.get("OPENAI_API_KEY", "")
METHODS = (
    "full-rl",
    "correct-sft",
    "self-sft-full-rl",
    "uniform-sft-full-rl",
    "stht-all-failure",
    "skillgrad-full-rl",
    "stht-autosaddler",
)
HARNESSES = ("pi", "codex")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def result_complete(path):
    try:
        return bool(read_json(path).get("complete"))
    except (OSError, ValueError):
        return False


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


@dataclass(frozen=True)
class SharedJob:
    name: str
    harness: str
    argv: tuple
    completion: object
    dependencies: tuple = ()


class Table10Scheduler:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.pipeline = Pipeline(self.config_path)
        self.config = self.pipeline.config
        self.run_id = self.pipeline.run_id
        self.root = Path(self.config["outputRoot"])
        self.scheduler_root = self.root / "table10" / "scheduler"
        self.log_root = self.scheduler_root / "logs"
        self.pid_root = self.scheduler_root / "pids"
        self.status_path = self.scheduler_root / "status.json"
        self.tasks = self.pipeline.tasks
        self.jobs = self._shared_jobs()
        self.method_jobs = self._method_jobs()

    def _initial_complete(self, harness):
        return all(result_complete(self.pipeline.initial_result(harness, task)) for task in self.tasks)

    def _probe_complete(self, harness):
        path = self.pipeline.pipeline_root / "probe" / harness / "summary.json"
        if not path.is_file():
            return False
        try:
            summary = read_json(path)
        except (OSError, ValueError):
            return False
        task_ids = {item.get("taskId") for item in summary.get("records") or []}
        return (
            int(summary.get("completedTasks") or 0) == len(self.tasks)
            and task_ids == {task["id"] for task in self.tasks}
        )

    def _teacher_set_complete(self, selector, harness=None, expected=None):
        root = self.pipeline.pipeline_root / "teachers" / "gpt-5.5" / "selectors" / selector
        if harness:
            root /= harness
        path = root / "summary.json"
        if not path.is_file():
            return False
        try:
            summary = read_json(path)
        except (OSError, ValueError):
            return False
        return int(summary.get("taskCount") or 0) == int(expected or len(self.tasks))

    def _self_complete(self, harness):
        path = self.pipeline.pipeline_root / "self" / harness / "summary.json"
        if not path.is_file():
            return False
        try:
            summary = read_json(path)
        except (OSError, ValueError):
            return False
        return int(summary.get("sourceTaskCount") or 0) == len(self.tasks)

    def _shared_jobs(self):
        jobs = []
        for harness in HARNESSES:
            jobs.append(SharedJob(
                "initial-{}".format(harness), harness,
                (str(PYTHON), str(RUNNER), "initial", "--harness", harness,
                 "--seeds", str(self.run_id), "--splits", "patch_development",
                 "--initial-output-root", str(self.pipeline.initial_root), "--concurrency", "2"),
                lambda harness=harness: self._initial_complete(harness),
            ))
            jobs.append(SharedJob(
                "self-{}".format(harness), harness,
                (str(PYTHON), str(Path(__file__).resolve()), "materialize-self",
                 "--config", str(self.config_path), "--harness", harness),
                lambda harness=harness: self._self_complete(harness),
                (lambda harness=harness: self._initial_complete(harness),),
            ))
            jobs.append(SharedJob(
                "probe-{}".format(harness), harness,
                (str(PYTHON), str(PIPELINE), "shared-probe", "--config", str(self.config_path),
                 "--harness", harness),
                lambda harness=harness: self._probe_complete(harness),
                (lambda harness=harness: self._initial_complete(harness),),
            ))
            jobs.append(SharedJob(
                "stht-teacher-{}".format(harness), harness,
                (str(PYTHON), str(PIPELINE), "collect-stht-gpt", "--config", str(self.config_path),
                 "--harness", harness),
                lambda harness=harness: self._teacher_set_complete(
                    "stht-all-failure", harness, self.config["teacherPolicy"]["sthtTaskBudget"]
                ),
                (lambda harness=harness: self._probe_complete(harness),),
            ))
        jobs.append(SharedJob(
            "teacher-correct", "shared",
            (str(PYTHON), str(Path(__file__).resolve()), "collect-correct",
             "--config", str(self.config_path)),
            lambda: self._teacher_set_complete("correct", expected=len(self.tasks)),
        ))
        jobs.append(SharedJob(
            "teacher-uniform", "shared",
            (str(PYTHON), str(PIPELINE), "collect-uniform-gpt", "--config", str(self.config_path)),
            lambda: self._teacher_set_complete(
                "uniform", expected=self.config["teacherPolicy"]["uniformTaskBudget"]
            ),
        ))
        return tuple(jobs)

    def _method_complete(self, harness, method):
        path = self.root / "table10" / "methods" / harness / method / "status.json"
        if not result_complete(path):
            return False
        if method != "stht-autosaddler":
            return True
        marker = (
            self.root / "table10" / "methods" / harness / "stht-all-failure"
            / "checkpoints" / "stht_sft" / "manifest.json"
        )
        if not marker.is_file():
            return False
        try:
            return (
                read_json(path).get("sourceCandidateContentDigest")
                == read_json(marker).get("candidateContentDigest")
            )
        except (OSError, ValueError):
            return False

    def _stht_sft_complete(self, harness):
        path = (
            self.root / "table10" / "methods" / harness / "stht-all-failure"
            / "checkpoints" / "stht_sft" / "manifest.json"
        )
        return path.is_file()

    def _method_dependencies(self, harness, method):
        return {
            "full-rl": (lambda: self._initial_complete(harness),),
            "correct-sft": (
                lambda: self._initial_complete(harness),
                lambda: self._teacher_set_complete("correct"),
            ),
            "self-sft-full-rl": (lambda: self._self_complete(harness),),
            "uniform-sft-full-rl": (
                lambda: self._initial_complete(harness),
                lambda: self._teacher_set_complete(
                    "uniform", expected=self.config["teacherPolicy"]["uniformTaskBudget"]
                ),
            ),
            "stht-all-failure": (
                lambda: self._probe_complete(harness),
                lambda: self._teacher_set_complete(
                    "stht-all-failure", harness, self.config["teacherPolicy"]["sthtTaskBudget"]
                ),
            ),
            "skillgrad-full-rl": (lambda: self._initial_complete(harness),),
            "stht-autosaddler": (
                lambda: self._probe_complete(harness),
                lambda: self._teacher_set_complete(
                    "stht-all-failure", harness, self.config["teacherPolicy"]["sthtTaskBudget"]
                ),
                lambda: self._stht_sft_complete(harness),
            ),
        }[method]

    def _method_jobs(self):
        jobs = []
        for harness in HARNESSES:
            for method in METHODS:
                jobs.append(SharedJob(
                    "method-{}-{}".format(harness, method),
                    harness,
                    (
                        str(PYTHON), str(OPTIMIZER), "run", "--config", str(self.config_path),
                        "--harness", harness, "--method", method,
                    ),
                    lambda harness=harness, method=method: self._method_complete(harness, method),
                    self._method_dependencies(harness, method),
                ))
        return tuple(jobs)

    def _pid_path(self, job):
        return self.pid_root / (job.name + ".json")

    def _running(self, job):
        path = self._pid_path(job)
        if not path.is_file():
            return False
        try:
            record = read_json(path)
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            return False
        if not pid_alive(record.get("pid")):
            path.unlink(missing_ok=True)
            return False
        return True

    def job_status(self, job):
        if job.completion():
            return "complete"
        if self._running(job):
            return "running"
        if all(dependency() for dependency in job.dependencies):
            return "ready"
        return "waiting"

    def launch(self, job):
        self.log_root.mkdir(parents=True, exist_ok=True)
        self.pid_root.mkdir(parents=True, exist_ok=True)
        log_path = self.log_root / (job.name + ".log")
        log = log_path.open("ab", buffering=0)
        environment = os.environ.copy()
        environment["OPENAI_API_KEY"] = GPT_KEY
        environment["PYTHONUNBUFFERED"] = "1"
        process = subprocess.Popen(
            list(job.argv), cwd=str(PROJECT_ROOT), env=environment,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        log.close()
        write_json(self._pid_path(job), {
            "schemaVersion": 1,
            "job": job.name,
            "pid": process.pid,
            "argv": list(job.argv),
            "startedAt": utc_now(),
            "log": str(log_path),
        })
        return process.pid

    def launch_ready(self, harness=None):
        launched = {}
        for job in self.jobs + self.method_jobs:
            if harness and job.harness not in {harness, "shared"}:
                continue
            if self.job_status(job) == "ready":
                launched[job.name] = self.launch(job)
        return launched

    def method_status(self, harness, method):
        job = next(
            item for item in self.method_jobs
            if item.harness == harness and item.name == "method-{}-{}".format(harness, method)
        )
        value = {"status": self.job_status(job)}
        path = self._pid_path(job)
        if path.is_file():
            try:
                value.update(read_json(path))
            except (OSError, ValueError):
                pass
        checkpoint = self.root / "table10" / "methods" / harness / method / "checkpoint.json"
        if checkpoint.is_file():
            try:
                state = read_json(checkpoint)
                value.update({
                    "phaseIndex": state.get("phaseIndex"),
                    "phaseIteration": state.get("phaseIteration"),
                    "currentCandidateId": state.get("currentCandidateId"),
                })
            except (OSError, ValueError):
                pass
        return value

    def snapshot(self):
        shared = {job.name: {"status": self.job_status(job)} for job in self.jobs}
        for job in self.jobs:
            path = self._pid_path(job)
            if path.is_file():
                try:
                    shared[job.name].update(read_json(path))
                except (OSError, ValueError):
                    pass
        methods = {
            harness: {method: self.method_status(harness, method) for method in METHODS}
            for harness in HARNESSES
        }
        snapshot = {
            "schemaVersion": 1,
            "updatedAt": utc_now(),
            "runId": self.run_id,
            "singleSeed": self.run_id,
            "harnesses": list(HARNESSES),
            "methods": list(METHODS),
            "sharedJobs": shared,
            "methodJobs": methods,
        }
        write_json(self.status_path, snapshot)
        return snapshot

    def watch(self, interval, harness=None):
        while True:
            launched = self.launch_ready(harness)
            snapshot = self.snapshot()
            print(json.dumps({"launched": launched, "status": snapshot}, ensure_ascii=False), flush=True)
            statuses = [
                self.job_status(job)
                for job in self.jobs + self.method_jobs
                if not harness or job.harness in {harness, "shared"}
            ]
            if all(status == "complete" for status in statuses):
                return
            time.sleep(interval)

    def materialize_self(self, harness):
        records = []
        for task in self.tasks:
            source = self.pipeline.initial_result(harness, task)
            if not result_complete(source):
                raise RuntimeError("Initial result is incomplete: {}".format(source))
            result = read_json(source)
            if result.get("score", {}).get("success"):
                records.append({
                    "taskId": task["id"],
                    "taskType": task["task_type"],
                    "source": str(source),
                    "candidateId": result.get("harnessId"),
                    "score": result.get("score"),
                })
        summary = {
            "schemaVersion": 1,
            "harness": harness,
            "runId": self.run_id,
            "sourceTaskCount": len(self.tasks),
            "successfulTrajectoryCount": len(records),
            "records": records,
            "completedAt": utc_now(),
        }
        write_json(self.pipeline.pipeline_root / "self" / harness / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    def collect_correct(self):
        result = self.pipeline.collect_teacher_set("correct", self.tasks)
        print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Resumable ALFWorld Table 10 scheduler")
    parser.add_argument(
        "command", choices=("status", "run-ready", "watch", "materialize-self", "collect-correct")
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--harness", choices=HARNESSES)
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    scheduler = Table10Scheduler(args.config)
    if args.command == "status":
        print(json.dumps(scheduler.snapshot(), ensure_ascii=False, indent=2))
    elif args.command == "run-ready":
        print(json.dumps({"launched": scheduler.launch_ready(args.harness), "status": scheduler.snapshot()}, ensure_ascii=False, indent=2))
    elif args.command == "watch":
        scheduler.watch(args.interval, args.harness)
    elif args.command == "materialize-self":
        if not args.harness:
            parser.error("materialize-self requires --harness")
        scheduler.materialize_self(args.harness)
    else:
        scheduler.collect_correct()


if __name__ == "__main__":
    main()
