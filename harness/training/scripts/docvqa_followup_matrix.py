#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNNER = PROJECT_ROOT / "harness" / "training" / "runners" / "docvqa.py"
CONFIG_ROOT = PROJECT_ROOT / "harness" / "training" / "configs"
OUTPUT_ROOT = Path("outputs/harness-sft-rl-v3-docvqa")
PYTHON = sys.executable
GPT_KEY = os.environ.get("OPENAI_API_KEY", "")


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def trained(root, method):
    path = Path(root) / "checkpoints" / (method + ".json")
    return path.is_file() and read_json(path).get("status") == "trained"


def artifact(path):
    return Path(path).is_file()


def eligible_match(target):
    path = OUTPUT_ROOT / "profile-matched" / "artifacts" / "profile-matches.json"
    if not path.is_file():
        return False
    return bool(((read_json(path).get("matches") or {}).get(target) or {}).get("selected"))


def stht_probe_complete():
    path = OUTPUT_ROOT / "stht-all-failure" / "artifacts" / "stht" / "probe" / "summary.json"
    if not path.is_file():
        return False
    summary = read_json(path)
    return int(summary.get("taskCount") or 0) == 107


def session_running(name):
    environment = os.environ.copy()
    environment.pop("TMUX", None)
    return subprocess.run(
        ["tmux", "has-session", "-t", name],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


@dataclass(frozen=True)
class Job:
    name: str
    session: str
    config: str
    command: str
    output_root: Path
    complete: object
    dependencies: tuple
    reused_from: str = ""

    def argv(self):
        return [PYTHON, str(RUNNER), self.command, "--config", str(CONFIG_ROOT / self.config)]


TEACHERS = lambda: (
    artifact(OUTPUT_ROOT / "locked-107-53-374" / "runs" / "shared" / "teacher" / "train" / "summary.json")
    and artifact(OUTPUT_ROOT / "locked-107-53-374" / "runs" / "shared" / "teacher" / "validation" / "summary.json")
)
SELF_TRACES = lambda: artifact(
    OUTPUT_ROOT / "self-traces" / "artifacts" / "self-traces" / "summary.json"
)
CORRECT = lambda: trained(OUTPUT_ROOT / "sft-correct-success-only", "sft_only")
SELF_SFT = lambda: trained(OUTPUT_ROOT / "sft-self-success", "sft_only")
SELF_SFT_RL = lambda: trained(OUTPUT_ROOT / "self-sft-to-full-rl", "rl_full")
UNIFORM_SFT = lambda: trained(OUTPUT_ROOT / "stht-uniform", "uniform_sft")
UNIFORM_RL = lambda: trained(OUTPUT_ROOT / "stht-uniform", "uniform_rl_full")
FULL_RL = lambda: trained(OUTPUT_ROOT / "rl-full", "rl_full")
PROFILE_REPORT = lambda: artifact(OUTPUT_ROOT / "profile-matched" / "artifacts" / "profile-matches.json")


JOBS = [
    Job(
        "table10-teachers", "docvqa_teachers_correct",
        "docvqa-v1.json", "collect-teachers", OUTPUT_ROOT / "locked-107-53-374",
        TEACHERS, (),
    ),
    Job(
        "table10-full-rl", "docvqa_full_rl",
        "docvqa-v1-rl-full.json", "train-rl-full", OUTPUT_ROOT / "rl-full",
        FULL_RL, (),
    ),
    Job(
        "table10-correct-sft", "docvqa_teachers_correct",
        "docvqa-v1-sft-correct-success-only.json", "train-sft", OUTPUT_ROOT / "sft-correct-success-only",
        CORRECT, (TEACHERS,),
    ),
    Job(
        "table10-self-traces", "docvqa_self_traces",
        "docvqa-v1-self-trace-collection.json", "collect-self-traces", OUTPUT_ROOT / "self-traces",
        SELF_TRACES, (),
    ),
    Job(
        "table10-self-sft", "docvqa_self_sft",
        "docvqa-v1-sft-self-success.json", "train-sft", OUTPUT_ROOT / "sft-self-success",
        SELF_SFT, (SELF_TRACES, TEACHERS),
    ),
    Job(
        "table10-self-sft-rl", "docvqa_self_sft_rl",
        "docvqa-v1-self-sft-to-full-rl.json", "train-rl-full", OUTPUT_ROOT / "self-sft-to-full-rl",
        SELF_SFT_RL, (SELF_SFT,),
    ),
    Job(
        "table10-stht-all-failure", "docvqa_stht",
        "docvqa-v1-stht-all-failure.json", "run-stht", OUTPUT_ROOT / "stht-all-failure",
        lambda: trained(OUTPUT_ROOT / "stht-all-failure", "stht_rl_full"), (TEACHERS,),
    ),
    Job(
        "table10-uniform", "docvqa_stht_uniform",
        "docvqa-v1-stht-uniform.json", "run-stht-downstream", OUTPUT_ROOT / "stht-uniform",
        UNIFORM_RL,
        (
            TEACHERS,
            stht_probe_complete,
        ),
    ),
    Job(
        "fig1-correct-curve", "docvqa_fig1_correct_curve",
        "docvqa-v1-sft-correct-success-only.json", "evaluate-sft-learning-curve",
        OUTPUT_ROOT / "sft-correct-success-only",
        lambda: artifact(OUTPUT_ROOT / "sft-correct-success-only" / "runs" / "sft_only" / "learning-curve-summary.json"),
        (CORRECT, TEACHERS), "Table 10 Correct Teacher SFT",
    ),
    Job(
        "fig1-shuffled-train", "docvqa_fig1_shuffled_train",
        "docvqa-v1-sft-shuffled.json", "train-sft", OUTPUT_ROOT / "sft-shuffled",
        lambda: trained(OUTPUT_ROOT / "sft-shuffled", "sft_only"), (TEACHERS,),
    ),
    Job(
        "fig1-shuffled-curve", "docvqa_fig1_shuffled_curve",
        "docvqa-v1-sft-shuffled.json", "evaluate-sft-learning-curve", OUTPUT_ROOT / "sft-shuffled",
        lambda: artifact(OUTPUT_ROOT / "sft-shuffled" / "runs" / "sft_only" / "learning-curve-summary.json"),
        (lambda: trained(OUTPUT_ROOT / "sft-shuffled", "sft_only"), TEACHERS),
    ),
    Job(
        "fig1-corrupted-train", "docvqa_fig1_corrupted_train",
        "docvqa-v1-sft-corrupted.json", "train-sft", OUTPUT_ROOT / "sft-corrupted",
        lambda: trained(OUTPUT_ROOT / "sft-corrupted", "sft_only"), (TEACHERS,),
    ),
    Job(
        "fig1-corrupted-curve", "docvqa_fig1_corrupted_curve",
        "docvqa-v1-sft-corrupted.json", "evaluate-sft-learning-curve", OUTPUT_ROOT / "sft-corrupted",
        lambda: artifact(OUTPUT_ROOT / "sft-corrupted" / "runs" / "sft_only" / "learning-curve-summary.json"),
        (lambda: trained(OUTPUT_ROOT / "sft-corrupted", "sft_only"), TEACHERS),
    ),
    Job(
        "fig1-no-trace-train", "docvqa_fig1_no_trace_train",
        "docvqa-v1-sft-no-trace.json", "train-sft", OUTPUT_ROOT / "sft-no-trace",
        lambda: trained(OUTPUT_ROOT / "sft-no-trace", "sft_only"), (TEACHERS,),
    ),
    Job(
        "fig1-no-trace-curve", "docvqa_fig1_no_trace_curve",
        "docvqa-v1-sft-no-trace.json", "evaluate-sft-learning-curve", OUTPUT_ROOT / "sft-no-trace",
        lambda: artifact(OUTPUT_ROOT / "sft-no-trace" / "runs" / "sft_only" / "learning-curve-summary.json"),
        (lambda: trained(OUTPUT_ROOT / "sft-no-trace", "sft_only"), TEACHERS),
    ),
    Job(
        "table7-profile-match", "docvqa_table7_profile_match",
        "docvqa-v1-profile-matched.json", "profile-match", OUTPUT_ROOT / "profile-matched",
        PROFILE_REPORT, (FULL_RL, SELF_SFT, UNIFORM_SFT),
        "Table 10 Full-RL pool + Self/Uniform SFT endpoints",
    ),
    Job(
        "table7-self-match-rl", "docvqa_table7_self_match_rl",
        "docvqa-v1-profile-matched.json", "train-profile-self-rl", OUTPUT_ROOT / "profile-matched",
        lambda: trained(OUTPUT_ROOT / "profile-matched", "profile_self_rl_full"),
        (lambda: eligible_match("self"),),
    ),
    Job(
        "table7-uniform-match-rl", "docvqa_table7_uniform_match_rl",
        "docvqa-v1-profile-matched.json", "train-profile-uniform-rl", OUTPUT_ROOT / "profile-matched",
        lambda: trained(OUTPUT_ROOT / "profile-matched", "profile_uniform_rl_full"),
        (lambda: eligible_match("uniform"),),
    ),
    Job(
        "table7-self-match-curve", "docvqa_table7_self_match_curve",
        "docvqa-v1-profile-matched.json", "evaluate-profile-self-rl-curve", OUTPUT_ROOT / "profile-matched",
        lambda: artifact(OUTPUT_ROOT / "profile-matched" / "runs" / "profile_self_rl_full" / "reward-learning-curve-summary.json"),
        (lambda: trained(OUTPUT_ROOT / "profile-matched", "profile_self_rl_full"),),
    ),
    Job(
        "table7-uniform-match-curve", "docvqa_table7_uniform_match_curve",
        "docvqa-v1-profile-matched.json", "evaluate-profile-uniform-rl-curve", OUTPUT_ROOT / "profile-matched",
        lambda: artifact(OUTPUT_ROOT / "profile-matched" / "runs" / "profile_uniform_rl_full" / "reward-learning-curve-summary.json"),
        (lambda: trained(OUTPUT_ROOT / "profile-matched", "profile_uniform_rl_full"),),
    ),
    Job(
        "table7-self-sft-curve", "docvqa_table7_self_sft_curve",
        "docvqa-v1-self-sft-to-full-rl.json", "evaluate-rl-learning-curve", OUTPUT_ROOT / "self-sft-to-full-rl",
        lambda: artifact(OUTPUT_ROOT / "self-sft-to-full-rl" / "runs" / "rl_full" / "reward-learning-curve-summary.json"),
        (SELF_SFT_RL,), "Table 10 Self-SFT to Full-RL",
    ),
    Job(
        "table7-uniform-sft-curve", "docvqa_table7_uniform_sft_curve",
        "docvqa-v1-stht-uniform.json", "evaluate-rl-learning-curve", OUTPUT_ROOT / "stht-uniform",
        lambda: artifact(OUTPUT_ROOT / "stht-uniform" / "runs" / "uniform_rl_full" / "reward-learning-curve-summary.json"),
        (UNIFORM_RL,), "Table 10 Uniform SFT to Full-RL",
    ),
    Job(
        "table7-summary", "docvqa_table7_summary",
        "docvqa-v1-profile-matched.json", "summarize-profile-matched", OUTPUT_ROOT / "profile-matched",
        lambda: artifact(OUTPUT_ROOT / "profile-matched" / "artifacts" / "profile-matched-summary.json"),
        (
            lambda: artifact(OUTPUT_ROOT / "profile-matched" / "runs" / "profile_self_rl_full" / "reward-learning-curve-summary.json"),
            lambda: artifact(OUTPUT_ROOT / "profile-matched" / "runs" / "profile_uniform_rl_full" / "reward-learning-curve-summary.json"),
            lambda: artifact(OUTPUT_ROOT / "self-sft-to-full-rl" / "runs" / "rl_full" / "reward-learning-curve-summary.json"),
            lambda: artifact(OUTPUT_ROOT / "stht-uniform" / "runs" / "uniform_rl_full" / "reward-learning-curve-summary.json"),
        ),
    ),
]

TABLE10_JOB_NAMES = {
    "table10-teachers",
    "table10-full-rl",
    "table10-correct-sft",
    "table10-self-traces",
    "table10-self-sft",
    "table10-self-sft-rl",
    "table10-stht-all-failure",
    "table10-uniform",
}


def job_status(job):
    if job.complete():
        return "complete"
    if session_running(job.session):
        return "running"
    if all(check() for check in job.dependencies):
        return "ready"
    return "blocked"


def launch(job):
    job.output_root.mkdir(parents=True, exist_ok=True)
    log_path = job.output_root / (job.name + ".log")
    command = "cd {} && OPENAI_API_KEY={} PYTHONUNBUFFERED=1 HARNESS_EVENT_STDOUT=1 {} >> {} 2>&1".format(
        shlex.quote(str(PROJECT_ROOT)),
        shlex.quote(GPT_KEY),
        " ".join(shlex.quote(value) for value in job.argv()),
        shlex.quote(str(log_path)),
    )
    environment = os.environ.copy()
    environment.pop("TMUX", None)
    subprocess.run(
        ["tmux", "new-session", "-d", "-s", job.session, command],
        check=True,
        env=environment,
    )

def launch_ready(jobs):
    occupied_roots = set()
    launched = []
    for job in jobs:
        if job_status(job) != "ready" or job.output_root in occupied_roots:
            continue
        launch(job)
        occupied_roots.add(job.output_root)
        launched.append(job)
    return launched

def watch_table10():
    jobs = [job for job in JOBS if job.name in TABLE10_JOB_NAMES]
    while True:
        for job in launch_ready(jobs):
            print("launched {} in tmux {}".format(job.name, job.session), flush=True)
        if all(job_status(job) == "complete" for job in jobs):
            print("all DocVQA+Pi Table 10 jobs complete", flush=True)
            return
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["status", "run-ready", "run-table10-ready", "watch-table10"],
        nargs="?",
        default="status",
    )
    args = parser.parse_args()
    if args.command == "watch-table10":
        watch_table10()
        return
    statuses = [(job, job_status(job)) for job in JOBS]
    if args.command in {"run-ready", "run-table10-ready"}:
        jobs = JOBS if args.command == "run-ready" else [
            job for job in JOBS if job.name in TABLE10_JOB_NAMES
        ]
        for job in launch_ready(jobs):
            print("launched {} in tmux {}".format(job.name, job.session))
        statuses = [(job, job_status(job)) for job in JOBS]
    for job, status in statuses:
        reuse = " (reuse: {})".format(job.reused_from) if job.reused_from else ""
        print("{:<9} {:<30}{}".format(status, job.name, reuse))


if __name__ == "__main__":
    main()
