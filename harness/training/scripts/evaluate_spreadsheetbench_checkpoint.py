#!/usr/bin/env python3

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.training.runners.spreadsheetbench import SpreadsheetExperiment
from experiments.spreadsheet_sft_rl.run_experiment import utc_now, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--training-rollouts", type=int, required=True)
    args = parser.parse_args()

    experiment = SpreadsheetExperiment(args.config)
    candidate = experiment.candidate_root(args.method) / args.candidate_id
    if not candidate.is_dir():
        raise FileNotFoundError("candidate directory does not exist: {}".format(candidate))

    output_root = (
        experiment.output_root
        / "runs"
        / args.method
        / "checkpoint-final-tests"
        / args.candidate_id
    )
    state_path = output_root / "evaluation-state.json"
    output_root.mkdir(parents=True, exist_ok=True)
    state = {
        "schemaVersion": 1,
        "candidateId": args.candidate_id,
        "method": args.method,
        "trainingRollouts": args.training_rollouts,
        "status": "running",
        "startedAt": utc_now(),
        "pid": os.getpid(),
        "config": str(experiment.config_path),
        "outputRoot": str(output_root),
    }
    write_json(state_path, state)

    try:
        results = experiment.run_evaluation_task_set(
            experiment.tasks["test"],
            candidate,
            output_root,
        )
        summary = experiment.summarize_results(results)
        summary.update({
            "candidateId": args.candidate_id,
            "method": args.method,
            "trainingRollouts": args.training_rollouts,
            "completedAt": utc_now(),
        })
        write_json(output_root / "checkpoint-final-test-summary.json", summary)
        state.update({
            "status": "completed",
            "completedAt": summary["completedAt"],
            "summary": str(output_root / "checkpoint-final-test-summary.json"),
        })
        write_json(state_path, state)
    except BaseException as error:
        state.update({
            "status": "failed",
            "failedAt": utc_now(),
            "error": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc()[-20000:],
            },
        })
        write_json(state_path, state)
        raise


if __name__ == "__main__":
    main()
