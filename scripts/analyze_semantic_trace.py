#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from harness.semantic_actions import (  # noqa: E402
    alfworld_plan_actions,
    benchmark_ontology,
    pi_trace_actions,
    semantic_distance_report,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", choices=("pi", "alfworld"), required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--benchmark")
    parser.add_argument("--domain")
    parser.add_argument("--reference")
    return parser.parse_args()


def load_actions(args, path):
    if args.format == "pi":
        if not args.benchmark:
            raise ValueError("--benchmark is required for Pi traces")
        return pi_trace_actions(path, args.benchmark, args.domain)
    return alfworld_plan_actions(path)


def main():
    args = parse_args()
    benchmark = args.benchmark or args.format
    policy = benchmark_ontology(benchmark, args.domain)
    actions = load_actions(args, args.input)
    result = {"policy": policy, "actions": actions}
    if args.reference:
        reference = load_actions(args, args.reference)
        result["referenceActions"] = reference
        if policy["metric"] == "not_applicable":
            result["distance"] = {
                "status": "not_applicable",
                "reason": policy.get("reason"),
            }
        else:
            result["distance"] = {
                "status": "ok",
                "metric": policy["metric"],
                **semantic_distance_report(actions, reference),
            }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
