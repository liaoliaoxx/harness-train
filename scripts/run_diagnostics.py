#!/usr/bin/env python3
"""Training diagnostics."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.training.diagnostics import crossfit, replay, pairing_configs, scan
from harness.training.online_runtime import CONFIG, dump, frozen_splits, load


def validation_series(directory):
    points = []
    for item in load(directory / "curve.json"):
        scores = load(directory / "validation" / f"rl-{item['round']:03d}" / "scores.json")
        points.append(dict(rollouts=item["rollouts"],
                           scores={k: row["success"] for k, row in scores.items()}))
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    pair = sub.add_parser("pairing")
    pair.add_argument("strata", type=Path)
    pair.add_argument("--output", type=Path, required=True)
    pair.add_argument("--seed", type=int, default=42)
    control = sub.add_parser("replay")
    control.add_argument("pools", type=Path)
    control.add_argument("--weight", type=float, required=True)
    match = sub.add_parser("match")
    match.add_argument("teacher", type=Path)
    match.add_argument("warmups", type=Path, nargs="+")
    match.add_argument("--seed", type=int, default=42)
    group = sub.add_parser("scan")
    group.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "pairing":
        cfg = load(CONFIG / "online.json")
        ids, _ = frozen_splits(cfg, "spreadsheetbench")
        configs = pairing_configs(cfg, ids["train"], load(args.strata), args.seed)
        for name, item in configs.items():
            dump(args.output / (name + ".json"), item)
        result = list(configs)
    elif args.action == "replay":
        result = replay(load(args.pools), args.weight)
    elif args.action == "match":
        result = crossfit(validation_series(args.teacher),
                          {str(p): validation_series(p) for p in args.warmups}, args.seed)
    else:
        result = {str(p): scan(load(p / "rl-history.json")) for p in args.runs}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
