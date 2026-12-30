#!/usr/bin/env python3
"""Online harness training."""
import argparse
import fcntl
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.training.online import METHODS, OnlineTraining
from harness.training.online_runtime import (CONFIG, ROOT, OnlineBackend, dump, fingerprint,
                                            frozen_splits, load, models)


def describe(cfg, name):
    benchmark, harness, family = cfg["settings"][name]
    count, val, test = cfg["counts"][benchmark]
    plan = dict(setting=name, benchmark=benchmark, harness=harness, family=family,
                models={role: spec["model"] for role, spec in models(cfg, family).items()},
                train=count, d1=(count+1)//2, d2=count//2, validation=val, test=test,
                rounds=cfg["rounds"], groupSize=cfg["groupSize"],
                candidateRollouts=cfg["rounds"]*cfg["groupSize"], cap=cfg["cap"])
    try:
        splits, _ = frozen_splits(cfg, benchmark)
        plan["splitDigest"] = fingerprint(splits)
    except FileNotFoundError as error:
        plan["splitUnavailable"] = Path(error.filename).name
    return plan


def aggregate(directory, seeds, method):
    runs = []
    for seed in seeds:
        root = directory / str(seed) / method
        summary = load(root / "summary.json")
        scores = load(root / "test/final/scores.json")
        if (summary["seed"], summary["method"]) != (seed, method):
            raise ValueError("summary does not match run")
        if len(scores) != summary["testCount"] or not scores:
            raise ValueError("incomplete test records")
        if any(r["success"] not in (0, 1) for r in scores.values()):
            raise ValueError("test outcomes must be binary")
        successes = sum(r["success"] for r in scores.values())
        if summary["testSuccess"] != successes/len(scores):
            raise ValueError("test scores disagree with summary")
        if runs and set(scores) != test_ids:
            raise ValueError("seeds use different test tasks")
        test_ids = set(scores)
        runs.append(dict(seed=seed, successes=successes, count=len(scores),
                         percent=100*successes/len(scores), auc=summary.get("auc"),
                         tq=summary.get("tq"), usage=summary["trainingUsage"]))
    values = [r["percent"] for r in runs]
    sd = statistics.stdev(values)
    return dict(method=method, perSeed=runs, meanPercent=statistics.mean(values),
                sampleSdPP=sd, semPP=sd/len(values)**0.5)


def execute(cfg, args, directory):
    bench, harness, family = cfg["settings"][args.setting]
    roles = models(cfg, family)
    ids, tasks = frozen_splits(cfg, bench)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY before executing live training")
    os.environ.setdefault("QWEN_API_KEY", "local")
    seeds = [args.seed] if args.seed is not None else cfg["seeds"]
    for seed in seeds:
        group = directory / str(seed)
        group.mkdir(parents=True, exist_ok=True)
        with (group / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stamp = dict(config=cfg, setting=args.setting, seed=seed, models=roles,
                         threshold=args.threshold, splitDigest=fingerprint(ids),
                         initialDigest=load(ROOT / "harness/candidates" / (harness+"-initial-v1")
                                            / "manifest.json")["contentDigest"])
            manifest = group / "protocol.json"
            if manifest.exists() and load(manifest) != stamp:
                raise ValueError("run configuration changed, use a fresh --output")
            dump(manifest, stamp)
            for method in args.methods:
                root = group / method
                summary = root / "summary.json"
                if not summary.exists():
                    backend = OnlineBackend(root, bench, harness, roles, ids, tasks, cfg)
                    OnlineTraining(backend, cfg, ids, method, seed, args.threshold).run()
                print(json.dumps(dict(setting=args.setting, **load(summary)), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "summarize"))
    parser.add_argument("--config", type=Path, default=CONFIG / "online.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/online")
    parser.add_argument("--setting")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["stht"])
    parser.add_argument("--seed", type=int, help="run one seed instead of the configured three")
    parser.add_argument("--threshold", type=float, help="fixed pre-training validation q (otherwise null)")
    args = parser.parse_args()
    cfg = load(args.config)
    if args.setting is not None and args.setting not in cfg["settings"]:
        parser.error("unknown setting, see plan")
    if args.command == "plan":
        names = [args.setting] if args.setting else cfg["settings"]
        print(json.dumps([describe(cfg, x) for x in names], indent=2))
        return
    if not args.setting:
        parser.error("--setting is required")
    if len(set(cfg["seeds"])) != len(cfg["seeds"]) or len(cfg["seeds"]) < 2:
        parser.error("use two or more distinct seeds in the configuration")
    if "trainingPairs" in cfg and (args.setting != "sheet-pi" or args.methods != ["teacher-sft"]):
        parser.error("Pairing configs require --setting sheet-pi --methods teacher-sft")
    directory = args.output.resolve() / args.setting
    if args.command == "summarize":
        for method in args.methods:
            print(json.dumps(aggregate(directory, cfg["seeds"], method), indent=2))
    else:
        execute(cfg, args, directory)


if __name__ == "__main__":
    main()
