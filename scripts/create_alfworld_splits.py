#!/usr/bin/env python3

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GAME_ROOT = PROJECT_ROOT / "datasets" / "ALFWorld-data" / "json_2.1.1"
OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "splits" / "alfworld"
SEED = 20260922
EXPECTED_SOURCE_COUNTS = {
    "train": 3553,
    "valid_train": 200,
    "valid_seen": 140,
    "valid_unseen": 134,
}
OUTPUT_FILES = {
    "patch_development": "patch_development.json",
    "online_selection": "online_selection.json",
    "internal_holdout": "internal_holdout.json",
    "final_valid_seen": "final_valid_seen.json",
    "final_valid_unseen": "final_valid_unseen.json",
}
EXPECTED_OUTPUT_COUNTS = {
    "patch_development": 60,
    "online_selection": 40,
    "internal_holdout": 20,
    "final_valid_seen": 140,
    "final_valid_unseen": 134,
}


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(namespace, value):
    payload = "{}|{}|{}".format(SEED, namespace, value).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def discover_records(source_split):
    split_root = GAME_ROOT / source_split
    records = []
    for game_path in sorted(split_root.glob("*/*/game.tw-pddl")):
        trial_root = game_path.parent
        trajectory_path = trial_root / "traj_data.json"
        metadata = read_json(trajectory_path)
        relative_trial = trial_root.relative_to(GAME_ROOT).as_posix()
        scene = metadata.get("scene") or {}
        plan = metadata.get("plan") or {}
        parameters = metadata.get("pddl_params") or {}
        records.append({
            "id": relative_trial,
            "source_split": source_split,
            "task_type": metadata["task_type"],
            "task_id": metadata["task_id"],
            "scenario_id": trial_root.parent.name,
            "trial_id": trial_root.name,
            "floor_plan": scene.get("floor_plan"),
            "oracle_high_level_steps": len(plan.get("high_pddl") or []),
            "object_target": parameters.get("object_target"),
            "parent_target": parameters.get("parent_target"),
            "movable_receptacle_target": parameters.get("mrecep_target"),
            "toggle_target": parameters.get("toggle_target"),
            "object_sliced": bool(parameters.get("object_sliced")),
            "game_path": game_path.relative_to(PROJECT_ROOT).as_posix(),
            "trajectory_path": trajectory_path.relative_to(PROJECT_ROOT).as_posix(),
        })
    expected = EXPECTED_SOURCE_COUNTS[source_split]
    if len(records) != expected:
        raise ValueError(
            "{}: expected {} games, found {}".format(source_split, expected, len(records))
        )
    return records


def proportional_quotas(records, total):
    counts = Counter(record["task_type"] for record in records)
    if total < len(counts):
        raise ValueError("sample size must cover every task type")
    quotas = {task_type: 1 for task_type in counts}
    remaining = total - len(quotas)
    weight_total = sum(counts.values())
    exact = {
        task_type: remaining * count / float(weight_total)
        for task_type, count in counts.items()
    }
    for task_type, value in exact.items():
        quotas[task_type] += int(value)
    unassigned = total - sum(quotas.values())
    ranking = sorted(
        counts,
        key=lambda task_type: (
            -(exact[task_type] - int(exact[task_type])),
            stable_hash("quota", task_type),
        ),
    )
    for task_type in ranking[:unassigned]:
        quotas[task_type] += 1
    return quotas


def choose_representative_trials(records, namespace):
    by_scenario = defaultdict(list)
    for record in records:
        by_scenario[record["scenario_id"]].append(record)
    representatives = []
    for scenario_id, candidates in sorted(by_scenario.items()):
        representatives.append(min(
            candidates,
            key=lambda record: stable_hash(namespace, record["id"]),
        ))
    return representatives


def length_bucket(record):
    steps = record["oracle_high_level_steps"]
    if steps <= 5:
        return "short"
    if steps <= 8:
        return "medium"
    return "long"


def diversity_sample(records, total, namespace, unique_scenarios=True):
    candidates = (
        choose_representative_trials(records, namespace)
        if unique_scenarios
        else list(records)
    )
    quotas = proportional_quotas(candidates, total)
    selected = []
    for task_type in sorted(quotas):
        pool = [record for record in candidates if record["task_type"] == task_type]
        floor_counts = Counter()
        object_counts = Counter()
        length_counts = Counter()
        for _ in range(quotas[task_type]):
            if not pool:
                raise ValueError("not enough {} records for {}".format(task_type, namespace))
            record = min(
                pool,
                key=lambda item: (
                    floor_counts[item["floor_plan"]],
                    object_counts[item["object_target"]],
                    length_counts[length_bucket(item)],
                    stable_hash(namespace, item["id"]),
                ),
            )
            selected.append(record)
            pool.remove(record)
            floor_counts[record["floor_plan"]] += 1
            object_counts[record["object_target"]] += 1
            length_counts[length_bucket(record)] += 1
    return sorted(selected, key=lambda record: record["id"])


def task_type_counts(records):
    return dict(sorted(Counter(record["task_type"] for record in records).items()))


def build_splits():
    train = discover_records("train")
    valid_train = discover_records("valid_train")
    valid_seen = discover_records("valid_seen")
    valid_unseen = discover_records("valid_unseen")

    patch_development = diversity_sample(
        train,
        EXPECTED_OUTPUT_COUNTS["patch_development"],
        "patch-development",
        unique_scenarios=True,
    )
    online_selection = diversity_sample(
        valid_train,
        EXPECTED_OUTPUT_COUNTS["online_selection"],
        "online-selection",
        unique_scenarios=True,
    )
    selection_ids = {record["id"] for record in online_selection}
    holdout_pool = [record for record in valid_train if record["id"] not in selection_ids]
    internal_holdout = diversity_sample(
        holdout_pool,
        EXPECTED_OUTPUT_COUNTS["internal_holdout"],
        "internal-holdout",
        unique_scenarios=True,
    )

    return {
        "patch_development": patch_development,
        "online_selection": online_selection,
        "internal_holdout": internal_holdout,
        "final_valid_seen": sorted(valid_seen, key=lambda record: record["id"]),
        "final_valid_unseen": sorted(valid_unseen, key=lambda record: record["id"]),
    }


def validate_splits(splits):
    for split_name, expected in EXPECTED_OUTPUT_COUNTS.items():
        records = splits[split_name]
        if len(records) != expected:
            raise ValueError(
                "{}: expected {} records, got {}".format(split_name, expected, len(records))
            )
        ids = [record["id"] for record in records]
        if len(ids) != len(set(ids)):
            raise ValueError("{} contains duplicate IDs".format(split_name))
        for record in records:
            for key in ("game_path", "trajectory_path"):
                if not (PROJECT_ROOT / record[key]).is_file():
                    raise ValueError("missing {} for {}".format(key, record["id"]))

    development_ids = {record["id"] for record in splits["patch_development"]}
    selection_ids = {record["id"] for record in splits["online_selection"]}
    holdout_ids = {record["id"] for record in splits["internal_holdout"]}
    if development_ids & selection_ids or development_ids & holdout_ids or selection_ids & holdout_ids:
        raise ValueError("development, selection, and internal holdout must be disjoint")

    development_scenarios = [record["scenario_id"] for record in splits["patch_development"]]
    if len(development_scenarios) != len(set(development_scenarios)):
        raise ValueError("patch-development contains multiple trials from one scenario")

    for split_name, source_split in (
        ("patch_development", "train"),
        ("online_selection", "valid_train"),
        ("internal_holdout", "valid_train"),
        ("final_valid_seen", "valid_seen"),
        ("final_valid_unseen", "valid_unseen"),
    ):
        wrong = [record["id"] for record in splits[split_name] if record["source_split"] != source_split]
        if wrong:
            raise ValueError("{} contains records outside {}".format(split_name, source_split))


def write_splits(splits):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for split_name, filename in OUTPUT_FILES.items():
        write_json(OUTPUT_ROOT / filename, splits[split_name])

    hashes = {
        split_name: sha256_file(OUTPUT_ROOT / filename)
        for split_name, filename in OUTPUT_FILES.items()
    }
    manifest = {
        "schemaVersion": 1,
        "benchmark": "ALFWorld TextWorld",
        "protocol": "harness-training-alfworld-v1",
        "generatedOn": date.today().isoformat(),
        "seed": SEED,
        "sourceRoot": "datasets/ALFWorld-data/json_2.1.1",
        "sourceCounts": EXPECTED_SOURCE_COUNTS,
        "counts": EXPECTED_OUTPUT_COUNTS,
        "files": OUTPUT_FILES,
        "sha256": hashes,
        "taskTypeCounts": {
            split_name: task_type_counts(records)
            for split_name, records in splits.items()
        },
        "rules": [
            "Patch-development contains 60 games sampled from official train.",
            "Patch-development uses at most one trial from each parent scenario directory.",
            "Online selection contains 40 games sampled from official valid_train.",
            "Internal holdout contains 20 additional valid_train games disjoint from online selection.",
            "Sampling is proportional by the six executable ALFWorld TextWorld task types and greedily increases floor-plan, object-target, and oracle-plan-length diversity.",
            "The pick_and_place_with_movable_recep directories are not sampled because this release provides no executable game.tw-pddl files for that task type.",
            "Official valid_seen and valid_unseen are preserved in full and must not be used for training or harness selection.",
            "All methods and ablations must reuse these exact IDs; regenerate only with the same script and seed.",
        ],
    }
    write_json(OUTPUT_ROOT / "split_manifest.json", manifest)


def load_written_splits():
    return {
        split_name: read_json(OUTPUT_ROOT / filename)
        for split_name, filename in OUTPUT_FILES.items()
    }


def main():
    parser = argparse.ArgumentParser(description="Create or validate frozen ALFWorld TextWorld splits")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if args.validate_only:
        splits = load_written_splits()
    else:
        splits = build_splits()
        validate_splits(splits)
        write_splits(splits)
        splits = load_written_splits()

    validate_splits(splits)
    summary = ", ".join(
        "{}={}".format(name, len(records)) for name, records in splits.items()
    )
    print("ALFWorld split valid: {}".format(summary))


if __name__ == "__main__":
    main()
