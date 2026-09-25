#!/usr/bin/env python3

import argparse
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path


BENCHMARKS = {
    "docvqa": {
        "display_name": "DocVQA",
        "split_directory": "docvqa_id_split",
        "source": "lmms-lab/DocVQA",
        "notes": "SkillOpt split over a 10% subset of the official validation split.",
    },
    "spreadsheetbench": {
        "display_name": "SpreadsheetBench",
        "split_directory": "spreadsheetbench_id_split",
        "source": "KAKA22/SpreadsheetBench",
        "notes": "SkillOpt split over SpreadsheetBench Verified 400.",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize_public_records(public_root: Path, source_benchmark_root: Path) -> None:
    source_assets_root = source_benchmark_root / "assets"
    for split_path in sorted(public_root.glob("*.jsonl")):
        normalized_lines = []
        for line_number, line in enumerate(split_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            for asset in record.get("assets", []):
                source_path = Path(asset["sourcePath"])
                try:
                    relative_path = source_path.relative_to(source_assets_root)
                except ValueError as error:
                    raise ValueError(
                        f"Unexpected asset path in {split_path}:{line_number}: {source_path}"
                    ) from error
                asset["sourcePath"] = (Path("..") / "assets" / relative_path).as_posix()
            normalized_lines.append(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
        split_path.write_text("\n".join(normalized_lines) + "\n", encoding="utf-8")


def normalize_evaluator_paths(value, source_private_root: Path):
    if isinstance(value, list):
        return [normalize_evaluator_paths(item, source_private_root) for item in value]
    if not isinstance(value, dict):
        return value

    normalized = {}
    for key, item in value.items():
        if key.endswith("Path") and isinstance(item, str) and Path(item).is_absolute():
            source_path = Path(item)
            try:
                relative_path = source_path.relative_to(source_private_root)
            except ValueError:
                normalized[key] = item
            else:
                normalized[key] = relative_path.as_posix()
        else:
            normalized[key] = normalize_evaluator_paths(item, source_private_root)
    return normalized


def count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def copy_benchmark(source_data_root: Path, destination_root: Path, benchmark: str, config: dict, force: bool) -> dict:
    source_benchmark_root = source_data_root / "prepared" / benchmark
    prepared_root = destination_root / "prepared" / benchmark
    evaluator_root = destination_root / "evaluators" / benchmark
    split_root = destination_root / "splits" / benchmark

    existing_paths = [path for path in (prepared_root, evaluator_root, split_root) if path.exists()]
    if existing_paths and not force:
        raise FileExistsError(f"Destination already exists for {benchmark}; rerun with --force to replace it")
    for path in existing_paths:
        shutil.rmtree(path)

    prepared_root.mkdir(parents=True)
    shutil.copytree(source_benchmark_root / "public", prepared_root / "public")
    if (source_benchmark_root / "assets").exists():
        shutil.copytree(source_benchmark_root / "assets", prepared_root / "assets")
    shutil.copy2(source_benchmark_root / "split-manifests.json", prepared_root / "split-manifests.json")

    shutil.copytree(source_benchmark_root / "private", evaluator_root)
    shutil.copytree(source_data_root / "skillopt" / config["split_directory"], split_root)

    normalize_public_records(prepared_root / "public", source_benchmark_root)
    evaluator_cases_path = evaluator_root / "evaluator-cases.json"
    evaluator_cases = normalize_evaluator_paths(read_json(evaluator_cases_path), source_benchmark_root / "private")
    write_json(evaluator_cases_path, evaluator_cases)

    evaluator_root.chmod(0o700)
    for directory in evaluator_root.rglob("*"):
        directory.chmod(0o700 if directory.is_dir() else 0o600)

    split_counts = {
        split: count_jsonl(prepared_root / "public" / f"{split}.jsonl")
        for split in ("train", "validation", "test")
    }
    return {
        "displayName": config["display_name"],
        "source": config["source"],
        "preparedRoot": prepared_root.relative_to(destination_root.parent).as_posix(),
        "publicRoot": (prepared_root / "public").relative_to(destination_root.parent).as_posix(),
        "evaluatorRoot": evaluator_root.relative_to(destination_root.parent).as_posix(),
        "evaluatorCases": evaluator_cases_path.relative_to(destination_root.parent).as_posix(),
        "splitManifest": (prepared_root / "split-manifests.json").relative_to(destination_root.parent).as_posix(),
        "lockedSplitRoot": split_root.relative_to(destination_root.parent).as_posix(),
        "counts": split_counts,
        "hashes": {
            "train": sha256_file(prepared_root / "public" / "train.jsonl"),
            "validation": sha256_file(prepared_root / "public" / "validation.jsonl"),
            "test": sha256_file(prepared_root / "public" / "test.jsonl"),
            "evaluatorCases": sha256_file(evaluator_cases_path),
            "splitManifest": sha256_file(prepared_root / "split-manifests.json"),
        },
        "notes": config["notes"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets" / "BHEX" / "data",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source_data_root = args.source.resolve()
    destination_root = args.destination.resolve()
    registry_path = destination_root / "registry.json"
    existing_benchmarks = {}
    if registry_path.exists():
        existing_registry = read_json(registry_path)
        existing_benchmarks = {
            name: value
            for name, value in existing_registry.get("benchmarks", {}).items()
            if name in {"evoagentbench", "alfworld"}
        }
    registry = {
        "schemaVersion": 1,
        "generatedOn": date.today().isoformat(),
        "pathPolicy": {
            "publicAssetPaths": "Relative to each benchmark publicRoot.",
            "evaluatorAssetPaths": "Relative to each benchmark evaluatorRoot.",
            "privateData": "Evaluator roots must never be mounted into agent workspaces.",
        },
        "benchmarks": existing_benchmarks,
    }

    for benchmark, config in BENCHMARKS.items():
        registry["benchmarks"][benchmark] = copy_benchmark(
            source_data_root, destination_root, benchmark, config, args.force
        )

    write_json(registry_path, registry)


if __name__ == "__main__":
    main()
