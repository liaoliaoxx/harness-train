#!/usr/bin/env python3

import hashlib
import json
from datetime import date
from pathlib import Path
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = PROJECT_ROOT / "datasets"
REGISTRY_PATH = DATASETS_ROOT / "registry.json"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def git_revision(path: Path) -> str:
    git_head = path / ".git"
    if not git_head.exists():
        return "source-snapshot-without-git-metadata"
    import subprocess

    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        universal_newlines=True,
    ).strip()


def hf_revision(path: Path) -> str:
    pinned_revision = path / ".hf-revision"
    if pinned_revision.exists():
        return pinned_revision.read_text(encoding="utf-8").strip()
    metadata = path / ".cache" / "huggingface" / "download" / ".gitattributes.metadata"
    if not metadata.exists():
        raise FileNotFoundError(f"Hugging Face revision metadata is missing: {metadata}")
    return metadata.read_text(encoding="utf-8").splitlines()[0].strip()


def assert_complete(path: Path) -> None:
    incomplete = list(path.rglob("*.incomplete"))
    if incomplete:
        raise RuntimeError(f"Incomplete Hugging Face downloads under {path}: {incomplete[:5]}")


def summarize_files(paths):
    return {
        relative(path): {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(paths)
    }


def register_evoagentbench() -> dict:
    code_root = DATASETS_ROOT / "EvoAgentBench"
    data_root = DATASETS_ROOT / "EvoAgentBench-data"
    assert_complete(data_root)

    split_path = data_root / "Code Implementation" / "task_split.json"
    split = read_json(split_path)
    return {
        "displayName": "EvoAgentBench (Code Implementation)",
        "format": "official-huggingface-release",
        "codeRoot": relative(code_root),
        "dataRoot": relative(data_root),
        "codeRevision": git_revision(code_root),
        "dataRevision": hf_revision(data_root),
        "license": "Apache-2.0",
        "counts": {"train": len(split["train"]), "test": len(split["test"])},
        "domain": "code_implementation",
        "manifestFiles": summarize_files([split_path]),
        "status": "requires-upstream-benchmark-data",
        "containsPrivateAnswers": True,
        "actorAccess": "Expose only the task prompt and public metadata; never mount dataRoot into the actor workspace.",
    }

def register_alfworld() -> dict:
    code_root = DATASETS_ROOT / "ALFWorld"
    data_root = DATASETS_ROOT / "ALFWorld-data"
    game_root = data_root / "json_2.1.1"
    logic_root = data_root / "logic"
    required_paths = [
        game_root / "train",
        game_root / "valid_train",
        game_root / "valid_seen",
        game_root / "valid_unseen",
        logic_root / "alfred.pddl",
        logic_root / "alfred.twl2",
    ]
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"ALFWorld core data is incomplete: {missing}")

    archives = {
        "json": data_root / "json_2.1.1_json.zip",
        "pddl": data_root / "json_2.1.1_pddl.zip",
        "textworld": data_root / "json_2.1.3_tw-pddl.zip",
    }
    archive_entries = {}
    split_counts = {}
    for name, path in archives.items():
        with ZipFile(str(path)) as archive:
            bad_file = archive.testzip()
            if bad_file:
                raise RuntimeError(f"Corrupt ALFWorld archive entry in {path}: {bad_file}")
            names = archive.namelist()
        archive_entries[name] = len(names)
        if name == "textworld":
            for item in names:
                if not item.endswith("/game.tw-pddl"):
                    continue
                split = item.split("/")[1]
                split_counts[split] = split_counts.get(split, 0) + 1

    detector_candidates = [
        data_root / "detectors" / "mrcnn.pth",
        data_root / "detectors" / "mrcnn_alfred_objects_sep13_004.pth",
    ]
    detector_available = any(path.exists() for path in detector_candidates)
    split_root = DATASETS_ROOT / "splits" / "alfworld"
    split_manifest_path = split_root / "split_manifest.json"
    split_manifest = read_json(split_manifest_path) if split_manifest_path.exists() else None
    return {
        "displayName": "ALFWorld",
        "format": "official-github-release",
        "codeRoot": relative(code_root),
        "dataRoot": relative(data_root),
        "codeRevision": git_revision(code_root),
        "license": "MIT",
        "dataVersions": {"jsonPddl": "2.1.1", "textworldPddl": "2.1.3"},
        "gameCounts": dict(sorted(split_counts.items())),
        "archiveEntries": archive_entries,
        "archiveFiles": summarize_files(archives.values()),
        "logicFiles": summarize_files([logic_root / "alfred.pddl", logic_root / "alfred.twl2"]),
        "textWorldReady": True,
        "visualThorReady": detector_available,
        "lockedSplitRoot": relative(split_root) if split_manifest else None,
        "splitManifest": relative(split_manifest_path) if split_manifest else None,
        "experimentCounts": split_manifest["counts"] if split_manifest else None,
        "status": "textworld-ready" if not detector_available else "ready",
        "notes": "Core text-game data is complete. The Mask R-CNN detector is optional for text-only experiments and required for visual THOR mode.",
    }


def main() -> None:
    registry = read_json(REGISTRY_PATH)
    registry["generatedOn"] = date.today().isoformat()
    imported = registry.get("benchmarks", {})
    registry["benchmarks"] = {
        name: imported[name]
        for name in ("spreadsheetbench", "docvqa")
        if name in imported
    }
    registry["benchmarks"]["evoagentbench"] = register_evoagentbench()
    registry["benchmarks"]["alfworld"] = register_alfworld()
    write_json(REGISTRY_PATH, registry)


if __name__ == "__main__":
    main()
