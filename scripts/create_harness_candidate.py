#!/usr/bin/env python3

import argparse
import json
import re
import shutil
from datetime import date
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_ROOT = PROJECT_ROOT / "harness" / "candidates"
COMPONENTS = ("P", "S", "T", "W", "L")
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def main():
    parser = argparse.ArgumentParser(description="Fork an immutable harness candidate")
    parser.add_argument("parent", type=Path)
    parser.add_argument("candidate_id")
    parser.add_argument("--allow", action="append", choices=COMPONENTS, required=True)
    args = parser.parse_args()

    if not ID_PATTERN.fullmatch(args.candidate_id):
        raise ValueError("candidate_id must match {}".format(ID_PATTERN.pattern))

    parent_root = args.parent.resolve()
    parent_manifest_path = parent_root / "manifest.json"
    parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    destination = CANDIDATES_ROOT / args.candidate_id
    if destination.exists():
        raise FileExistsError("candidate already exists: {}".format(destination))

    shutil.copytree(str(parent_root), str(destination))
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["harnessId"] = args.candidate_id
    manifest["parentId"] = parent_manifest["harnessId"]
    manifest["createdOn"] = date.today().isoformat()
    manifest["status"] = "draft"
    manifest["allowedMutations"] = list(dict.fromkeys(args.allow))
    manifest["notes"] = "Forked from {}. Edit only allowedMutations, then refresh hashes.".format(
        parent_manifest["harnessId"]
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(destination.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
