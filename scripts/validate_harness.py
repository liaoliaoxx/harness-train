#!/usr/bin/env python3

import argparse
import hashlib
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_ROOT = PROJECT_ROOT / "harness" / "candidates"
COMPONENTS = ("P", "S", "T", "W", "L")
HEX_DIGEST = re.compile(r"^[0-9a-f]{64}$")
VALID_STATUSES = {"draft", "evaluated", "accepted", "rejected", "frozen", "probe_only"}
VALID_BASE_HARNESSES = {"pi", "codex", "opencode"}


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def component_hash(component_root):
    if not component_root.is_dir():
        raise ValueError("component path is not a directory: {}".format(component_root))
    records = []
    for path in sorted(component_root.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlinks are not allowed in harness components: {}".format(path))
        if path.is_file():
            relative_path = path.relative_to(component_root).as_posix()
            records.append(relative_path.encode("utf-8") + b"\0" + path.read_bytes())
    if not records:
        raise ValueError("component directory contains no files: {}".format(component_root))
    return sha256_bytes(b"\0\0".join(records))


def canonical_content_digest(component_hashes):
    payload = json.dumps(component_hashes, sort_keys=True, separators=(",", ":"))
    return sha256_bytes(payload.encode("utf-8"))


def validate_parent_boundary(manifest, hashes, candidate_root, candidates_root):
    parent_id = manifest["parentId"]
    if parent_id is None:
        if manifest["allowedMutations"]:
            raise ValueError("root candidate must not declare allowedMutations")
        return

    candidates_root = candidates_root.resolve()
    parent_root = (candidates_root / parent_id).resolve()
    try:
        parent_root.relative_to(candidates_root)
    except ValueError:
        raise ValueError("unsafe parentId: {}".format(parent_id))
    if parent_root == candidate_root:
        raise ValueError("candidate cannot be its own parent")
    if not parent_root.is_dir():
        raise ValueError("parent candidate does not exist: {}".format(parent_root))

    parent_manifest, parent_hashes, _ = validate(
        parent_root,
        refresh_hashes=False,
        check_parent=False,
        candidates_root=candidates_root,
    )
    if parent_manifest["harnessId"] != parent_id:
        raise ValueError(
            "parent directory {} contains harnessId {}".format(
                parent_id, parent_manifest["harnessId"]
            )
        )
    if manifest["baseHarness"] != parent_manifest["baseHarness"]:
        raise ValueError("child candidate must use the same baseHarness as its parent")

    allowed = set(manifest["allowedMutations"])
    forbidden_changes = [
        component
        for component in COMPONENTS
        if component not in allowed and hashes[component] != parent_hashes[component]
    ]
    if forbidden_changes:
        raise ValueError(
            "candidate changes components outside allowedMutations: {}".format(
                ", ".join(forbidden_changes)
            )
        )


def validate(candidate_root, refresh_hashes=False, check_parent=True, candidates_root=None):
    candidate_root = candidate_root.resolve()
    candidates_root = (candidates_root or CANDIDATES_ROOT).resolve()
    manifest_path = candidate_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    required = {
        "schemaVersion",
        "harnessId",
        "parentId",
        "createdOn",
        "status",
        "baseHarness",
        "allowedMutations",
        "components",
        "componentHashes",
        "contentDigest",
    }
    missing = sorted(required - set(manifest))
    if missing:
        raise ValueError("manifest is missing fields: {}".format(missing))
    if manifest["schemaVersion"] != 1:
        raise ValueError("unsupported schemaVersion: {}".format(manifest["schemaVersion"]))
    if manifest["status"] not in VALID_STATUSES:
        raise ValueError("invalid status: {}".format(manifest["status"]))
    base_harness = manifest["baseHarness"]
    if base_harness.get("name") not in VALID_BASE_HARNESSES:
        raise ValueError("unsupported base harness: {}".format(base_harness.get("name")))
    for field in ("path", "version", "revision"):
        if not isinstance(base_harness.get(field), str) or not base_harness[field]:
            raise ValueError("baseHarness.{} must be a non-empty string".format(field))
    if set(manifest["components"]) != set(COMPONENTS):
        raise ValueError("components must be exactly P, S, T, W, L")
    if not set(manifest["allowedMutations"]).issubset(set(COMPONENTS)):
        raise ValueError("allowedMutations contains an unknown component")
    if len(manifest["allowedMutations"]) != len(set(manifest["allowedMutations"])):
        raise ValueError("allowedMutations contains duplicates")

    hashes = {}
    owned_paths = set()
    for component in COMPONENTS:
        config = manifest["components"][component]
        relative_path = Path(config["path"])
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("unsafe component path for {}: {}".format(component, relative_path))
        component_root = (candidate_root / relative_path).resolve()
        try:
            component_root.relative_to(candidate_root)
        except ValueError:
            raise ValueError("component path escapes candidate root: {}".format(component_root))
        if component_root in owned_paths:
            raise ValueError("multiple components use the same path: {}".format(component_root))
        owned_paths.add(component_root)
        hashes[component] = component_hash(component_root)

    digest = canonical_content_digest(hashes)
    if check_parent:
        validate_parent_boundary(manifest, hashes, candidate_root, candidates_root)

    if refresh_hashes:
        manifest["componentHashes"] = hashes
        manifest["contentDigest"] = digest
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        for component in COMPONENTS:
            recorded = manifest["componentHashes"].get(component)
            if not isinstance(recorded, str) or not HEX_DIGEST.fullmatch(recorded):
                raise ValueError("invalid recorded hash for component {}".format(component))
            if recorded != hashes[component]:
                raise ValueError(
                    "component {} hash mismatch: recorded {}, actual {}".format(
                        component, recorded, hashes[component]
                    )
                )
        if manifest["contentDigest"] != digest:
            raise ValueError(
                "content digest mismatch: recorded {}, actual {}".format(
                    manifest["contentDigest"], digest
                )
            )

    return manifest, hashes, digest


def main():
    parser = argparse.ArgumentParser(description="Validate a P/S/T/W/L harness candidate")
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--refresh-hashes",
        action="store_true",
        help="replace component hashes and contentDigest with current values",
    )
    parser.add_argument(
        "--candidates-root",
        type=Path,
        default=CANDIDATES_ROOT,
        help="root used to resolve parentId (default: harness/candidates)",
    )
    args = parser.parse_args()
    manifest, hashes, digest = validate(
        args.candidate,
        args.refresh_hashes,
        candidates_root=args.candidates_root,
    )
    print("harness={} status={} digest={}".format(manifest["harnessId"], manifest["status"], digest))
    for component in COMPONENTS:
        print("{}={}".format(component, hashes[component]))


if __name__ == "__main__":
    main()
