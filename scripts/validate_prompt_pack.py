#!/usr/bin/env python3

import hashlib
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_ROOT = PROJECT_ROOT / "harness" / "prompts"
PLACEHOLDER = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")
REQUIRED_ITEM = re.compile(r"^  - ([A-Z][A-Z0-9_]*)$", re.MULTILINE)
OUTPUT_SCHEMA = re.compile(r"^output_schema: (.+)$", re.MULTILINE)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_prompt(path):
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        raise ValueError("prompt lacks YAML frontmatter: {}".format(path))

    required = set(REQUIRED_ITEM.findall(text.split("\n---\n", 1)[0]))
    placeholders = set(PLACEHOLDER.findall(text))
    missing = sorted(required - placeholders)
    undeclared = sorted(placeholders - required)
    if missing:
        raise ValueError("required variables are unused in {}: {}".format(path, missing))
    if undeclared:
        raise ValueError("undeclared placeholders in {}: {}".format(path, undeclared))

    schema_match = OUTPUT_SCHEMA.search(text.split("\n---\n", 1)[0])
    if schema_match:
        schema_path = (path.parent / schema_match.group(1)).resolve()
        if not schema_path.is_file():
            raise ValueError("output schema does not exist for {}: {}".format(path, schema_path))
        json.loads(schema_path.read_text(encoding="utf-8"))


def main():
    prompt_paths = sorted(PROMPT_ROOT.glob("*/*.md"))
    schema_paths = sorted((PROMPT_ROOT / "schemas").glob("*.json"))
    if not prompt_paths or not schema_paths:
        raise ValueError("prompt pack is incomplete")

    for path in prompt_paths:
        validate_prompt(path)
    for path in schema_paths:
        json.loads(path.read_text(encoding="utf-8"))

    records = []
    for path in prompt_paths + schema_paths:
        relative = path.relative_to(PROMPT_ROOT).as_posix()
        records.append("{}:{}".format(relative, sha256(path)))
    digest = hashlib.sha256("\n".join(records).encode("utf-8")).hexdigest()
    print("prompt_pack=v1 prompts={} schemas={} digest={}".format(
        len(prompt_paths), len(schema_paths), digest
    ))


if __name__ == "__main__":
    main()
