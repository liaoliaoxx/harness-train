#!/usr/bin/env python3

import argparse
import re
from pathlib import Path


FORBIDDEN_PATTERNS = {
    "private user path": re.compile(r"(?:/home/caojingxiu\.1|/media/cfs/(?:ai-jingyan-train/)?caojingxiu\.1)"),
    "internal hostname": re.compile(r"(?:coding\.jd\.com|\.jd\.local|mirrors\.jd\.com)"),
    "private service IP": re.compile(r"\b6\.5\.173\.218\b"),
    "probable API token": re.compile(
        r"(?:\bsk-[A-Za-z0-9_-]{12,}\b|(?:api[_-]?key|token|secret)\s*=\s*[\"'][A-Za-z0-9_-]{16,}[\"'])",
        re.IGNORECASE,
    ),
}

SKIP_PARTS = {".git", "node_modules", "__pycache__"}
SKIP_NAMES = {"audit_public_release.py"}
SKIP_TOP_LEVEL = {"pi"}
TEXT_SUFFIXES = {
    "", ".cfg", ".conf", ".html", ".json", ".jsonl", ".md", ".py",
    ".sh", ".toml", ".ts", ".txt", ".yaml", ".yml",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit a public release for private paths and secrets")
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    findings = []
    for path in sorted(args.root.rglob("*")):
        if (
            not path.is_file()
            or path.name in SKIP_NAMES
            or path.relative_to(args.root).parts[0] in SKIP_TOP_LEVEL
            or any(part in SKIP_PARTS for part in path.parts)
        ):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line_number, line in enumerate(text.splitlines(), 1):
            for label, pattern in FORBIDDEN_PATTERNS.items():
                if pattern.search(line):
                    findings.append((path.relative_to(args.root), line_number, label))

    for path, line_number, label in findings:
        print(f"{path}:{line_number}: {label}")
    if findings:
        print(f"Found {len(findings)} release-blocking item(s).")
        return 1
    print("Public-release audit passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
