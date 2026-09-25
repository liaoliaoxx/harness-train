#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.runtime.codex_adapter import run_candidate  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Run a Codex P/S/T/W/L harness candidate")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt")
    prompt_group.add_argument("--prompt-file", type=Path)
    parser.add_argument("--context-json", type=Path)
    parser.add_argument(
        "--codex-binary",
        help="Codex CLI override; defaults to the project-local .runtime/codex-cli installation",
    )
    parser.add_argument("--model")
    parser.add_argument("--output-schema", type=Path)
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--source-codex-home", type=Path)
    parser.add_argument("--persist-session", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        prompt = args.prompt_file.read_text(encoding="utf-8")
    context = {}
    if args.context_json:
        context = json.loads(args.context_json.read_text(encoding="utf-8"))

    result = run_candidate(
        args.candidate,
        args.workspace,
        args.output_dir,
        prompt,
        codex_binary=args.codex_binary,
        model=args.model,
        output_schema=args.output_schema,
        timeout_seconds=args.timeout_seconds,
        ephemeral=not args.persist_session,
        context=context,
        source_codex_home=args.source_codex_home,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] in ("failed", "timed_out"):
        raise SystemExit(result.get("returnCode") or 1)


if __name__ == "__main__":
    main()
