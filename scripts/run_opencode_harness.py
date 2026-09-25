#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.runtime.opencode_adapter import run_candidate  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Run an OpenCode P/S/T/W/L harness candidate")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt")
    prompt_group.add_argument("--prompt-file", type=Path)
    parser.add_argument("--context-json", type=Path)
    parser.add_argument(
        "--opencode-binary",
        help="OpenCode override; defaults to the pinned project-local 1.18.31 binary",
    )
    parser.add_argument("--model")
    parser.add_argument("--provider-base-url")
    parser.add_argument("--provider-api-key-env")
    parser.add_argument("--provider-npm")
    parser.add_argument(
        "--provider-model-id",
        help="Model ID sent to the provider; defaults to the model name after provider/",
    )
    parser.add_argument("--agent")
    parser.add_argument("--variant")
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--source-home", type=Path)
    parser.add_argument("--allow-external-plugins", action="store_true")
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
        opencode_binary=args.opencode_binary,
        model=args.model,
        agent=args.agent,
        variant=args.variant,
        timeout_seconds=args.timeout_seconds,
        context=context,
        source_home=args.source_home,
        pure=False if args.allow_external_plugins else None,
        dry_run=args.dry_run,
        provider_base_url=args.provider_base_url,
        provider_api_key_env=args.provider_api_key_env,
        provider_npm=args.provider_npm,
        provider_model_id=args.provider_model_id,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] in ("failed", "timed_out"):
        raise SystemExit(result.get("returnCode") or 1)


if __name__ == "__main__":
    main()
