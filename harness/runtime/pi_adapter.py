#!/usr/bin/env python3

import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.materialize_harness import materialize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PI_CLI = PROJECT_ROOT / "pi" / "packages" / "coding-agent" / "dist" / "bundle" / "cli.js"
DEFAULT_WORKSPACE_GUARD = PROJECT_ROOT / "harness" / "runtime" / "extensions" / "workspace-guard.ts"
DEFAULT_MODEL_CONFIG = PROJECT_ROOT / "harness" / "training" / "configs" / "pi-models.json"
DEFAULT_SETTINGS_CONFIG = PROJECT_ROOT / "harness" / "training" / "configs" / "pi-settings.json"


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def summarize_events(path):
    summary = {
        "eventCount": 0,
        "eventTypes": {},
        "usage": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "cost": 0.0},
        "finalText": "",
    }
    if not Path(path).is_file():
        return summary
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        summary["eventCount"] += 1
        event_type = event.get("type", "unknown")
        summary["eventTypes"][event_type] = summary["eventTypes"].get(event_type, 0) + 1
        if event_type != "message_end":
            continue
        message = event.get("message") or {}
        if message.get("role") == "assistant":
            summary["finalText"] = "\n".join(
                item.get("text", "")
                for item in message.get("content") or []
                if item.get("type") == "text"
            )
        usage = message.get("usage") or {}
        for key in ("input", "output", "cacheRead", "cacheWrite"):
            summary["usage"][key] += int(usage.get(key) or 0)
        cost = usage.get("cost") or {}
        if isinstance(cost, dict):
            summary["usage"]["cost"] += float(cost.get("total") or 0.0)
    return summary


def prepare_runtime(
    candidate,
    output_dir,
    model_config=DEFAULT_MODEL_CONFIG,
    settings_config=DEFAULT_SETTINGS_CONFIG,
):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate = Path(candidate).resolve()
    plan = materialize(candidate, candidates_root=candidate.parent)
    if plan["baseHarness"]["name"] != "pi":
        raise ValueError("candidate {} is not based on Pi".format(candidate))

    agent_dir = output_dir / "pi-agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_config, agent_dir / "models.json")
    settings = read_json(settings_config)
    harness = plan.get("agentHarness") or {}
    retry = harness.get("retry") or {}
    settings["retry"] = {
        key: value
        for key, value in retry.items()
        if key in ("enabled", "maxRetries", "baseDelayMs", "maxAgentDelayMs")
        and value != "inherit-pi-default"
    }
    for key in ("steeringMode", "followUpMode"):
        if harness.get(key):
            settings[key] = harness[key]
    write_json(agent_dir / "settings.json", settings)

    max_turns = int((plan.get("runner") or {}).get("maxTurns") or 30)
    loop_guard = output_dir / "loop-guard.ts"
    loop_guard.write_text(
        'export default function (pi: any) {\n'
        '  pi.on("turn_start", (event, ctx) => { if (event.turnIndex >= %d) ctx.abort(); });\n'
        '}\n' % max_turns,
        encoding="utf-8",
    )
    return plan, agent_dir, loop_guard


def materialize_workspace_skills(skill_paths, workspace):
    destination_root = Path(workspace) / ".harness-runtime" / "skills"
    materialized = []
    for index, source_value in enumerate(skill_paths):
        source = Path(source_value).resolve()
        destination = destination_root / "{:02d}-{}".format(index, source.parent.name) / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        materialized.append(destination)
    return materialized


def run_candidate(
    candidate,
    workspace,
    output_dir,
    prompt,
    node_binary="node",
    pi_cli=DEFAULT_PI_CLI,
    provider="qwen-local",
    model="Qwen3.6-35B-A3B",
    timeout_seconds=1800,
    workspace_guard=DEFAULT_WORKSPACE_GUARD,
    model_config=DEFAULT_MODEL_CONFIG,
    settings_config=DEFAULT_SETTINGS_CONFIG,
    dry_run=False,
):
    workspace = Path(workspace).resolve()
    if not workspace.is_dir():
        raise ValueError("workspace is not a directory: {}".format(workspace))
    output_dir = Path(output_dir).resolve()
    plan, agent_dir, loop_guard = prepare_runtime(
        candidate,
        output_dir,
        model_config=model_config,
        settings_config=settings_config,
    )
    runtime = plan["codingAgentSession"]
    resources = runtime.get("resourceLoader") or {}
    tools = runtime.get("tools") or ["read", "bash"]
    allowed_tools = {"read", "bash", "edit", "write", "grep", "find", "ls"}
    unsupported = sorted(set(tools) - allowed_tools)
    if unsupported:
        raise ValueError("candidate requested unsupported Pi tools: {}".format(unsupported))

    command = [
        str(node_binary),
        str(pi_cli),
        "--mode",
        "json",
        "--provider",
        provider,
        "--model",
        model,
        "--thinking",
        "off",
        "--tools",
        ",".join(tools),
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--no-session",
        "--approve",
        "--extension",
        str(workspace_guard),
        "--extension",
        str(loop_guard),
    ]
    for extension in resources.get("additionalExtensionPaths") or []:
        command.extend(["--extension", str(extension)])
    for skill in materialize_workspace_skills(resources.get("additionalSkillPaths") or [], workspace):
        command.extend(["--skill", str(skill)])
    if resources.get("systemPrompt"):
        command.extend(["--system-prompt", str(resources["systemPrompt"])])
    append_prompt = resources.get("appendSystemPrompt") or []
    if append_prompt:
        command.extend(["--append-system-prompt", "\n\n".join(map(str, append_prompt))])
    command.append(prompt)

    prompt_path = output_dir / "prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    write_json(
        output_dir / "command.json",
        {"argv": command[:-1] + ["<stored in prompt.txt>"], "promptSha256": sha256_file(prompt_path)},
    )
    if dry_run:
        result = {"schemaVersion": 1, "status": "prepared", "command": command[:-1] + ["<prompt>"]}
        write_json(output_dir / "execution.json", result)
        return result

    environment = os.environ.copy()
    environment["PI_CODING_AGENT_DIR"] = str(agent_dir)
    node_parent = str(Path(node_binary).resolve().parent) if Path(node_binary).is_file() else ""
    environment["PATH"] = ":".join(
        part for part in ("/opt/conda/bin", node_parent, environment.get("PATH", "")) if part
    )
    events_path = output_dir / "events.jsonl"
    stderr_path = output_dir / "stderr.log"
    started_at = utc_now()
    started_monotonic = time.monotonic()
    timed_out = False
    with events_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        try:
            completed = subprocess.run(
                command,
                cwd=str(workspace),
                env=environment,
                stdout=stdout,
                stderr=stderr,
                timeout=timeout_seconds,
            )
            return_code = completed.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            return_code = 124

    events = summarize_events(events_path)
    (output_dir / "last-message.txt").write_text(events["finalText"], encoding="utf-8")
    result = {
        "schemaVersion": 1,
        "status": "timed_out" if timed_out else ("completed" if return_code == 0 else "failed"),
        "startedAt": started_at,
        "completedAt": utc_now(),
        "elapsedSeconds": round(time.monotonic() - started_monotonic, 3),
        "returnCode": return_code,
        "timedOut": timed_out,
        "harnessId": plan["harnessId"],
        "contentDigest": plan["contentDigest"],
        "events": events,
        "lastMessagePath": str(output_dir / "last-message.txt"),
        "stdoutPath": str(events_path),
        "stderrPath": str(stderr_path),
    }
    write_json(output_dir / "execution.json", result)
    return result
