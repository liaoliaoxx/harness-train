#!/usr/bin/env python3

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from scripts.materialize_harness import materialize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CODEX_RUNTIME_ROOT = PROJECT_ROOT / ".runtime" / "codex-workers"
DEFAULT_CODEX_BINARY = PROJECT_ROOT / ".runtime" / "codex-cli" / "node_modules" / ".bin" / "codex"


HOOK_NAMES = {
    "sessionStart": "SessionStart",
    "sessionEnd": "SessionEnd",
    "userPromptSubmit": "UserPromptSubmit",
    "preToolUse": "PreToolUse",
    "permissionRequest": "PermissionRequest",
    "postToolUse": "PostToolUse",
    "preCompact": "PreCompact",
    "postCompact": "PostCompact",
    "subagentStart": "SubagentStart",
    "subagentStop": "SubagentStop",
    "stop": "Stop",
    "interrupt": "Interrupt",
}

ALLOWED_CONFIG_ROOTS = {
    "agents",
    "approval_policy",
    "approvals_reviewer",
    "compact_prompt",
    "developer_instructions",
    "features",
    "include_apps_instructions",
    "include_collaboration_mode_instructions",
    "include_permissions_instructions",
    "mcp_servers",
    "model_auto_compact_token_limit",
    "model_auto_compact_token_limit_scope",
    "model_instructions_file",
    "project_doc_fallback_filenames",
    "project_doc_max_bytes",
    "sandbox_mode",
    "sandbox_workspace_write",
    "skills",
    "tool_output_token_limit",
    "tool_suggest",
    "tools",
    "web_search",
}


def utc_now():
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def toml_literal(value):
    if value is None:
        raise ValueError("TOML overrides cannot contain null")
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[{}]".format(", ".join(toml_literal(item) for item in value))
    if isinstance(value, dict):
        entries = []
        for key in sorted(value):
            entries.append("{} = {}".format(toml_key(key), toml_literal(value[key])))
        return "{{{}}}".format(", ".join(entries))
    raise TypeError("unsupported TOML value: {}".format(type(value).__name__))


def toml_key(value):
    text = str(value)
    if text.replace("_", "").replace("-", "").isalnum():
        return text
    return json.dumps(text, ensure_ascii=False)


def add_override(overrides, key, value):
    root = key.split(".", 1)[0]
    if root not in ALLOWED_CONFIG_ROOTS:
        raise ValueError("unsupported Codex config override root: {}".format(root))
    overrides[key] = value


def add_config_overrides(overrides, values, label):
    if values is None:
        return
    if not isinstance(values, dict):
        raise ValueError("{} configOverrides must be an object".format(label))
    for key, value in values.items():
        if not isinstance(key, str) or not key:
            raise ValueError("{} configOverrides keys must be non-empty strings".format(label))
        add_override(overrides, key, value)


def render_developer_instructions(prompt, context):
    sections = []
    append_prompt = prompt.get("appendSystemPrompt")
    if append_prompt:
        sections.append(str(append_prompt))
    guidelines = prompt.get("promptGuidelines") or []
    if guidelines:
        sections.append("# Harness Guidelines\n\n" + "\n".join("- " + str(item) for item in guidelines))
    templates = prompt.get("contextTemplates") or []
    for template in templates:
        if isinstance(template, str):
            sections.append(template.format(**context))
        elif isinstance(template, dict):
            body = template.get("template") or template.get("content")
            if body:
                sections.append(str(body).format(**context))
        else:
            raise ValueError("P.contextTemplates entries must be strings or objects")
    return "\n\n".join(section.strip() for section in sections if section.strip())


def normalize_hooks(hooks):
    normalized = {}
    for source_name, groups in (hooks or {}).items():
        if not groups:
            continue
        target_name = HOOK_NAMES.get(source_name, source_name)
        if target_name not in HOOK_NAMES.values():
            raise ValueError("unsupported Codex hook event: {}".format(source_name))
        if not isinstance(groups, list):
            raise ValueError("hook event {} must contain a list".format(source_name))
        normalized[target_name] = groups
    return normalized


def build_overrides(plan, runtime_root, context=None):
    if plan["baseHarness"]["name"] != "codex":
        raise ValueError("Codex adapter requires a Codex candidate")
    context = context or {}
    codex = plan["codex"]
    prompt = codex["instructions"]
    skills = codex["skills"]
    tools = codex["tools"]
    middleware = codex["middleware"]
    loop = codex["loop"]
    overrides = {}

    custom_prompt = prompt.get("customPrompt")
    if custom_prompt:
        instructions_path = runtime_root / "model-instructions.md"
        instructions_path.write_text(str(custom_prompt).rstrip() + "\n", encoding="utf-8")
        add_override(overrides, "model_instructions_file", str(instructions_path.resolve()))
    developer_instructions = render_developer_instructions(prompt, context)
    if developer_instructions:
        add_override(overrides, "developer_instructions", developer_instructions)
    if not prompt.get("inheritAgentsMd", True):
        add_override(overrides, "project_doc_max_bytes", 0)

    add_override(
        overrides,
        "skills.bundled.enabled",
        bool(skills.get("includeDefaultCodexSkills", False)),
    )
    add_override(overrides, "skills.include_instructions", bool(skills.get("enabled", True)))

    selection_mode = tools.get("selectionMode", "inherit-codex-default")
    if selection_mode != "inherit-codex-default" or tools.get("activeTools"):
        raise ValueError(
            "Codex does not expose a stable arbitrary built-in tool allow-list; "
            "use T.configOverrides/features or MCP enabled_tools instead"
        )
    if tools.get("customTools"):
        raise ValueError("Codex custom tools must be represented as MCP servers")
    mcp_servers = tools.get("mcpServers") or {}
    if isinstance(mcp_servers, list):
        if mcp_servers:
            raise ValueError("T.mcpServers must be an object keyed by server name")
    elif isinstance(mcp_servers, dict) and mcp_servers:
        add_override(overrides, "mcp_servers", mcp_servers)
    else:
        if not isinstance(mcp_servers, (dict, list)):
            raise ValueError("T.mcpServers must be an object keyed by server name")
    add_config_overrides(overrides, tools.get("configOverrides"), "T")

    approval_policy = middleware.get("approvalPolicy")
    if approval_policy and approval_policy != "inherit-codex-default":
        add_override(overrides, "approval_policy", approval_policy)
    sandbox_policy = middleware.get("sandboxPolicy")
    if sandbox_policy and sandbox_policy != "inherit-codex-default":
        add_override(overrides, "sandbox_mode", sandbox_policy)
    hooks = normalize_hooks(middleware.get("hooks"))
    if hooks:
        add_override(overrides, "hooks", hooks)
        add_override(overrides, "features.hooks", True)
    routing = middleware.get("routing") or {}
    if routing.get("mode", "single-model") != "single-model":
        raise ValueError("Codex adapter currently supports only W.routing.mode=single-model")
    retry = middleware.get("retry") or {}
    if retry.get("mode", "inherit-codex-default") != "inherit-codex-default":
        raise ValueError("Codex retry policy must be expressed through W.configOverrides")
    add_config_overrides(overrides, middleware.get("configOverrides"), "W")

    if loop.get("maxTurns") is not None:
        raise ValueError("Codex exec exposes one agent turn; enforce L budgets with timeout/token limits")
    multi_agent = loop.get("multiAgent") or {}
    enabled = bool(multi_agent.get("enabled", False))
    add_override(overrides, "agents.enabled", enabled)
    version = multi_agent.get("version")
    if version not in (None, "inherit-codex-default"):
        if version not in ("v1", "v2"):
            raise ValueError("unsupported Codex multi-agent version: {}".format(version))
        add_override(overrides, "features.multi_agent_v2", version == "v2" and enabled)
    max_agents = multi_agent.get("maxAgents")
    if max_agents is not None:
        add_override(overrides, "agents.max_concurrent_threads_per_session", int(max_agents))
    compaction = loop.get("compaction") or {}
    if compaction.get("prompt"):
        add_override(overrides, "compact_prompt", compaction["prompt"])
    if compaction.get("tokenLimit") is not None:
        add_override(overrides, "model_auto_compact_token_limit", int(compaction["tokenLimit"]))
    add_config_overrides(overrides, loop.get("configOverrides"), "L")
    return overrides


def copy_skills(plan, codex_home):
    destination_root = codex_home / "skills"
    destination_root.mkdir(parents=True, exist_ok=True)
    copied = []
    for index, skill_path_text in enumerate(plan["codex"]["skills"]["additionalSkillPaths"]):
        skill_path = Path(skill_path_text)
        source = skill_path.parent
        destination = destination_root / "harness-{:02d}-{}".format(index + 1, source.name)
        if destination.exists():
            shutil.rmtree(str(destination))
        shutil.copytree(str(source), str(destination))
        copied.append({
            "source": str(source),
            "destination": str(destination),
            "skillSha256": sha256_file(destination / skill_path.name),
        })
    return copied


def copy_base_config(source_codex_home, codex_home):
    destination = codex_home / "config.toml"
    if source_codex_home is None:
        destination.write_text("", encoding="utf-8")
        return {"source": None, "sha256": sha256_file(destination)}
    source = source_codex_home / "config.toml"
    if source.is_file():
        shutil.copy2(str(source), str(destination))
        return {"source": str(source), "sha256": sha256_file(destination)}
    destination.write_text("", encoding="utf-8")
    return {"source": None, "sha256": sha256_file(destination)}


def copy_auth_material(source_codex_home, codex_home):
    copied = []
    if source_codex_home is None:
        return copied
    for name in ("auth.json", "credentials.json"):
        source = source_codex_home / name
        if source.is_file():
            destination = codex_home / name
            shutil.copy2(str(source), str(destination))
            destination.chmod(0o600)
            copied.append(name)
    return copied


def prepare_runtime(candidate, runtime_root, source_codex_home=None, context=None):
    candidate = Path(candidate).resolve()
    runtime_root = Path(runtime_root).resolve()
    runtime_root.mkdir(parents=True, exist_ok=True)
    plan = materialize(candidate, candidates_root=candidate.parent)
    if plan["baseHarness"]["name"] != "codex":
        raise ValueError("candidate {} is not based on Codex".format(candidate))

    source_value = source_codex_home or os.environ.get("HARNESS_CODEX_SOURCE_HOME")
    source_codex_home = Path(source_value).resolve() if source_value else None
    local_runtime_parent = Path(
        os.environ.get("HARNESS_CODEX_RUNTIME_ROOT", str(DEFAULT_CODEX_RUNTIME_ROOT))
    ).resolve()
    local_runtime_parent.mkdir(parents=True, exist_ok=True)
    local_runtime_root = Path(tempfile.mkdtemp(
        prefix="worker-{}-".format(os.getpid()), dir=str(local_runtime_parent)
    ))
    isolated_home = local_runtime_root / "home"
    codex_home = local_runtime_root / "codex-home"
    isolated_home.mkdir(parents=True, exist_ok=True)
    codex_home.mkdir(parents=True, exist_ok=True)

    base_config = copy_base_config(source_codex_home, codex_home)
    auth_files = copy_auth_material(source_codex_home, codex_home)
    copied_skills = copy_skills(plan, codex_home)
    overrides = build_overrides(plan, local_runtime_root, context=context)

    write_json(runtime_root / "runtime-plan.json", plan)
    runtime_manifest = {
        "schemaVersion": 1,
        "preparedAt": utc_now(),
        "harnessId": plan["harnessId"],
        "contentDigest": plan["contentDigest"],
        "candidateRoot": str(candidate),
        "sourceCodexHome": str(source_codex_home) if source_codex_home else None,
        "artifactRoot": str(runtime_root),
        "localRuntimeRoot": str(local_runtime_root),
        "isolatedHome": str(isolated_home),
        "codexHome": str(codex_home),
        "baseConfig": base_config,
        "authFilesCopied": auth_files,
        "skills": copied_skills,
        "configOverrides": overrides,
    }
    write_json(runtime_root / "runtime-manifest.json", runtime_manifest)
    return runtime_manifest


def resolve_codex_binary(codex_binary=None):
    configured = codex_binary or os.environ.get("HARNESS_CODEX_BINARY")
    binary = Path(configured).expanduser() if configured else DEFAULT_CODEX_BINARY
    if configured and not binary.is_absolute():
        raise ValueError("Codex binary override must be an absolute path: {}".format(binary))
    if not binary.is_file():
        raise FileNotFoundError(
            "project-local Codex CLI not found at {}. Install it with "
            "`npm install --prefix .runtime/codex-cli --no-save @openai/codex@0.153.4` "
            "or set HARNESS_CODEX_BINARY explicitly".format(binary)
        )
    if not os.access(str(binary), os.X_OK):
        raise PermissionError("Codex CLI is not executable: {}".format(binary))
    return binary.resolve()


def build_command(runtime_manifest, workspace, prompt, codex_binary=None, model=None,
                  output_schema=None, ephemeral=True, extra_args=None):
    workspace = Path(workspace).resolve()
    if not workspace.is_dir():
        raise ValueError("workspace is not a directory: {}".format(workspace))
    runtime_root = Path(runtime_manifest["artifactRoot"])
    command = [
        str(resolve_codex_binary(codex_binary)),
        "exec",
        "--strict-config",
        "--json",
        "--color",
        "never",
        "--skip-git-repo-check",
        "-C",
        str(workspace),
        "-o",
        str(runtime_root / "last-message.txt"),
    ]
    if ephemeral:
        command.append("--ephemeral")
    if model:
        command.extend(["--model", model])
    if output_schema:
        command.extend(["--output-schema", str(Path(output_schema).resolve())])
    for key in sorted(runtime_manifest["configOverrides"]):
        value = runtime_manifest["configOverrides"][key]
        command.extend(["-c", "{}={}".format(key, toml_literal(value))])
    command.extend(extra_args or [])
    command.append("-")
    return command


def summarize_jsonl(path):
    summary = {"eventCount": 0, "eventTypes": {}, "usage": {}}
    if not path.is_file():
        return summary
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        summary["eventCount"] += 1
        event_type = event.get("type", "unknown")
        summary["eventTypes"][event_type] = summary["eventTypes"].get(event_type, 0) + 1
        usage = event.get("usage")
        if isinstance(usage, dict):
            summary["usage"] = usage
    return summary


def run_candidate(candidate, workspace, output_dir, prompt, codex_binary=None, model=None,
                  output_schema=None, timeout_seconds=None, ephemeral=True, context=None,
                  source_codex_home=None, extra_args=None, dry_run=False):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_manifest = prepare_runtime(
        candidate,
        output_dir,
        source_codex_home=source_codex_home,
        context=context,
    )
    command = build_command(
        runtime_manifest,
        workspace,
        prompt,
        codex_binary=codex_binary,
        model=model,
        output_schema=output_schema,
        ephemeral=ephemeral,
        extra_args=extra_args,
    )
    prompt_path = output_dir / "prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    write_json(
        output_dir / "command.json",
        {"argv": command, "stdin": str(prompt_path), "promptSha256": sha256_file(prompt_path)},
    )
    if dry_run:
        result = {"schemaVersion": 1, "status": "prepared", "command": command}
        write_json(output_dir / "execution.json", result)
        shutil.rmtree(runtime_manifest["localRuntimeRoot"], ignore_errors=True)
        return result

    environment = os.environ.copy()
    environment["HOME"] = runtime_manifest["isolatedHome"]
    environment["CODEX_HOME"] = runtime_manifest["codexHome"]
    started_at = utc_now()
    started_monotonic = time.monotonic()
    stdout_path = output_dir / "events.jsonl"
    stderr_path = output_dir / "stderr.log"
    timed_out = False
    try:
        with prompt_path.open("r", encoding="utf-8") as prompt_handle, stdout_path.open(
            "w", encoding="utf-8"
        ) as stdout_handle, stderr_path.open("w", encoding="utf-8") as stderr_handle:
            process = subprocess.Popen(
                command,
                env=environment,
                stdin=prompt_handle,
                stdout=stdout_handle,
                stderr=stderr_handle,
                universal_newlines=True,
            )
            try:
                return_code = process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                process.terminate()
                try:
                    return_code = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    return_code = process.wait()
    finally:
        shutil.rmtree(runtime_manifest["localRuntimeRoot"], ignore_errors=True)

    result = {
        "schemaVersion": 1,
        "status": "timed_out" if timed_out else ("completed" if return_code == 0 else "failed"),
        "startedAt": started_at,
        "completedAt": utc_now(),
        "elapsedSeconds": round(time.monotonic() - started_monotonic, 3),
        "returnCode": return_code,
        "timedOut": timed_out,
        "harnessId": runtime_manifest["harnessId"],
        "contentDigest": runtime_manifest["contentDigest"],
        "events": summarize_jsonl(stdout_path),
        "lastMessagePath": str(output_dir / "last-message.txt"),
        "stdoutPath": str(stdout_path),
        "stderrPath": str(stderr_path),
    }
    write_json(output_dir / "execution.json", result)
    return result
