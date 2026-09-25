#!/usr/bin/env python3

import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from scripts.materialize_harness import materialize


COMPONENT_FILES = {
    "P": "prompt.json",
    "S": "skills.json",
    "T": "tools.json",
    "W": "middleware.json",
    "L": "loop.json",
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OPENCODE_VERSION = "1.18.31"
OPENCODE_PACKAGE_ROOT = PROJECT_ROOT / ".runtime" / "opencode-cli" / "node_modules"
OPENCODE_BINARY_CANDIDATES = (
    OPENCODE_PACKAGE_ROOT / "opencode-linux-x64" / "bin" / "opencode",
    OPENCODE_PACKAGE_ROOT / "opencode-linux-x64-baseline" / "bin" / "opencode",
)

CONFIG_ROOTS = {
    "P": {"instructions", "agent"},
    "T": {"tools", "mcp", "plugin", "formatter", "lsp", "tool_output"},
    "W": {"permission", "plugin", "model", "provider", "enabled_providers", "disabled_providers"},
    "L": {"agent", "default_agent", "subagent_depth", "compaction", "small_model"},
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

def resolve_opencode_binary(opencode_binary=None):
    if opencode_binary is not None:
        binary = Path(opencode_binary)
        if not binary.is_absolute():
            raise ValueError("OpenCode binary override must be an absolute path: {}".format(binary))
        if not binary.is_file() or not os.access(str(binary), os.X_OK):
            raise FileNotFoundError("OpenCode binary override is not executable: {}".format(binary))
        return str(binary)

    package_path = OPENCODE_PACKAGE_ROOT / "opencode-ai" / "package.json"
    if not package_path.is_file():
        raise FileNotFoundError(
            "project-local OpenCode package is missing: {}".format(package_path)
        )
    package = json.loads(package_path.read_text(encoding="utf-8"))
    version = package.get("version")
    if version != OPENCODE_VERSION:
        raise RuntimeError(
            "project-local OpenCode version mismatch: expected {}, found {} in {}".format(
                OPENCODE_VERSION, version, package_path
            )
        )

    for binary in OPENCODE_BINARY_CANDIDATES:
        binary_package = binary.parents[1] / "package.json"
        if not binary.is_file() or not os.access(str(binary), os.X_OK) or not binary_package.is_file():
            continue
        metadata = json.loads(binary_package.read_text(encoding="utf-8"))
        if metadata.get("version") == OPENCODE_VERSION:
            return str(binary)
    raise FileNotFoundError(
        "no executable project-local OpenCode {} binary found under {}".format(
            OPENCODE_VERSION, OPENCODE_PACKAGE_ROOT
        )
    )


def deep_merge(target, source):
    result = dict(target)
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def apply_component_overrides(config, values, component):
    if values is None:
        return config
    if not isinstance(values, dict):
        raise ValueError("{}.configOverrides must be an object".format(component))
    unsupported = sorted(set(values) - CONFIG_ROOTS[component])
    if unsupported:
        raise ValueError(
            "{} configOverrides contains fields owned by another component: {}".format(
                component, ", ".join(unsupported)
            )
        )
    return deep_merge(config, values)


def component_root(plan, component):
    candidate = Path(plan["candidateRoot"])
    manifest = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
    return (candidate / manifest["components"][component]["path"]).resolve()


def resolve_component_path(plan, component, value, label):
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe {} path: {}".format(label, value))
    root = component_root(plan, component)
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ValueError("{} path escapes component root: {}".format(label, value))
    if not resolved.exists():
        raise ValueError("{} path does not exist: {}".format(label, resolved))
    return resolved


def render_instruction_text(instructions, context):
    sections = []
    append_prompt = instructions.get("appendSystemPrompt") or []
    if isinstance(append_prompt, str):
        append_prompt = [append_prompt]
    sections.extend(str(item) for item in append_prompt if item)
    guidelines = instructions.get("promptGuidelines") or []
    if guidelines:
        sections.append("# Harness Guidelines\n\n" + "\n".join("- " + str(item) for item in guidelines))
    for template in instructions.get("contextTemplates") or []:
        if isinstance(template, str):
            sections.append(template.format(**context))
            continue
        if isinstance(template, dict):
            body = template.get("template") or template.get("content")
            if body:
                sections.append(str(body).format(**context))
                continue
        raise ValueError("P.contextTemplates entries must be strings or template objects")
    return "\n\n".join(section.strip() for section in sections if section.strip())


def stage_skills(plan, runtime_root):
    destination_root = runtime_root / "candidate-skills"
    destination_root.mkdir(parents=True, exist_ok=True)
    records = []
    for index, skill_path_text in enumerate(plan["opencode"]["skills"]["additionalSkillPaths"]):
        skill_path = Path(skill_path_text)
        source = skill_path.parent
        destination = destination_root / "skill-{:02d}-{}".format(index + 1, source.name)
        if destination.exists():
            shutil.rmtree(str(destination))
        shutil.copytree(str(source), str(destination))
        records.append({
            "source": str(source),
            "destination": str(destination),
            "skillSha256": sha256_file(destination / skill_path.name),
        })
    return destination_root, records


def stage_tool_files(plan, config_dir):
    destination_root = config_dir / "tool"
    records = []
    for value in plan["opencode"]["tools"].get("toolFiles") or []:
        source = resolve_component_path(plan, "T", value, "tool")
        destination_root.mkdir(parents=True, exist_ok=True)
        destination = destination_root / source.name
        shutil.copy2(str(source), str(destination))
        records.append({"source": str(source), "destination": str(destination), "sha256": sha256_file(destination)})
    return records


def resolve_plugins(plan, component, values):
    plugins = []
    for value in values or []:
        if not isinstance(value, str):
            plugins.append(value)
            continue
        if value.startswith("./") or value.startswith("../") or value.endswith((".ts", ".js", ".mjs", ".cjs")):
            plugins.append(str(resolve_component_path(plan, component, value, "plugin")))
        else:
            plugins.append(value)
    return plugins


def build_config(plan, runtime_root, context=None):
    if plan["baseHarness"]["name"] != "opencode":
        raise ValueError("OpenCode adapter requires an OpenCode candidate")
    context = context or {}
    opencode = plan["opencode"]
    instructions = opencode["instructions"]
    skills = opencode["skills"]
    tools = opencode["tools"]
    middleware = opencode["middleware"]
    loop = opencode["loop"]
    config = {}

    instruction_paths = []
    generated = render_instruction_text(instructions, context)
    if generated:
        generated_path = runtime_root / "harness-instructions.md"
        generated_path.write_text(generated.rstrip() + "\n", encoding="utf-8")
        instruction_paths.append(str(generated_path))
    for value in instructions.get("instructionFiles") or []:
        instruction_paths.append(str(resolve_component_path(plan, "P", value, "instruction")))
    if instruction_paths:
        config["instructions"] = instruction_paths

    default_agent = loop.get("defaultAgent") or "build"
    custom_prompt = instructions.get("customPrompt")
    if custom_prompt:
        config["agent"] = {default_agent: {"prompt": custom_prompt}}

    skill_root, skill_records = stage_skills(plan, runtime_root)
    if skill_records:
        config["skills"] = {"paths": [str(skill_root)]}
    if skills.get("skillUrls"):
        config["skills"] = deep_merge(config.get("skills", {}), {"urls": skills["skillUrls"]})

    if not isinstance(tools.get("builtInTools", {}), dict):
        raise ValueError("T.builtInTools must be an object of tool booleans")
    if tools.get("builtInTools"):
        config["tools"] = tools["builtInTools"]
    if tools.get("mcpServers"):
        if not isinstance(tools["mcpServers"], dict):
            raise ValueError("T.mcpServers must be an object keyed by server name")
        config["mcp"] = tools["mcpServers"]
    plugins = resolve_plugins(plan, "T", tools.get("plugins"))
    plugins.extend(resolve_plugins(plan, "W", middleware.get("plugins")))
    if plugins:
        config["plugin"] = plugins
    config = apply_component_overrides(config, tools.get("configOverrides"), "T")

    permission = middleware.get("permission")
    if permission:
        if not isinstance(permission, dict):
            raise ValueError("W.permission must be an object")
        config["permission"] = permission
    routing = middleware.get("routing") or {}
    if routing.get("mode", "single-model") != "single-model":
        raise ValueError("OpenCode adapter currently supports only W.routing.mode=single-model")
    retry = middleware.get("retry") or {}
    if retry.get("mode", "inherit-opencode-default") != "inherit-opencode-default":
        raise ValueError("OpenCode retry constants are not configurable; use a W plugin for custom retry behavior")
    config = apply_component_overrides(config, middleware.get("configOverrides"), "W")

    config["default_agent"] = default_agent
    subagent_depth = loop.get("subagentDepth")
    if subagent_depth is not None and int(subagent_depth) != 1:
        config["subagent_depth"] = int(subagent_depth)
    if loop.get("agents"):
        config["agent"] = deep_merge(config.get("agent", {}), loop["agents"])
    if loop.get("maxSteps") is not None:
        config["agent"] = deep_merge(
            config.get("agent", {}),
            {default_agent: {"steps": int(loop["maxSteps"])}},
        )
    if loop.get("compaction"):
        config["compaction"] = loop["compaction"]
    config = apply_component_overrides(config, loop.get("configOverrides"), "L")
    return config, skill_records


def copy_tree_if_present(source, destination):
    if not source.is_dir():
        destination.mkdir(parents=True, exist_ok=True)
        return []
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in source.iterdir():
        target = destination / path.name
        if target.is_dir():
            shutil.rmtree(str(target))
        elif target.exists():
            target.unlink()
        if path.is_dir():
            shutil.copytree(str(path), str(target))
        else:
            shutil.copy2(str(path), str(target))
        copied.append(path.name)
    return sorted(copied)


def prepare_runtime(candidate, runtime_root, source_home=None, context=None, provider=None):
    candidate = Path(candidate).resolve()
    runtime_root = Path(runtime_root).resolve()
    runtime_root.mkdir(parents=True, exist_ok=True)
    plan = materialize(candidate, candidates_root=candidate.parent)
    if plan["baseHarness"]["name"] != "opencode":
        raise ValueError("candidate {} is not based on OpenCode".format(candidate))

    source_home = Path(source_home or Path.home()).resolve()
    home = runtime_root / "home"
    xdg_config = runtime_root / "xdg" / "config"
    xdg_data = runtime_root / "xdg" / "data"
    xdg_cache = runtime_root / "xdg" / "cache"
    xdg_state = runtime_root / "xdg" / "state"
    config_dir = xdg_config / "opencode"
    data_dir = xdg_data / "opencode"
    for directory in (home, config_dir, data_dir, xdg_cache, xdg_state):
        directory.mkdir(parents=True, exist_ok=True)

    source_config = Path(os.environ.get("XDG_CONFIG_HOME", str(source_home / ".config"))) / "opencode"
    copied_config = copy_tree_if_present(source_config, config_dir)
    source_data = Path(os.environ.get("XDG_DATA_HOME", str(source_home / ".local/share"))) / "opencode"
    copied_auth = []
    auth_source = source_data / "auth.json"
    if auth_source.is_file():
        auth_destination = data_dir / "auth.json"
        shutil.copy2(str(auth_source), str(auth_destination))
        auth_destination.chmod(0o600)
        copied_auth.append("auth.json")

    config, skills = build_config(plan, runtime_root, context=context)
    if provider:
        provider_id = provider.get("id")
        if not provider_id:
            raise ValueError("runtime provider override requires an id")
        provider_config = {}
        if provider.get("npm"):
            provider_config["npm"] = provider["npm"]
        options = {}
        if provider.get("baseURL"):
            options["baseURL"] = provider["baseURL"]
        if provider.get("apiKeyEnv"):
            options["apiKey"] = "{env:" + provider["apiKeyEnv"] + "}"
        if options:
            provider_config["options"] = options
        model_name = provider.get("modelName")
        if model_name:
            provider_config["models"] = {
                model_name: {
                    "id": provider.get("modelId") or model_name,
                    "name": provider.get("modelDisplayName") or model_name,
                    "tool_call": True,
                }
            }
        config["provider"] = deep_merge(config.get("provider", {}), {provider_id: provider_config})
    tool_files = stage_tool_files(plan, config_dir)
    write_json(runtime_root / "runtime-plan.json", plan)
    write_json(runtime_root / "opencode-config.json", config)
    runtime_manifest = {
        "schemaVersion": 1,
        "preparedAt": utc_now(),
        "harnessId": plan["harnessId"],
        "contentDigest": plan["contentDigest"],
        "candidateRoot": str(candidate),
        "sourceHome": str(source_home),
        "home": str(home),
        "xdgConfigHome": str(xdg_config),
        "xdgDataHome": str(xdg_data),
        "xdgCacheHome": str(xdg_cache),
        "xdgStateHome": str(xdg_state),
        "configDir": str(config_dir),
        "copiedConfigEntries": copied_config,
        "authFilesCopied": copied_auth,
        "skills": skills,
        "toolFiles": tool_files,
        "config": config,
        "inheritProjectInstructions": plan["opencode"]["instructions"].get(
            "inheritProjectInstructions", True
        ),
        "includeDiscoveredOpenCodeSkills": plan["opencode"]["skills"].get(
            "includeDiscoveredOpenCodeSkills", False
        ),
    }
    write_json(runtime_root / "runtime-manifest.json", runtime_manifest)
    return runtime_manifest


def build_command(runtime_manifest, workspace, opencode_binary=None, model=None,
                  agent=None, variant=None, pure=None, extra_args=None):
    workspace = Path(workspace).resolve()
    if not workspace.is_dir():
        raise ValueError("workspace is not a directory: {}".format(workspace))
    command = [resolve_opencode_binary(opencode_binary), "run", "--format", "json", "--dir", str(workspace)]
    plugins = runtime_manifest["config"].get("plugin") or []
    if pure is True or (pure is None and not plugins):
        command.append("--pure")
    if model:
        command.extend(["--model", model])
    if agent:
        command.extend(["--agent", agent])
    if variant:
        command.extend(["--variant", variant])
    command.append("--dangerously-skip-permissions")
    command.extend(extra_args or [])
    return command


def summarize_events(path):
    summary = {
        "eventCount": 0,
        "eventTypes": {},
        "usage": {
            "input": 0,
            "output": 0,
            "reasoning": 0,
            "cacheRead": 0,
            "cacheWrite": 0,
            "cost": 0.0,
        },
        "finalText": "",
    }
    texts = []
    if not path.is_file():
        return summary
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        event_type = event.get("type", "unknown")
        summary["eventCount"] += 1
        summary["eventTypes"][event_type] = summary["eventTypes"].get(event_type, 0) + 1
        part = event.get("part") or {}
        if event_type == "text" and part.get("text"):
            texts.append(part["text"])
        if event_type == "step_finish":
            tokens = part.get("tokens") or {}
            cache = tokens.get("cache") or {}
            summary["usage"]["input"] += int(tokens.get("input") or 0)
            summary["usage"]["output"] += int(tokens.get("output") or 0)
            summary["usage"]["reasoning"] += int(tokens.get("reasoning") or 0)
            summary["usage"]["cacheRead"] += int(cache.get("read") or 0)
            summary["usage"]["cacheWrite"] += int(cache.get("write") or 0)
            summary["usage"]["cost"] += float(part.get("cost") or 0.0)
    summary["finalText"] = "\n".join(texts).strip()
    return summary


def run_candidate(candidate, workspace, output_dir, prompt, opencode_binary=None, model=None,
                  agent=None, variant=None, timeout_seconds=None, context=None, source_home=None,
                  pure=None, extra_args=None, dry_run=False, provider_base_url=None,
                  provider_api_key_env=None, provider_npm=None, provider_model_id=None):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    provider = None
    if provider_base_url or provider_api_key_env or provider_npm or provider_model_id:
        if not model or "/" not in model:
            raise ValueError("runtime provider overrides require --model provider/model")
        provider_id, model_name = model.split("/", 1)
        provider = {
            "id": provider_id,
            "baseURL": provider_base_url,
            "apiKeyEnv": provider_api_key_env,
            "npm": provider_npm,
            "modelName": model_name,
            "modelId": provider_model_id or model_name,
        }
    runtime = prepare_runtime(
        candidate,
        output_dir,
        source_home=source_home,
        context=context,
        provider=provider,
    )
    command = build_command(
        runtime,
        workspace,
        opencode_binary=opencode_binary,
        model=model,
        agent=agent,
        variant=variant,
        pure=pure,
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
        return result

    environment = os.environ.copy()
    environment.update({
        "HOME": runtime["home"],
        "OPENCODE_TEST_HOME": runtime["home"],
        "XDG_CONFIG_HOME": runtime["xdgConfigHome"],
        "XDG_DATA_HOME": runtime["xdgDataHome"],
        "XDG_CACHE_HOME": runtime["xdgCacheHome"],
        "XDG_STATE_HOME": runtime["xdgStateHome"],
        "OPENCODE_CONFIG_DIR": runtime["configDir"],
        "OPENCODE_CONFIG_CONTENT": json.dumps(runtime["config"], ensure_ascii=False),
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
    })
    if not runtime["inheritProjectInstructions"]:
        environment["OPENCODE_DISABLE_PROJECT_CONFIG"] = "1"
    if not runtime["includeDiscoveredOpenCodeSkills"]:
        environment["OPENCODE_DISABLE_EXTERNAL_SKILLS"] = "1"

    stdout_path = output_dir / "events.jsonl"
    stderr_path = output_dir / "stderr.log"
    started_at = utc_now()
    started_monotonic = time.monotonic()
    timed_out = False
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

    events = summarize_events(stdout_path)
    (output_dir / "last-message.txt").write_text(events["finalText"], encoding="utf-8")
    result = {
        "schemaVersion": 1,
        "status": "timed_out" if timed_out else ("completed" if return_code == 0 else "failed"),
        "startedAt": started_at,
        "completedAt": utc_now(),
        "elapsedSeconds": round(time.monotonic() - started_monotonic, 3),
        "returnCode": return_code,
        "timedOut": timed_out,
        "harnessId": runtime["harnessId"],
        "contentDigest": runtime["contentDigest"],
        "events": events,
        "lastMessagePath": str(output_dir / "last-message.txt"),
        "stdoutPath": str(stdout_path),
        "stderrPath": str(stderr_path),
    }
    write_json(output_dir / "execution.json", result)
    return result
