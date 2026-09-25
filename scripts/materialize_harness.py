#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

try:
    from scripts.validate_harness import validate
except ImportError:
    from validate_harness import validate


COMPONENT_FILES = {
    "P": "prompt.json",
    "S": "skills.json",
    "T": "tools.json",
    "W": "middleware.json",
    "L": "loop.json",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_component_path(component_root, relative_path, label):
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("unsafe {} path: {}".format(label, relative_path))
    resolved = (component_root / path).resolve()
    try:
        resolved.relative_to(component_root.resolve())
    except ValueError:
        raise ValueError("{} path escapes component root: {}".format(label, relative_path))
    if not resolved.exists():
        raise ValueError("{} path does not exist: {}".format(label, resolved))
    return str(resolved)


def materialize(candidate_root, candidates_root=None):
    candidate_root = candidate_root.resolve()
    manifest, _, digest = validate(candidate_root, candidates_root=candidates_root)
    configs = {}
    component_roots = {}

    for component, filename in COMPONENT_FILES.items():
        component_root = (candidate_root / manifest["components"][component]["path"]).resolve()
        config_path = component_root / filename
        if not config_path.is_file():
            raise ValueError("missing {} configuration: {}".format(component, config_path))
        component_roots[component] = component_root
        configs[component] = read_json(config_path)

    prompt = configs["P"]
    skills = configs["S"]
    tools = configs["T"]
    middleware = configs["W"]
    loop = configs["L"]

    skill_paths = [
        resolve_component_path(component_roots["S"], path, "skill")
        for path in skills.get("skillPaths", [])
    ]
    extension_paths = [
        resolve_component_path(component_roots["W"], path, "extension")
        for path in middleware.get("extensions", [])
    ]

    base_harness = manifest["baseHarness"]
    base_name = base_harness["name"]
    custom_prompt = prompt.get("customPrompt")
    if prompt.get("mode") in {
        "inherit-pi-default",
        "inherit-codex-default",
        "inherit-opencode-default",
    }:
        custom_prompt = None

    append_system_prompt = prompt.get("appendSystemPrompt")
    append_system_prompts = [] if append_system_prompt is None else [append_system_prompt]

    requirements = []
    if prompt.get("promptGuidelines"):
        requirements.append(
            "inject P.promptGuidelines when building the {} instruction context".format(base_name)
        )
    if prompt.get("contextTemplates"):
        requirements.append("render P.contextTemplates before each task")
    if tools.get("toolOverrides") or tools.get("customTools"):
        requirements.append("register T custom tools and tool overrides")
    if any(middleware.get("hooks", {}).values()):
        requirements.append("register W hook handlers")
    if middleware.get("routing", {}).get("mode") != "single-model":
        requirements.append("install W model routing")
    if loop.get("multiAgent", {}).get("enabled"):
        requirements.append("install L multi-agent controller")

    source_path = str((candidate_root.parents[2] / base_harness["path"]).resolve())
    plan = {
        "schemaVersion": 1,
        "harnessId": manifest["harnessId"],
        "contentDigest": digest,
        "candidateRoot": str(candidate_root),
        "baseHarness": {
            "name": base_name,
            "sourcePath": source_path,
            "version": base_harness["version"],
            "revision": base_harness["revision"],
        },
        "runner": {
            "maxTurns": loop.get("maxTurns"),
            "validation": middleware.get("validation", {}),
            "routing": middleware.get("routing", {}),
            "multiAgent": loop.get("multiAgent", {}),
            "promptGuidelines": prompt.get("promptGuidelines", []),
            "contextTemplates": prompt.get("contextTemplates", []),
            "toolOverrides": tools.get("toolOverrides", {}),
            "customTools": tools.get("customTools", []),
            "hooks": middleware.get("hooks", {}),
        },
        "adapterRequirements": requirements,
    }

    if base_name == "pi":
        plan["pi"] = {
            "sourcePath": source_path,
            "version": base_harness["version"],
            "revision": base_harness["revision"],
        }
        plan["codingAgentSession"] = {
            "tools": tools.get("activeTools", []),
            "resourceLoader": {
                "noSkills": not skills.get("includeDefaultPiSkills", False),
                "additionalSkillPaths": skill_paths,
                "additionalExtensionPaths": extension_paths,
                "systemPrompt": custom_prompt,
                "appendSystemPrompt": append_system_prompts,
            },
        }
        plan["agentHarness"] = {
            "retry": middleware.get("retry", {}),
            "toolExecution": loop.get("toolExecution"),
            "steeringMode": loop.get("steeringMode"),
            "followUpMode": loop.get("followUpMode"),
            "compaction": loop.get("compaction", {}),
        }
    elif base_name == "codex":
        plan["codex"] = {
            "sourcePath": source_path,
            "version": base_harness["version"],
            "revision": base_harness["revision"],
            "instructions": {
                "mode": prompt.get("mode"),
                "customPrompt": custom_prompt,
                "appendSystemPrompt": append_system_prompts,
                "inheritAgentsMd": prompt.get("inheritAgentsMd", True),
                "contextSources": prompt.get("contextSources", []),
            },
            "skills": {
                "includeDefaultCodexSkills": skills.get("includeDefaultCodexSkills", False),
                "additionalSkillPaths": skill_paths,
            },
            "tools": tools,
            "middleware": middleware,
            "loop": loop,
        }
    elif base_name == "opencode":
        plan["opencode"] = {
            "sourcePath": source_path,
            "version": base_harness["version"],
            "revision": base_harness["revision"],
            "instructions": {
                "mode": prompt.get("mode"),
                "customPrompt": custom_prompt,
                "appendSystemPrompt": append_system_prompts,
                "promptGuidelines": prompt.get("promptGuidelines", []),
                "contextTemplates": prompt.get("contextTemplates", []),
                "instructionFiles": prompt.get("instructionFiles", []),
                "inheritProjectInstructions": prompt.get("inheritProjectInstructions", True),
            },
            "skills": {
                "includeDiscoveredOpenCodeSkills": skills.get(
                    "includeDiscoveredOpenCodeSkills", False
                ),
                "additionalSkillPaths": skill_paths,
                "skillUrls": skills.get("skillUrls", []),
            },
            "tools": tools,
            "middleware": middleware,
            "loop": loop,
        }
    else:
        raise ValueError("unsupported base harness: {}".format(base_name))

    return plan


def main():
    parser = argparse.ArgumentParser(description="Materialize a P/S/T/W/L harness candidate")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidates-root", type=Path)
    args = parser.parse_args()

    plan = materialize(args.candidate, candidates_root=args.candidates_root)
    payload = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(args.output)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
