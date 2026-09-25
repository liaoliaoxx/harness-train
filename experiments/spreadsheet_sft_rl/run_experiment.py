#!/usr/bin/env python3

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import openpyxl
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.semantic_actions import pi_trace_actions, semantic_ned


DEFAULT_CONFIG = Path(__file__).with_name("config.json")
PROMPT_ROOT = PROJECT_ROOT / "harness" / "prompts"
INITIAL_CANDIDATE = PROJECT_ROOT / "harness" / "candidates" / "pi-initial-v1"
VALIDATE_SCRIPT = PROJECT_ROOT / "scripts" / "validate_harness.py"
PI_EXTENSION = PROJECT_ROOT / "harness" / "runtime" / "extensions" / "workspace-guard.ts"
DATE = "2026-09-14"
COMPONENT_FILES = {"P": "prompt.json", "S": "skills.json", "T": "tools.json", "W": "middleware.json", "L": "loop.json"}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)

def merge_config(base, override):
    merged = dict(base)
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged

def read_config(path, seen=None):
    path = Path(path).resolve()
    seen = set(seen or ())
    if path in seen:
        raise ValueError("cyclic config inheritance: {}".format(path))
    config = read_json(path)
    parent = config.get("extends")
    if not parent:
        return config
    parent_path = Path(parent)
    if not parent_path.is_absolute():
        parent_path = path.parent / parent_path
    return merge_config(read_config(parent_path, seen | {path}), config)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def strip_frontmatter(text):
    if text.startswith("---\n"):
        _, _, body = text.partition("\n---\n")
        return body
    return text


def render_prompt(relative_path, variables):
    path = PROMPT_ROOT / relative_path
    text = strip_frontmatter(path.read_text(encoding="utf-8"))
    unresolved = sorted(set(re.findall(r"\{\{([A-Z][A-Z0-9_]*)\}\}", text)) - set(variables))
    if unresolved:
        raise ValueError("unresolved variables in {}: {}".format(path, unresolved))
    for key, value in variables.items():
        text = text.replace("{{" + key + "}}", str(value))
    return text.strip()


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


def normalize_text(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalize_for_trace(value, workspace):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    text = text.replace(str(workspace), "<WORKSPACE>")
    return normalize_text(text)


def parse_events(path, workspace):
    events = []
    usage = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "cost": 0.0, "reported": False}
    final_text = ""
    if not Path(path).exists():
        return {"events": events, "tokens": [], "usage": usage, "finalText": final_text}
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                event = json.loads(line)
            except Exception:
                continue
            event_type = event.get("type")
            if event_type == "tool_execution_start":
                item = {
                    "eventId": "e{:04d}".format(len(events) + 1),
                    "type": "tool_call",
                    "tool": event.get("toolName"),
                    "args": event.get("args"),
                }
                events.append(item)
            elif event_type == "tool_execution_end":
                result = event.get("result")
                item = {
                    "eventId": "e{:04d}".format(len(events) + 1),
                    "type": "tool_result",
                    "tool": event.get("toolName"),
                    "isError": bool(event.get("isError")),
                    "result": normalize_text(result)[:2000],
                }
                events.append(item)
            elif event_type == "message_end":
                message = event.get("message") or {}
                if message.get("role") == "assistant":
                    parts = []
                    for content in message.get("content") or []:
                        if content.get("type") == "text":
                            parts.append(content.get("text", ""))
                    if parts:
                        final_text = "\n".join(parts)
                event_usage = message.get("usage") or {}
                for key in ("input", "output", "cacheRead", "cacheWrite"):
                    usage[key] += int(event_usage.get(key) or 0)
                cost = event_usage.get("cost") or {}
                if isinstance(cost, dict):
                    usage["cost"] += float(cost.get("total") or 0.0)
                if any(event_usage.get(key) for key in ("input", "output", "cacheRead", "cacheWrite")):
                    usage["reported"] = True
    if final_text:
        events.append({
            "eventId": "e{:04d}".format(len(events) + 1),
            "type": "final",
            "text": normalize_text(final_text)[:4000],
        })
    tokens = []
    for event in events:
        if event["type"] == "tool_call":
            tokens.append("tool:{}:{}".format(event["tool"], normalize_for_trace(event["args"], workspace)))
        elif event["type"] == "final":
            tokens.append("final:{}".format(normalize_text(event["text"]).lower()))
    return {
        "events": events,
        "tokens": tokens,
        "semanticActions": pi_trace_actions(path, "spreadsheetbench"),
        "semanticActionVersion": "semantic-actions-v1",
        "usage": usage,
        "finalText": final_text,
    }


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for index, left_item in enumerate(left, 1):
        current = [index]
        for right_index, right_item in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[right_index] + 1,
                previous[right_index - 1] + (0 if left_item == right_item else 1),
            ))
        previous = current
    return previous[-1]


def normalized_edit_distance(left, right):
    denominator = max(len(left), len(right), 1)
    return edit_distance(left, right) / float(denominator)


def split_answer_positions(value):
    value = normalize_answer_positions(value)
    parts = []
    current = []
    quoted = False
    for char in value:
        if char == "'":
            quoted = not quoted
        if char == "," and not quoted:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if current:
        parts.append("".join(current).strip())
    return parts


def normalize_answer_positions(value):
    value = str(value or "").strip().replace("!'", "'!")
    if value.count("'") % 2 and not value.startswith("'") and "'!" in value:
        value = "'" + value
    return value


def transform_value(value):
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    if isinstance(value, datetime.time):
        return str(value)[:-3]
    if isinstance(value, datetime.datetime):
        excel_start = datetime.datetime(1899, 12, 30)
        delta = value - excel_start
        return round(delta.days + delta.seconds / 86400.0, 0)
    if isinstance(value, str):
        try:
            return round(float(value), 2)
        except ValueError:
            return value
    return value


def values_match(left, right):
    left = transform_value(left)
    right = transform_value(right)
    if left in (None, "") and right in (None, ""):
        return True
    return type(left) is type(right) and left == right


def cell_refs(cell_range, sheet_max_row=None, sheet_max_column=None):
    from openpyxl.utils.cell import get_column_letter, range_boundaries

    cell_range = cell_range.strip().strip("'").replace("$", "")
    missing_end_column = re.fullmatch(r"([A-Z]+)(\d+):(\d+)", cell_range, re.IGNORECASE)
    if missing_end_column:
        column, start_row, end_row = missing_end_column.groups()
        cell_range = "{}{}:{}{}".format(column, start_row, column, end_row)
    min_column, min_row, max_column, max_row = range_boundaries(cell_range)
    min_column = min_column or 1
    min_row = min_row or 1
    max_column = max_column or sheet_max_column or min_column
    max_row = max_row or sheet_max_row or min_row
    result = []
    for column in range(min_column, max_column + 1):
        for row in range(min_row, max_row + 1):
            result.append("{}{}".format(get_column_letter(column), row))
    return result


def evaluate_workbook(output_path, golden_path, answer_position):
    output_path = Path(output_path)
    if not output_path.exists():
        return {"hardSuccess": 0, "accuracy": 0.0, "matchCount": 0, "totalCount": 0,
                "mismatches": [{"cell": "<artifact>", "expected": "present", "actual": "missing"}]}
    try:
        expected_book = openpyxl.load_workbook(str(golden_path), data_only=True)
        actual_book = openpyxl.load_workbook(str(output_path), data_only=True)
    except Exception as error:
        return {"hardSuccess": 0, "accuracy": 0.0, "matchCount": 0, "totalCount": 0,
                "mismatches": [{"cell": "<workbook>", "expected": "readable", "actual": str(error)}]}
    mismatches = []
    matches = 0
    total = 0
    for item in split_answer_positions(answer_position):
        if "!" in item:
            sheet_name, cell_range = item.split("!", 1)
            sheet_name = sheet_name.strip("'")
        else:
            sheet_name = expected_book.sheetnames[0]
            cell_range = item
        cell_range = cell_range.strip("'")
        expected_sheet = expected_book[sheet_name] if sheet_name in expected_book.sheetnames else None
        if sheet_name not in actual_book:
            max_row = expected_sheet.max_row if expected_sheet is not None else 1
            max_column = expected_sheet.max_column if expected_sheet is not None else 1
            for ref in cell_refs(cell_range, max_row, max_column):
                mismatches.append({"cell": "{}!{}".format(sheet_name, ref), "expected": "sheet", "actual": "missing"})
                total += 1
            continue
        if expected_sheet is None:
            mismatches.append({"cell": "{}!<sheet>".format(sheet_name), "expected": "present in golden", "actual": "missing"})
            total += 1
            continue
        actual_sheet = actual_book[sheet_name]
        max_row = max(expected_sheet.max_row, actual_sheet.max_row)
        max_column = max(expected_sheet.max_column, actual_sheet.max_column)
        for ref in cell_refs(cell_range, max_row, max_column):
            expected = expected_sheet[ref].value
            actual = actual_sheet[ref].value
            total += 1
            if values_match(expected, actual):
                matches += 1
            else:
                mismatches.append({"cell": "{}!{}".format(sheet_name, ref), "expected": repr(expected), "actual": repr(actual)})
    return {
        "hardSuccess": int(total > 0 and matches == total),
        "accuracy": matches / float(total) if total else 0.0,
        "matchCount": matches,
        "totalCount": total,
        "mismatches": mismatches,
    }


class Experiment(object):
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.config = read_config(self.config_path)
        self.output_root = Path(self.config["outputRoot"])
        self.dataset = self.config["dataset"]
        self.training = self.config["training"]
        self.events_path = self.output_root / "logs" / "events.jsonl"
        self.pi_agent_dir = self.output_root / "configs" / "pi-agent"
        self.node = self.output_root / "runtime" / "node-v22.19.0-linux-x64-glibc-217" / "bin" / "node"
        self.pi_cli = PROJECT_ROOT / "pi" / "packages" / "coding-agent" / "dist" / "bundle" / "cli.js"
        self.tasks = {}
        for split in ("train", "validation", "test"):
            path = PROJECT_ROOT / self.dataset["publicRoot"] / (split + ".jsonl")
            self.tasks[split] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        self.evaluator_cases = read_json(PROJECT_ROOT / self.dataset["evaluatorCases"])

    def event(self, kind, **payload):
        record = {"time": utc_now(), "event": kind, **payload}
        append_jsonl(self.events_path, record)
        if os.environ.get("HARNESS_EVENT_STDOUT", "").lower() in {"1", "true", "yes"}:
            print(json_text(record), flush=True)

    def prepare(self):
        for name in ("configs", "logs", "runs", "artifacts", "checkpoints", "manifests", "runtime"):
            (self.output_root / name).mkdir(parents=True, exist_ok=True)
        self.pi_agent_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).with_name("pi-models.json"), self.pi_agent_dir / "models.json")
        shutil.copy2(Path(__file__).with_name("pi-settings.json"), self.pi_agent_dir / "settings.json")
        shutil.copy2(self.config_path, self.output_root / "configs" / "experiment-config.json")
        snapshots = self.output_root / "artifacts" / "source-snapshots"
        snapshots.mkdir(parents=True, exist_ok=True)
        for path in (PROJECT_ROOT / "harness" / "component_map.json", PROJECT_ROOT / "harness" / "prompts" / "README.md"):
            shutil.copy2(path, snapshots / path.name)
        shutil.copy2(Path(__file__), snapshots / "run_experiment.py")
        shutil.copy2(PI_EXTENSION, snapshots / PI_EXTENSION.name)
        prompt_snapshot = snapshots / "prompts"
        if prompt_snapshot.exists():
            shutil.rmtree(str(prompt_snapshot))
        shutil.copytree(str(PROMPT_ROOT), str(prompt_snapshot))
        write_json(snapshots / "runtime.json", {
            "schemaVersion": 1,
            "createdAt": utc_now(),
            "python": sys.version,
            "nodeSha256": sha256_file(self.node) if self.node.is_file() else None,
            "piBundleSha256": sha256_file(self.pi_cli) if self.pi_cli.is_file() else None,
            "runnerSha256": sha256_file(Path(__file__)),
        })
        self.event("prepared", configSha256=sha256_file(self.config_path))

    def ensure_runtime(self):
        if not self.node.is_file():
            raise RuntimeError("compatible Node runtime is missing: {}".format(self.node))
        if not self.pi_cli.is_file():
            raise RuntimeError("Pi bundle is missing: {}".format(self.pi_cli))
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required for teacher/modifier calls")

    def candidate_root(self, method):
        return self.output_root / "runs" / method / "candidates"

    def initialize_arm(self, method):
        root = self.candidate_root(method)
        root.mkdir(parents=True, exist_ok=True)
        destination = root / "pi-initial-v1"
        if not destination.exists():
            shutil.copytree(str(INITIAL_CANDIDATE), str(destination))
        self.validate_candidate(destination, root)
        state_path = self.output_root / "checkpoints" / (method + ".json")
        if not state_path.exists():
            write_json(state_path, {
                "schemaVersion": 1,
                "method": method,
                "status": "initialized",
                "iteration": 0,
                "currentCandidateId": "pi-initial-v1",
                "history": [],
                "updatedAt": utc_now(),
            })
        return read_json(state_path)

    def validate_candidate(self, candidate, candidates_root, refresh=False):
        command = [sys.executable, str(VALIDATE_SCRIPT), str(candidate), "--candidates-root", str(candidates_root)]
        if refresh:
            command.append("--refresh-hashes")
        subprocess.run(command, cwd=str(PROJECT_ROOT), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def create_child(self, method, parent_id, child_id, allowed_components=None):
        root = self.candidate_root(method)
        parent = root / parent_id
        child = root / child_id
        if child.exists():
            return child
        shutil.copytree(str(parent), str(child))
        (child / "proposal.json").unlink(missing_ok=True)
        manifest_path = child / "manifest.json"
        manifest = read_json(manifest_path)
        manifest["harnessId"] = child_id
        manifest["parentId"] = parent_id
        manifest["createdOn"] = DATE
        manifest["status"] = "draft"
        manifest["allowedMutations"] = allowed_components or ["S"]
        manifest["notes"] = "Generated by {} from {}.".format(method, parent_id)
        write_json(manifest_path, manifest)
        return child

    def task_case(self, task):
        case = self.evaluator_cases[task["evaluatorHandle"]]
        private = case["privatePayload"]
        return {
            "golden": PROJECT_ROOT / self.dataset["evaluatorRoot"] / private["goldenWorkbookPath"],
            "answerPosition": private["answerPosition"],
        }

    def actor_prompt(self, task):
        return """Complete SpreadsheetBench task {task_id}.

Instruction:
{instruction}

Files in the current workspace:
- workbook.xlsx: input workbook

Required deliverable:
- Save the completed workbook as output.xlsx in the current workspace.

Environment contract:
- Use python with openpyxl for workbook inspection and editing.
- Inspect workbook sheet names, dimensions, values, formulas, and relevant styles before editing.
- Preserve unrelated sheets, cells, formulas, and formatting.
- No spreadsheet recalculation engine is installed, and evaluation reads cached cell values.
- Do not create or replace cells with formulas: formulas written by openpyxl have no cached result and will be scored as blank.
- Compute requested results in Python, write concrete Excel-compatible values, and set number formats separately when formatting matters.
- Preserve unrelated formulas already present in the input workbook without rewriting them.
- Verify that output.xlsx exists and can be reopened before finishing.
- Do not access files outside this task workspace.
""".format(task_id=task["id"], instruction=task["instruction"])

    def candidate_runtime(self, candidate, output_dir, task, base_system_prompt, base_prompt):
        configs = {}
        roots = {}
        for component, filename in COMPONENT_FILES.items():
            roots[component] = candidate / "components" / component
            configs[component] = read_json(roots[component] / filename)

        prompt_config = configs["P"]
        replacements = {"{{TASK_ID}}": task["id"], "{{TASK_TEXT}}": task["instruction"]}
        context_parts = []
        for template in prompt_config.get("contextTemplates") or []:
            rendered = str(template)
            for key, value in replacements.items():
                rendered = rendered.replace(key, value)
            context_parts.append(rendered)
        prompt = "\n\n".join(context_parts + [base_prompt]) if context_parts else base_prompt
        system_parts = [base_system_prompt]
        if prompt_config.get("appendSystemPrompt"):
            system_parts.append(str(prompt_config["appendSystemPrompt"]))
        guidelines = prompt_config.get("promptGuidelines") or []
        if guidelines:
            system_parts.append("Candidate prompt guidelines:\n- " + "\n- ".join(map(str, guidelines)))
        append_system_prompt = "\n\n".join(system_parts)

        tools = configs["T"].get("activeTools") or ["read", "bash", "edit", "write"]
        allowed_tools = {"read", "bash", "edit", "write", "grep", "find", "ls"}
        if not set(tools).issubset(allowed_tools):
            raise ValueError("candidate requested unsupported tools: {}".format(sorted(set(tools) - allowed_tools)))

        skills = []
        for relative in configs["S"].get("skillPaths") or []:
            path = (roots["S"] / relative).resolve()
            path.relative_to(roots["S"].resolve())
            skills.append(path)
        extensions = [PI_EXTENSION]
        for relative in configs["W"].get("extensions") or []:
            path = (roots["W"] / relative).resolve()
            path.relative_to(roots["W"].resolve())
            extensions.append(path)

        agent_dir = output_dir / "pi-agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).with_name("pi-models.json"), agent_dir / "models.json")
        settings = read_json(Path(__file__).with_name("pi-settings.json"))
        retry = configs["W"].get("retry") or {}
        settings["retry"] = {key: value for key, value in retry.items() if key in ("enabled", "maxRetries", "baseDelayMs", "maxAgentDelayMs") and value != "inherit-pi-default"}
        loop = configs["L"]
        settings["steeringMode"] = loop.get("steeringMode", "all")
        settings["followUpMode"] = loop.get("followUpMode", "all")
        compaction = loop.get("compaction") or {}
        if compaction.get("mode") != "inherit-pi-default":
            settings["compaction"] = {key: value for key, value in compaction.items() if key in ("enabled", "reserveTokens", "keepRecentTokens")}
        write_json(agent_dir / "settings.json", settings)

        max_turns = int(loop.get("maxTurns") or self.training["maxActorTurns"])
        loop_guard = output_dir / "loop-guard.ts"
        loop_guard.write_text(
            'export default function (pi: any) {\n'
            '  pi.on("turn_start", (event, ctx) => { if (event.turnIndex >= %d) ctx.abort(); });\n'
            '}\n' % max_turns,
            encoding="utf-8",
        )
        extensions.append(loop_guard)
        return {"configs": configs, "agentDir": agent_dir, "prompt": prompt, "appendSystemPrompt": append_system_prompt,
                "customSystemPrompt": prompt_config.get("customPrompt") if prompt_config.get("mode") != "inherit-pi-default" else None,
                "tools": tools, "skills": skills, "extensions": extensions}

    def run_rollout(self, task, candidate, model_role, output_dir, attempt=1):
        result_path = output_dir / "result.json"
        if result_path.exists():
            result = read_json(result_path)
            trace = result.get("trace") or {}
            events_path = output_dir / "events.jsonl"
            if "semanticActions" not in trace and events_path.exists():
                trace["semanticActions"] = pi_trace_actions(events_path, "spreadsheetbench")
                trace["semanticActionVersion"] = "semantic-actions-v1"
                result["trace"] = trace
                write_json(result_path, result)
            return result
        self.ensure_runtime()
        output_dir.mkdir(parents=True, exist_ok=True)
        workspace = output_dir / "workspace"
        if workspace.exists():
            shutil.rmtree(str(workspace))
        workspace.mkdir(parents=True)
        source = PROJECT_ROOT / self.dataset["assetRoot"] / task["assets"][0]["sourcePath"].replace("../assets/", "")
        shutil.copy2(source, workspace / "workbook.xlsx")
        prompt = self.actor_prompt(task)
        if model_role == "teacher":
            prompt = render_prompt("sft/teacher-rollout.md", {
                "TASK_ID": task["id"],
                "TASK_TEXT": task["instruction"],
                "PUBLIC_INPUTS": "workbook.xlsx",
                "OUTPUT_REQUIREMENTS": "Save the completed workbook as output.xlsx.",
                "WORKSPACE_POLICY": "the current task workspace only",
            }) + "\n\n" + prompt
        system_prompt = render_prompt("common/actor-system.md", {
            "BENCHMARK_NAME": "SpreadsheetBench",
            "WORKSPACE_POLICY": "the current task workspace only",
        })
        runtime = self.candidate_runtime(candidate, output_dir, task, system_prompt, prompt)
        prompt = runtime["prompt"]
        system_prompt = runtime["appendSystemPrompt"]
        (output_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        (output_dir / "system-prompt.txt").write_text(system_prompt + "\n", encoding="utf-8")
        write_json(output_dir / "candidate-runtime.json", {key: value for key, value in runtime["configs"].items()})
        model = self.config["models"][model_role]
        events_path = output_dir / "events.jsonl"
        stderr_path = output_dir / "stderr.log"
        command = [
            str(self.node), str(self.pi_cli),
            "--mode", "json",
            "--provider", model["provider"],
            "--model", model["model"],
            "--thinking", "off",
            "--tools", ",".join(runtime["tools"]),
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates", "--no-context-files", "--no-session", "--approve",
        ]
        for extension in runtime["extensions"]:
            command.extend(["--extension", str(extension)])
        for skill in runtime["skills"]:
            command.extend(["--skill", str(skill)])
        if runtime["customSystemPrompt"]:
            command.extend(["--system-prompt", str(runtime["customSystemPrompt"])])
        command.extend(["--append-system-prompt", system_prompt, prompt])
        write_json(output_dir / "command.json", {
            "argv": command[:command.index("--append-system-prompt")] + ["--append-system-prompt", "<stored in system-prompt.txt>", "<stored in prompt.txt>"],
            "cwd": str(workspace),
            "modelRole": model_role,
            "attempt": attempt,
        })
        env = os.environ.copy()
        env["PI_CODING_AGENT_DIR"] = str(runtime["agentDir"])
        env["PATH"] = str(self.node.parent) + ":" + env.get("PATH", "")
        env["HTTP_PROXY"] = "http://127.0.0.1:9"
        env["HTTPS_PROXY"] = "http://127.0.0.1:9"
        env["http_proxy"] = env["HTTP_PROXY"]
        env["https_proxy"] = env["HTTPS_PROXY"]
        configured_base_url = self.config["models"][model_role].get("baseUrl")
        allowed_host = urlparse(configured_base_url).hostname if configured_base_url else None
        if not allowed_host:
            allowed_host = "localhost"
        env["NO_PROXY"] = allowed_host + ",localhost,127.0.0.1"
        env["no_proxy"] = env["NO_PROXY"]
        started = utc_now()
        start_time = time.time()
        self.event("rollout_started", taskId=task["id"], role=model_role, path=str(output_dir))
        with events_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
            try:
                completed = subprocess.run(
                    command,
                    cwd=str(workspace),
                    env=env,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=1800,
                )
                return_code = completed.returncode
                error = None
            except subprocess.TimeoutExpired:
                return_code = 124
                error = "timeout"
        trace = parse_events(events_path, workspace)
        case = self.task_case(task)
        score = evaluate_workbook(workspace / "output.xlsx", case["golden"], case["answerPosition"])
        result = {
            "schemaVersion": 1,
            "taskId": task["id"],
            "role": model_role,
            "candidateId": read_json(candidate / "manifest.json")["harnessId"],
            "attempt": attempt,
            "startedAt": started,
            "completedAt": utc_now(),
            "elapsedSeconds": round(time.time() - start_time, 3),
            "returnCode": return_code,
            "error": error,
            "inputSha256": sha256_file(workspace / "workbook.xlsx"),
            "outputSha256": sha256_file(workspace / "output.xlsx") if (workspace / "output.xlsx").exists() else None,
            "score": score,
            "trace": trace,
        }
        write_json(result_path, result)
        self.event("rollout_completed", taskId=task["id"], role=model_role, path=str(output_dir), score=score["accuracy"])
        return result

    def run_task_set(self, tasks, candidate, model_role, output_root):
        output_root.mkdir(parents=True, exist_ok=True)
        results = []
        concurrency = int(self.training["actorConcurrency"])
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {}
            for task in tasks:
                task_dir = output_root / task["id"]
                future = executor.submit(self.run_rollout, task, candidate, model_role, task_dir)
                futures[future] = task["id"]
            for future in concurrent.futures.as_completed(futures):
                task_id = futures[future]
                try:
                    results.append(future.result())
                except Exception as error:
                    self.event("rollout_crashed", taskId=task_id, role=model_role, error=str(error))
                    raise
        results.sort(key=lambda item: item["taskId"])
        summary = self.summarize_results(results)
        write_json(output_root / "summary.json", summary)
        return results

    def summarize_results(self, results, teacher_results=None):
        if not results:
            return {"count": 0, "meanAccuracy": 0.0, "hardSuccessRate": 0.0, "meanNed": None}
        ned_values = []
        if teacher_results:
            teacher_by_id = {item["taskId"]: item for item in teacher_results if item["score"]["hardSuccess"]}
            for item in results:
                teacher = teacher_by_id.get(item["taskId"])
                if teacher:
                    student_actions = item["trace"].get("semanticActions") or []
                    teacher_actions = teacher["trace"].get("semanticActions") or []
                    if student_actions and teacher_actions:
                        ned_values.append(semantic_ned(student_actions, teacher_actions))
        return {
            "count": len(results),
            "meanAccuracy": sum(item["score"]["accuracy"] for item in results) / len(results),
            "hardSuccessRate": sum(item["score"]["hardSuccess"] for item in results) / float(len(results)),
            "meanNed": sum(ned_values) / len(ned_values) if ned_values else None,
            "nedCount": len(ned_values),
            "nedVersion": "semantic-actions-v1" if ned_values else None,
            "totalInputTokens": sum(item["trace"]["usage"]["input"] for item in results),
            "totalOutputTokens": sum(item["trace"]["usage"]["output"] for item in results),
            "reportedCost": sum(item["trace"]["usage"]["cost"] for item in results),
        }

    def collect_teachers(self):
        candidate_root = self.candidate_root("sft_only")
        self.initialize_arm("sft_only")
        candidate = candidate_root / "pi-initial-v1"
        all_summaries = {}
        for split in ("train", "validation"):
            split_root = self.output_root / "runs" / "shared" / "teacher" / split
            selected = []
            for task in self.tasks[split]:
                chosen_path = split_root / task["id"] / "selected.json"
                if chosen_path.exists():
                    selected.append(read_json(chosen_path))
                    continue
                attempts = []
                for attempt in range(1, int(self.training["teacherAttempts"]) + 1):
                    result = self.run_rollout(task, candidate, "teacher", split_root / task["id"] / ("attempt-{}".format(attempt)), attempt)
                    attempts.append(result)
                    if result["score"]["hardSuccess"]:
                        break
                chosen = sorted(attempts, key=lambda item: (item["score"]["hardSuccess"], item["score"]["accuracy"]), reverse=True)[0]
                write_json(chosen_path, chosen)
                selected.append(chosen)
            summary = self.summarize_results(selected)
            write_json(split_root / "summary.json", summary)
            all_summaries[split] = summary
        self.event("teacher_collection_completed", summaries=all_summaries)

    def selected_teachers(self, split):
        root = self.output_root / "runs" / "shared" / "teacher" / split
        return [read_json(root / task["id"] / "selected.json") for task in self.tasks[split]]

    def call_modifier(self, stage, system_prompt, user_prompt, output_dir, validator):
        output_dir.mkdir(parents=True, exist_ok=True)
        parsed_path = output_dir / "parsed.json"
        if parsed_path.exists():
            return read_json(parsed_path)
        model = self.config["models"]["modifier"]
        api_key = os.environ.get(model["apiKeyEnv"])
        if not api_key:
            raise RuntimeError("missing {}".format(model["apiKeyEnv"]))
        (output_dir / "system-prompt.txt").write_text(system_prompt + "\n", encoding="utf-8")
        (output_dir / "user-prompt.txt").write_text(user_prompt + "\n", encoding="utf-8")
        last_error = None
        for attempt in range(1, int(self.training["modifierAttempts"]) + 1):
            request_body = {
                "model": model["model"],
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                "max_tokens": 8192,
                "stream": False,
            }
            if last_error:
                request_body["messages"].append({"role": "user", "content": "Your previous output was invalid: {}. Return corrected JSON only.".format(last_error)})
            write_json(output_dir / ("request-{}.json".format(attempt)), {**request_body, "apiKey": "<redacted>"})
            started = time.time()
            response = requests.post(
                model["baseUrl"].rstrip("/") + "/chat/completions",
                headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
                json=request_body,
                timeout=(20, 900),
            )
            raw_path = output_dir / ("response-{}.json".format(attempt))
            raw_path.write_text(response.text, encoding="utf-8")
            self.event("modifier_call", stage=stage, attempt=attempt, status=response.status_code,
                       elapsedSeconds=round(time.time() - started, 3), path=str(output_dir))
            response.raise_for_status()
            payload = response.json()
            content = payload["choices"][0]["message"].get("content") or ""
            try:
                parsed = self.extract_json(content)
                validator(parsed)
                write_json(parsed_path, parsed)
                write_json(output_dir / "usage.json", payload.get("usage") or {})
                return parsed
            except Exception as error:
                last_error = str(error)
        raise ValueError("modifier failed to return valid JSON: {}".format(last_error))

    def extract_json(self, content):
        content = content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
        try:
            return json.loads(content)
        except Exception:
            start = content.find("{")
            end = content.rfind("}")
            if start >= 0 and end > start:
                return json.loads(content[start:end + 1])
            raise

    def validate_diagnosis(self, value, kind):
        if isinstance(value, dict) and "schemaVersion" not in value:
            value["schemaVersion"] = 1
        if not isinstance(value, dict) or value.get("schemaVersion") != 1:
            raise ValueError("invalid {} schemaVersion".format(kind))

    def validate_patch(self, value):
        if not isinstance(value, dict) or value.get("schemaVersion") != 1:
            raise ValueError("invalid patch schemaVersion")
        if value.get("decision") not in ("patch", "no_change") or value.get("targetComponent") != "S":
            raise ValueError("invalid Skill patch decision or target")
        operations = value.get("operations")
        if not isinstance(operations, list):
            raise ValueError("patch operations must be a list")
        if value["decision"] == "patch" and not operations:
            raise ValueError("patch decision requires operations")
        if value["decision"] == "no_change" and operations:
            raise ValueError("no_change requires empty operations")

    def apply_skill_patch(self, candidate, patch):
        if patch["decision"] == "no_change":
            return
        component_root = (candidate / "components" / "S").resolve()
        for operation in patch["operations"]:
            relative = Path(operation["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unsafe patch path: {}".format(relative))
            target = (component_root / relative).resolve()
            target.relative_to(component_root)
            expected = operation.get("expectedSha256")
            if operation["op"] == "delete" and not target.exists():
                if operation.get("content") is not None:
                    raise ValueError("invalid delete operation for {}".format(relative))
                continue
            if target.exists():
                actual = sha256_file(target)
                content = operation.get("content")
                if operation["op"] == "write" and isinstance(content, str):
                    content_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
                    if actual == content_sha256:
                        continue
                if expected != actual:
                    raise ValueError("sha256 precondition failed for {}".format(relative))
            elif expected is not None:
                raise ValueError("new file must use null expectedSha256: {}".format(relative))
            if operation["op"] == "delete":
                if not target.exists() or operation.get("content") is not None:
                    raise ValueError("invalid delete operation for {}".format(relative))
                target.unlink()
            elif operation["op"] == "write":
                if not isinstance(operation.get("content"), str):
                    raise ValueError("write requires string content")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(operation["content"], encoding="utf-8")
            else:
                raise ValueError("unknown operation")

    def component_files(self, candidate, components=("S",)):
        result = []
        for component in components:
            root = candidate / "components" / component
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    result.append({"component": component, "path": path.relative_to(root).as_posix(),
                                   "sha256": sha256_file(path), "content": path.read_text(encoding="utf-8")})
        return result

    def validate_full_patch(self, value, allowed_components):
        if not isinstance(value, dict) or value.get("schemaVersion") != 1:
            raise ValueError("invalid full patch schemaVersion")
        if value.get("decision") not in ("patch", "no_change"):
            raise ValueError("invalid full patch decision")
        target = value.get("targetComponent")
        if value["decision"] == "patch" and target not in allowed_components:
            raise ValueError("target component is not allowed: {}".format(target))
        if value["decision"] == "no_change" and target != "none":
            raise ValueError("no_change must target none")
        operations = value.get("operations")
        if not isinstance(operations, list) or (value["decision"] == "patch" and not operations):
            raise ValueError("invalid full patch operations")

    def apply_full_patch(self, candidate, patch):
        if patch["decision"] == "no_change":
            return
        component = patch["targetComponent"]
        component_root = (candidate / "components" / component).resolve()
        for operation in patch["operations"]:
            relative = Path(operation["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unsafe patch path: {}".format(relative))
            target = (component_root / relative).resolve()
            target.relative_to(component_root)
            expected = operation.get("expectedSha256")
            if operation["op"] == "delete" and not target.exists():
                if operation.get("content") is not None:
                    raise ValueError("invalid full patch operation")
                continue
            if target.exists():
                actual = sha256_file(target)
                content = operation.get("content")
                if operation["op"] == "write" and isinstance(content, str):
                    content_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
                    if actual == content_sha256:
                        continue
                if expected != actual:
                    raise ValueError("sha256 precondition failed for {}".format(relative))
            if not target.exists() and expected is not None:
                raise ValueError("new file must use null expectedSha256: {}".format(relative))
            if operation["op"] == "delete":
                target.unlink()
            elif operation["op"] == "write" and isinstance(operation.get("content"), str):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(operation["content"], encoding="utf-8")
            else:
                raise ValueError("invalid full patch operation")

    def modifier_system(self, schema_name, allowed_components="S"):
        schema = read_json(PROMPT_ROOT / "schemas" / schema_name)
        return render_prompt("common/modifier-system.md", {
            "TRAIN_SPLIT_NAME": "SpreadsheetBench train",
            "SELECTION_SPLIT_NAME": "SpreadsheetBench validation",
            "ALLOWED_COMPONENTS": allowed_components,
            "OUTPUT_SCHEMA": schema_name + "\n\n" + json_text(schema),
        })

    def train_sft(self):
        state = self.initialize_arm("sft_only")
        train_teachers = {item["taskId"]: item for item in self.selected_teachers("train")}
        val_teachers = self.selected_teachers("validation")
        ordered = self.tasks["train"]
        batches = [ordered[index:index + int(self.training["batchSize"])] for index in range(0, len(ordered), int(self.training["batchSize"]))]
        for iteration, batch in enumerate(batches, 1):
            if iteration <= state["iteration"]:
                continue
            parent_id = state["currentCandidateId"]
            parent = self.candidate_root("sft_only") / parent_id
            iteration_root = self.output_root / "runs" / "sft_only" / "iterations" / "{:02d}".format(iteration)
            student_results = self.run_task_set(batch, parent, "actor", iteration_root / "train-rollouts")
            diagnoses = []
            for task, student in zip(sorted(batch, key=lambda item: item["id"]), student_results):
                teacher = train_teachers[task["id"]]
                diagnosis_dir = iteration_root / "diagnoses" / task["id"]
                if not teacher["score"]["hardSuccess"]:
                    write_json(diagnosis_dir / "skipped.json", {
                        "schemaVersion": 1,
                        "taskId": task["id"],
                        "reason": "No correct teacher trajectory was obtained within the configured attempt budget.",
                        "teacherScore": teacher["score"],
                    })
                    continue
                student_actions = student["trace"].get("semanticActions") or []
                teacher_actions = teacher["trace"].get("semanticActions") or []
                alignment = {
                    "ned": semantic_ned(student_actions, teacher_actions),
                    "nedVersion": "semantic-actions-v1",
                    "studentActions": student_actions,
                    "teacherActions": teacher_actions,
                }
                user_prompt = render_prompt("sft/trace-diagnosis.md", {
                    "TASK_ID": task["id"], "SUPERVISION_CONDITION": "correct", "TASK_TEXT": task["instruction"],
                    "CURRENT_SKILL": json_text(self.component_files(parent)),
                    "STUDENT_TRACE": json_text(student["trace"]["events"]),
                    "TEACHER_TRACE": json_text(teacher["trace"]["events"]),
                    "TRAJECTORY_ALIGNMENT": json_text(alignment),
                    "PUBLIC_EVALUATOR_RESULT": json_text(student["score"]),
                })
                diagnoses.append(self.call_modifier(
                    "sft_diagnosis", self.modifier_system("sft-trace-diagnosis.schema.json"),
                    user_prompt, diagnosis_dir, lambda value: self.validate_diagnosis(value, "sft diagnosis")))
            child_id = "sft-iter-{:02d}".format(iteration)
            child = self.create_child("sft_only", parent_id, child_id)
            patch_prompt = render_prompt("sft/skill-patch.md", {
                "PARENT_HARNESS_ID": parent_id,
                "CURRENT_SKILL_FILES": json_text(self.component_files(parent)),
                "BATCH_DIAGNOSES": json_text(diagnoses),
                "MOMENTUM_MEMORY": "not enabled in the v1 main run",
                "ALLOWED_SKILL_ROOT": "components/S",
            })
            patch = self.call_modifier("sft_patch", self.modifier_system("sft-skill-patch.schema.json"),
                                       patch_prompt, iteration_root / "patch", self.validate_patch)
            write_json(child / "proposal.json", patch)
            self.apply_skill_patch(child, patch)
            self.validate_candidate(child, self.candidate_root("sft_only"), refresh=True)
            child_results = self.run_task_set(self.tasks["validation"], child, "actor", iteration_root / "selection" / child_id)
            child_summary = self.summarize_results(child_results, val_teachers)
            write_json(iteration_root / "selection" / child_id / "summary-with-ned.json", child_summary)
            parent_summary_path = self.output_root / "runs" / "sft_only" / "selection-cache" / (parent_id + ".json")
            if parent_summary_path.exists():
                parent_summary = read_json(parent_summary_path)
            else:
                parent_results = self.run_task_set(self.tasks["validation"], parent, "actor",
                                                   self.output_root / "runs" / "sft_only" / "selection" / parent_id)
                parent_summary = self.summarize_results(parent_results, val_teachers)
                write_json(parent_summary_path, parent_summary)
            write_json(self.output_root / "runs" / "sft_only" / "selection-cache" / (child_id + ".json"), child_summary)
            accepted = child_summary["meanNed"] is not None and parent_summary["meanNed"] is not None and child_summary["meanNed"] < parent_summary["meanNed"]
            decision = {"iteration": iteration, "parent": parent_id, "child": child_id, "accepted": accepted,
                        "objective": "meanNed", "parentSummary": parent_summary, "childSummary": child_summary}
            write_json(iteration_root / "acceptance.json", decision)
            manifest = read_json(child / "manifest.json")
            manifest["status"] = "accepted" if accepted else "rejected"
            write_json(child / "manifest.json", manifest)
            state["iteration"] = iteration
            state["currentCandidateId"] = child_id if accepted else parent_id
            state["history"].append(decision)
            state["status"] = "training"
            state["updatedAt"] = utc_now()
            write_json(self.output_root / "checkpoints" / "sft_only.json", state)
            self.event("iteration_completed", method="sft_only", **decision)
        state["status"] = "trained"
        state["updatedAt"] = utc_now()
        write_json(self.output_root / "checkpoints" / "sft_only.json", state)

    def train_rl(self, method="rl_only", mode="skill"):
        state = self.initialize_arm(method)
        ordered = self.tasks["train"]
        batches = [ordered[index:index + int(self.training["batchSize"])] for index in range(0, len(ordered), int(self.training["batchSize"]))]
        for iteration, batch in enumerate(batches, 1):
            if iteration <= state["iteration"]:
                continue
            parent_id = state["currentCandidateId"]
            parent = self.candidate_root(method) / parent_id
            iteration_root = self.output_root / "runs" / method / "iterations" / "{:02d}".format(iteration)
            allowed_components = ["S"] if mode == "skill" or (mode == "staged" and iteration <= 5) else ["P", "S", "T", "W", "L"]
            train_results = self.run_task_set(batch, parent, "actor", iteration_root / "train-rollouts")
            diagnosis_prompt = render_prompt("rl/reward-diagnosis.md", {
                "PARENT_HARNESS_ID": parent_id,
                "REWARD_CONTRACT": "Primary reward is cell_accuracy in [0,1]. hard_success is reported separately. No teacher similarity term.",
                "TRAIN_BATCH_RESULTS": json_text([{"taskId": item["taskId"], "score": item["score"]} for item in train_results]),
                "OBSERVABLE_TRACES": json_text([{"taskId": item["taskId"], "events": item["trace"]["events"]} for item in train_results]),
                "HARNESS_COMPONENT_SUMMARIES": json_text(self.component_files(parent, allowed_components)),
                "COST_SUMMARY": json_text(self.summarize_results(train_results)),
            })
            diagnosis = self.call_modifier("rl_diagnosis", self.modifier_system("rl-reward-diagnosis.schema.json", ",".join(allowed_components)),
                                           diagnosis_prompt, iteration_root / "diagnosis",
                                           lambda value: self.validate_diagnosis(value, "rl diagnosis"))
            child_id = "{}-iter-{:02d}".format(method.replace("_", "-"), iteration)
            child = self.create_child(method, parent_id, child_id, allowed_components)
            if allowed_components == ["S"]:
                patch_prompt = render_prompt("rl/skill-patch.md", {
                    "PARENT_HARNESS_ID": parent_id, "REWARD_CONTRACT": "Maximize mean cell_accuracy; hard_success is secondary. No teacher similarity term.",
                    "CURRENT_SKILL_FILES": json_text(self.component_files(parent)), "REWARD_DIAGNOSIS": json_text(diagnosis),
                    "PATCH_HISTORY": json_text(state["history"]), "ALLOWED_SKILL_ROOT": "components/S",
                })
                patch = self.call_modifier("rl_patch", self.modifier_system("sft-skill-patch.schema.json"), patch_prompt,
                                           iteration_root / "patch", self.validate_patch)
                self.apply_skill_patch(child, patch)
            else:
                patch_prompt = render_prompt("rl/full-harness-patch.md", {
                    "PARENT_HARNESS_ID": parent_id, "ALLOWED_COMPONENTS": ",".join(allowed_components),
                    "REWARD_CONTRACT": "Maximize mean cell_accuracy; hard_success is secondary. No teacher similarity term.",
                    "COMPONENT_FILES": json_text(self.component_files(parent, allowed_components)),
                    "REWARD_DIAGNOSIS": json_text(diagnosis), "PATCH_HISTORY": json_text(state["history"]),
                    "COMPONENT_ROOTS": json_text({component: "components/{}".format(component) for component in allowed_components}),
                })
                patch = self.call_modifier("rl_full_patch", self.modifier_system("rl-harness-patch.schema.json", ",".join(allowed_components)),
                                           patch_prompt, iteration_root / "patch",
                                           lambda value: self.validate_full_patch(value, allowed_components))
                self.apply_full_patch(child, patch)
            write_json(child / "proposal.json", patch)
            self.validate_candidate(child, self.candidate_root(method), refresh=True)
            child_results = self.run_task_set(self.tasks["validation"], child, "actor", iteration_root / "selection" / child_id)
            child_summary = self.summarize_results(child_results)
            parent_summary_path = self.output_root / "runs" / method / "selection-cache" / (parent_id + ".json")
            if parent_summary_path.exists():
                parent_summary = read_json(parent_summary_path)
            else:
                parent_results = self.run_task_set(self.tasks["validation"], parent, "actor",
                                                   self.output_root / "runs" / method / "selection" / parent_id)
                parent_summary = self.summarize_results(parent_results)
                write_json(parent_summary_path, parent_summary)
            write_json(self.output_root / "runs" / method / "selection-cache" / (child_id + ".json"), child_summary)
            accepted = child_summary["meanAccuracy"] > parent_summary["meanAccuracy"]
            decision = {"iteration": iteration, "parent": parent_id, "child": child_id, "accepted": accepted,
                        "objective": "meanAccuracy", "parentSummary": parent_summary, "childSummary": child_summary}
            write_json(iteration_root / "acceptance.json", decision)
            manifest = read_json(child / "manifest.json")
            manifest["status"] = "accepted" if accepted else "rejected"
            write_json(child / "manifest.json", manifest)
            state["iteration"] = iteration
            state["currentCandidateId"] = child_id if accepted else parent_id
            state["history"].append(decision)
            state["status"] = "training"
            state["updatedAt"] = utc_now()
            write_json(self.output_root / "checkpoints" / (method + ".json"), state)
            self.event("iteration_completed", method=method, **decision)
        state["status"] = "trained"
        state["updatedAt"] = utc_now()
        write_json(self.output_root / "checkpoints" / (method + ".json"), state)

    def train_rl_full(self):
        self.train_rl("rl_full", "full")

    def train_rl_skill_then_full(self):
        self.train_rl("rl_skill_then_full", "staged")

    def evaluate_final(self):
        initial_candidate = self.candidate_root("sft_only") / "pi-initial-v1"
        initial_results = self.run_task_set(
            self.tasks["test"], initial_candidate, "actor",
            self.output_root / "runs" / "shared" / "final-test" / "pi-initial-v1",
        )
        summaries = {"initial": {**self.summarize_results(initial_results), "candidateId": "pi-initial-v1"}}
        for method in ("sft_only", "rl_only", "rl_full", "rl_skill_then_full"):
            state = self.initialize_arm(method)
            candidate = self.candidate_root(method) / state["currentCandidateId"]
            results = self.run_task_set(self.tasks["test"], candidate, "actor",
                                       self.output_root / "runs" / method / "final-test" / state["currentCandidateId"])
            summary = self.summarize_results(results)
            summary["candidateId"] = state["currentCandidateId"]
            write_json(self.output_root / "runs" / method / "final-test-summary.json", summary)
            summaries[method] = summary
        write_json(self.output_root / "artifacts" / "final-comparison.json", summaries)
        self.event("final_evaluation_completed", summaries=summaries)

    def resume_final(self):
        self.prepare()
        self.ensure_runtime()
        manifest_path = self.output_root / "manifests" / "experiment.json"
        manifest = read_json(manifest_path)
        manifest["status"] = "running"
        manifest["phase"] = "final_evaluation"
        manifest["resumedAt"] = utc_now()
        manifest.pop("completedAt", None)
        manifest.pop("failedArm", None)
        manifest.pop("failedPhase", None)
        manifest.pop("failure", None)
        write_json(manifest_path, manifest)
        self.event("final_evaluation_resumed")
        try:
            self.evaluate_final()
        except Exception as error:
            manifest = read_json(manifest_path)
            manifest["status"] = "failed"
            manifest["failedPhase"] = "final_evaluation"
            manifest["failure"] = str(error)
            manifest["failedAt"] = utc_now()
            write_json(manifest_path, manifest)
            self.event("final_evaluation_failed", error=str(error))
            raise
        manifest = read_json(manifest_path)
        manifest["status"] = "completed"
        manifest["phase"] = "completed"
        manifest["completedAt"] = utc_now()
        write_json(manifest_path, manifest)
        self.event("experiment_completed", executionMode=manifest.get("executionMode"), resumedFinal=True)

    def baseline(self):
        self.initialize_arm("sft_only")
        candidate = self.candidate_root("sft_only") / "pi-initial-v1"
        results = self.run_task_set(self.tasks["validation"], candidate, "actor",
                                   self.output_root / "runs" / "shared" / "baseline" / "validation")
        write_json(self.output_root / "runs" / "shared" / "baseline" / "validation-summary.json",
                   self.summarize_results(results))

    def status(self):
        result = {"experiment": self.config["experimentId"], "outputRoot": str(self.output_root)}
        for method in ("sft_only", "rl_only", "rl_full", "rl_skill_then_full"):
            path = self.output_root / "checkpoints" / (method + ".json")
            result[method] = read_json(path) if path.exists() else {"status": "not_started"}
        teacher_summaries = {}
        for split in ("train", "validation"):
            path = self.output_root / "runs" / "shared" / "teacher" / split / "summary.json"
            if path.exists():
                teacher_summaries[split] = read_json(path)
        result["teachers"] = teacher_summaries
        comparison = self.output_root / "artifacts" / "final-comparison.json"
        if comparison.exists():
            result["final"] = read_json(comparison)
        print(json.dumps(result, ensure_ascii=False, indent=2))

    def run_all(self):
        self.prepare()
        self.ensure_runtime()
        manifest_path = self.output_root / "manifests" / "experiment.json"
        manifest = read_json(manifest_path)
        manifest["status"] = "running"
        manifest["startedAt"] = manifest.get("startedAt") or utc_now()
        write_json(manifest_path, manifest)
        self.collect_teachers()
        self.baseline()
        self.train_sft()
        self.train_rl()
        self.evaluate_final()
        manifest = read_json(manifest_path)
        manifest["status"] = "completed"
        manifest["completedAt"] = utc_now()
        write_json(manifest_path, manifest)
        self.event("experiment_completed")

    def run_parallel(self):
        self.prepare()
        self.ensure_runtime()
        manifest_path = self.output_root / "manifests" / "experiment.json"
        manifest = read_json(manifest_path)
        manifest["status"] = "running"
        manifest["executionMode"] = "parallel_arms"
        manifest.pop("failedArm", None)
        manifest.pop("failure", None)
        manifest["startedAt"] = manifest.get("startedAt") or utc_now()
        write_json(manifest_path, manifest)

        def run_sft_arm():
            self.event("arm_started", method="sft_only")
            self.collect_teachers()
            self.train_sft()
            self.event("arm_completed", method="sft_only")

        def run_rl_arm():
            self.event("arm_started", method="rl_only")
            self.train_rl()
            self.event("arm_completed", method="rl_only")

        def run_rl_full_arm():
            self.event("arm_started", method="rl_full")
            self.train_rl_full()
            self.event("arm_completed", method="rl_full")

        def run_rl_skill_then_full_arm():
            self.event("arm_started", method="rl_skill_then_full")
            self.train_rl_skill_then_full()
            self.event("arm_completed", method="rl_skill_then_full")

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                executor.submit(run_sft_arm): "sft_only",
                executor.submit(run_rl_arm): "rl_only",
                executor.submit(run_rl_full_arm): "rl_full",
                executor.submit(run_rl_skill_then_full_arm): "rl_skill_then_full",
            }
            for future in concurrent.futures.as_completed(futures):
                method = futures[future]
                try:
                    future.result()
                except Exception as error:
                    self.event("arm_crashed", method=method, error=str(error))
                    manifest = read_json(manifest_path)
                    manifest["status"] = "failed"
                    manifest["failedArm"] = method
                    manifest["failure"] = str(error)
                    write_json(manifest_path, manifest)
                    raise

        self.baseline()
        self.evaluate_final()
        manifest = read_json(manifest_path)
        manifest["status"] = "completed"
        manifest["completedAt"] = utc_now()
        write_json(manifest_path, manifest)
        self.event("experiment_completed", executionMode="parallel_arms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "collect-teachers", "baseline", "train-sft", "train-rl", "train-rl-full", "train-rl-skill-then-full", "evaluate-final", "resume-final", "run-all", "run-parallel", "status"])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    experiment = Experiment(args.config)
    commands = {
        "prepare": experiment.prepare,
        "collect-teachers": experiment.collect_teachers,
        "baseline": experiment.baseline,
        "train-sft": experiment.train_sft,
        "train-rl": experiment.train_rl,
        "train-rl-full": experiment.train_rl_full,
        "train-rl-skill-then-full": experiment.train_rl_skill_then_full,
        "evaluate-final": experiment.evaluate_final,
        "resume-final": experiment.resume_final,
        "run-all": experiment.run_all,
        "run-parallel": experiment.run_parallel,
        "status": experiment.status,
    }
    commands[args.command]()


if __name__ == "__main__":
    main()
