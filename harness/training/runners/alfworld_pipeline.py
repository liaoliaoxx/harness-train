#!/usr/bin/env python3

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.training.runners import alfworld as base  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "harness" / "training" / "configs" / "alfworld-v1.json"
VALIDATE_SCRIPT = PROJECT_ROOT / "scripts" / "validate_harness.py"
COMPONENT_FILES = {
    "P": "prompt.json",
    "S": "skills.json",
    "T": "tools.json",
    "W": "middleware.json",
    "L": "loop.json",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".{}.tmp".format(os.getpid()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def stable_hash(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def safe_id(value):
    return stable_hash(value)[:16]


def extract_json(text):
    text = str(text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    try:
        return json.loads(text)
    except ValueError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def normalize_schema_version(value):
    if not isinstance(value, dict):
        return value
    normalized = dict(value)
    schema_version = normalized.get("schemaVersion")
    if isinstance(schema_version, str):
        try:
            numeric_version = float(schema_version)
        except ValueError:
            pass
        else:
            if numeric_version.is_integer():
                normalized["schemaVersion"] = int(numeric_version)
    return normalized

def normalize_diagnosis(value):
    normalized = normalize_schema_version(value)
    if not isinstance(normalized, dict):
        return normalized
    components = normalized.get("componentAttribution")
    if isinstance(components, dict):
        normalized["componentAttribution"] = [
            dict(attribution, component=component)
            if isinstance(attribution, dict)
            else {"component": component, "cause": str(attribution)}
            for component, attribution in components.items()
        ]
    return normalized

def call_json_model(
    model, system_prompt, user_prompt, output_dir, attempts=12, validator=None, normalizer=None
):
    output_dir = Path(output_dir)
    parsed_path = output_dir / "parsed.json"
    if parsed_path.is_file():
        parsed = read_json(parsed_path)
        if normalizer:
            parsed = normalizer(parsed)
        if validator:
            validator(parsed)
        write_json(parsed_path, parsed)
        return parsed
    output_dir.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get(model["apiKeyEnv"])
    if not api_key:
        raise RuntimeError("missing {}".format(model["apiKeyEnv"]))
    write_json(output_dir / "prompts.json", {"system": system_prompt, "user": user_prompt})
    last_error = None
    for attempt in range(1, attempts + 1):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if last_error:
            messages.append({
                "role": "user",
                "content": "Previous output was invalid: {}. Return corrected JSON only.".format(last_error),
            })
        payload = {"model": model["model"], "messages": messages, "max_tokens": 8192, "stream": False}
        request_value = urllib.request.Request(
            model["baseUrl"].rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request_value, timeout=900) as response:
                response_value = json.loads(response.read().decode("utf-8"))
            write_json(output_dir / "response-{:02d}.json".format(attempt), response_value)
            parsed = extract_json(response_value["choices"][0]["message"].get("content"))
            if normalizer:
                parsed = normalizer(parsed)
            if validator:
                validator(parsed)
            write_json(parsed_path, parsed)
            return parsed
        except Exception as error:
            status = error.code if isinstance(error, urllib.error.HTTPError) else None
            response_text = None
            retry_after = None
            if isinstance(error, urllib.error.HTTPError):
                response_text = error.read().decode("utf-8", errors="replace")[:4000]
                retry_after = error.headers.get("Retry-After")
            last_error = "{}: {}".format(type(error).__name__, error)
            write_json(output_dir / "error-{:02d}.json".format(attempt), {
                "error": last_error,
                "status": status,
                "response": response_text,
            })
            if attempt < attempts:
                delay = int(retry_after) if retry_after and retry_after.isdigit() else min(120, 2 ** attempt)
                time.sleep(delay)
    raise RuntimeError("GPT-5.5 failed to return valid JSON: {}".format(last_error))


@contextlib.contextmanager
def task_lock(path, timeout_seconds=7200):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            descriptor = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(descriptor, "{}\n".format(os.getpid()).encode("ascii"))
            os.close(descriptor)
            break
        except FileExistsError:
            try:
                owner = int(path.read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                owner = None
            if owner is None or not (Path("/proc") / str(owner)).exists():
                path.unlink(missing_ok=True)
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for lock {}".format(path))
            time.sleep(5)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


class Pipeline:
    def __init__(self, config_path):
        self.config = read_json(config_path)
        self.run_id = int(self.config["runId"])
        self.root = Path(self.config["outputRoot"])
        self.initial_root = self.root / "initial"
        self.pipeline_root = self.root / "pipeline"
        self.tasks = base.load_split("patch_development")
        self.task_by_id = {task["id"]: task for task in self.tasks}
        self.teacher_policy = self.config["teacherPolicy"]
        self.probe_policy = self.config["probePolicy"]

    def uniform_tasks(self):
        manifest_path = self.pipeline_root / "teachers" / "uniform-k10.json"
        if manifest_path.is_file():
            ids = read_json(manifest_path)["taskIds"]
            return [self.task_by_id[task_id] for task_id in ids]
        budget = int(self.teacher_policy["uniformTaskBudget"])
        groups = defaultdict(list)
        for task in self.tasks:
            groups[task["task_type"]].append(task)
        total = len(self.tasks)
        quotas = {kind: int(budget * len(items) / total) for kind, items in groups.items()}
        for kind in groups:
            quotas[kind] = max(1, quotas[kind])
        while sum(quotas.values()) < budget:
            kind = max(groups, key=lambda key: (budget * len(groups[key]) / total - quotas[key], key))
            quotas[kind] += 1
        while sum(quotas.values()) > budget:
            kind = max((key for key in groups if quotas[key] > 1), key=lambda key: (quotas[key], key))
            quotas[kind] -= 1
        selected = []
        for kind in sorted(groups):
            ordered = sorted(groups[kind], key=lambda task: stable_hash("uniform-20260922\0" + task["id"]))
            selected.extend(ordered[:quotas[kind]])
        selected.sort(key=lambda task: task["id"])
        write_json(manifest_path, {
            "schemaVersion": 1,
            "selector": "uniform-stratified",
            "budget": budget,
            "taskTypeQuotas": quotas,
            "taskIds": [task["id"] for task in selected],
        })
        return selected

    def _bridge_episode(self, task, candidate, harness, model, output_dir, cache_key, role):
        result_path = output_dir / "result.json"
        if result_path.is_file():
            result = read_json(result_path)
            if result.get("cacheKey") == cache_key and result.get("complete"):
                return result
        output_dir.mkdir(parents=True, exist_ok=True)
        workspace = output_dir / "workspace"
        if workspace.exists():
            shutil.rmtree(workspace)
        ready_path = output_dir / "bridge-ready.json"
        ready_path.unlink(missing_ok=True)
        token = stable_hash(cache_key + str(time.time_ns()))
        environment = base.runtime_environment()
        environment["ALFWORLD_EVALUATOR_TOKEN"] = token
        bridge_stdout = (output_dir / "bridge.stdout.log").open("w", encoding="utf-8")
        bridge_stderr = (output_dir / "bridge.stderr.log").open("w", encoding="utf-8")
        process = subprocess.Popen(
            [str(base.DEFAULT_PYTHON), str(base.BRIDGE), "serve", "--game",
             str(PROJECT_ROOT / task["game_path"]), "--max-steps", "50",
             "--ready-file", str(ready_path)],
            cwd=str(PROJECT_ROOT), env=environment, stdout=bridge_stdout, stderr=bridge_stderr,
        )
        actor_result = {}
        score = {}
        error = None
        started = utc_now()
        started_monotonic = time.monotonic()
        try:
            base_url = base.wait_for_bridge(ready_path, process, 300)
            base.stage_workspace(workspace, base_url)
            state = base.request_json(base_url + "/state")
            prompt = base.actor_prompt(state)
            if role == "teacher":
                prompt = (
                    "Act as an expert ALFWorld teacher. Solve the task reliably and efficiently. "
                    "Use only admissible commands and stop immediately when won is true.\n\n" + prompt
                )
            (output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            actor_result = base.run_actor(
                harness, candidate, workspace, output_dir / "actor", prompt, model, 900
            )
            score = base.request_json(
                base_url + "/evaluator/summary",
                headers={"X-ALFWorld-Evaluator-Token": token},
            )
        except Exception as exception:
            error = "{}: {}".format(type(exception).__name__, exception)
        finally:
            try:
                if ready_path.is_file():
                    ready = read_json(ready_path)
                    base.request_json(
                        "http://{}:{}/shutdown".format(ready["host"], ready["port"]), method="POST"
                    )
            except Exception:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            bridge_stdout.close()
            bridge_stderr.close()
        complete = error is None and actor_result.get("status") == "completed"
        if error is None and not complete:
            error = "actor_{}".format(actor_result.get("status") or "failed")
        result = {
            "schemaVersion": 1,
            "cacheKey": cache_key,
            "complete": complete,
            "role": role,
            "harness": harness,
            "harnessId": read_json(Path(candidate) / "manifest.json")["harnessId"],
            "taskId": task["id"],
            "taskType": task["task_type"],
            "startedAt": started,
            "completedAt": utc_now(),
            "elapsedSeconds": round(time.monotonic() - started_monotonic, 3),
            "actor": actor_result,
            "score": score,
            "error": error,
        }
        write_json(result_path, result)
        return result

    def collect_teacher_task(self, task):
        teacher = self.config["models"]["teacher"]
        revision = self.teacher_policy["environmentRevision"]
        task_root = self.pipeline_root / "teachers" / "gpt-5.5" / "cache" / task["id"]
        selected_path = task_root / "selected.json"
        if selected_path.is_file():
            selected = read_json(selected_path)
            if selected.get("complete") and selected.get("score", {}).get("success"):
                return selected
        with task_lock(task_root / ".lock"):
            if selected_path.is_file():
                selected = read_json(selected_path)
                if selected.get("complete") and selected.get("score", {}).get("success"):
                    return selected
            attempts = []
            for attempt in range(1, int(self.teacher_policy["attemptsPerTask"]) + 1):
                cache_key = stable_hash("{}\0{}\0{}\0{}".format(
                    teacher["model"], task["id"], attempt, revision
                ))
                result = self._bridge_episode(
                    task,
                    base.HARNESSES["pi"],
                    "pi",
                    {"provider": teacher["provider"], "model": teacher["model"],
                     "baseUrl": teacher["baseUrl"], "codexBaseUrl": teacher["baseUrl"]},
                    task_root / "attempt-{:02d}".format(attempt),
                    cache_key,
                    "teacher",
                )
                result["attempt"] = attempt
                attempts.append(result)
                if result.get("complete") and result.get("score", {}).get("success"):
                    write_json(selected_path, result)
                    return result
            chosen = max(
                attempts,
                key=lambda item: (
                    int(bool(item.get("complete"))),
                    float(item.get("score", {}).get("score") or 0),
                    -int(item.get("attempt") or 0),
                ),
            )
            write_json(selected_path, chosen)
            return chosen

    def collect_teacher_set(self, selector, tasks, harness=None):
        selector_root = self.pipeline_root / "teachers" / "gpt-5.5" / "selectors" / selector
        if harness:
            selector_root = selector_root / harness
        selector_root.mkdir(parents=True, exist_ok=True)
        write_json(selector_root / "tasks.json", {
            "schemaVersion": 1,
            "selector": selector,
            "harness": harness,
            "taskIds": [task["id"] for task in tasks],
        })
        results = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=int(self.teacher_policy["teacherConcurrency"])
        ) as executor:
            futures = {executor.submit(self.collect_teacher_task, task): task for task in tasks}
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                results.append(result)
                print(json.dumps({
                    "selector": selector,
                    "harness": harness,
                    "taskId": result["taskId"],
                    "complete": result.get("complete"),
                    "success": result.get("score", {}).get("success"),
                }, ensure_ascii=False), flush=True)
        summary = {
            "schemaVersion": 1,
            "selector": selector,
            "harness": harness,
            "taskCount": len(results),
            "successfulTrajectories": sum(
                bool(item.get("complete") and item.get("score", {}).get("success")) for item in results
            ),
            "taskIds": [task["id"] for task in tasks],
            "completedAt": utc_now(),
        }
        write_json(selector_root / "summary.json", summary)
        return summary

    def initial_result(self, harness, task):
        return self.initial_root / harness / str(self.run_id) / "patch_development" / task["id"] / "result.json"

    def wait_for_initial_development(self, harness):
        deadline = time.monotonic() + int(self.probe_policy["initialWaitTimeoutSeconds"])
        while True:
            complete = 0
            for task in self.tasks:
                path = self.initial_result(harness, task)
                if path.is_file():
                    try:
                        complete += int(bool(read_json(path).get("complete")))
                    except (OSError, ValueError):
                        pass
            if complete == len(self.tasks):
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("Initial patch-development incomplete for {}: {}/{}".format(
                    harness, complete, len(self.tasks)
                ))
            print("waiting for {} Initial patch-development: {}/{}".format(
                harness, complete, len(self.tasks)
            ), flush=True)
            time.sleep(int(self.probe_policy["initialWaitSeconds"]))

    def component_snapshot(self, candidate):
        snapshot = {}
        for component in COMPONENT_FILES:
            root = Path(candidate) / "components" / component
            values = {}
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    values[path.relative_to(root).as_posix()] = {
                        "sha256": base.sha256_text(path.read_text(encoding="utf-8")),
                        "content": path.read_text(encoding="utf-8")[:12000],
                    }
            snapshot[component] = values
        return snapshot

    def compact_trace(self, result):
        events = result.get("score", {}).get("events") or []
        compact = []
        for index, event in enumerate(events, 1):
            if event.get("type") != "step":
                continue
            compact.append({
                "eventId": "e{:03d}".format(index),
                "command": event.get("command"),
                "valid": event.get("validAction"),
                "semanticAction": event.get("semanticAction"),
                "reward": event.get("reward"),
                "won": event.get("won"),
                "observation": str(event.get("observation") or "")[:500],
            })
        return compact

    def diagnosis(self, harness, task, parent, parent_result, task_root):
        model = self.config["models"]["modifier"]
        system = (
            "You diagnose a trainable coding-agent harness for ALFWorld. Use only observable trace "
            "evidence. Return one JSON object only, matching this exact shape: "
            '{"schemaVersion":1,"parentHarnessId":"string","summary":"string",'
            '"componentAttribution":['
            '{"component":"P","supported":true,"confidence":0.0,"evidenceTaskIds":[],"eventIds":[],"cause":"string","intervention":"string"},'
            '{"component":"S","supported":true,"confidence":0.0,"evidenceTaskIds":[],"eventIds":[],"cause":"string","intervention":"string"},'
            '{"component":"T","supported":true,"confidence":0.0,"evidenceTaskIds":[],"eventIds":[],"cause":"string","intervention":"string"},'
            '{"component":"W","supported":true,"confidence":0.0,"evidenceTaskIds":[],"eventIds":[],"cause":"string","intervention":"string"},'
            '{"component":"L","supported":true,"confidence":0.0,"evidenceTaskIds":[],"eventIds":[],"cause":"string","intervention":"string"}],'
            '"preserveBehaviors":["string"]}. componentAttribution must be an array in P,S,T,W,L order.'
        )
        user = json.dumps({
            "task": {"id": task["id"], "type": task["task_type"]},
            "parentHarnessId": read_json(parent / "manifest.json")["harnessId"],
            "score": parent_result.get("score"),
            "trace": self.compact_trace(parent_result),
            "components": self.component_snapshot(parent),
        }, ensure_ascii=False)
        def validate(value):
            if not isinstance(value, dict) or value.get("schemaVersion") != 1:
                raise ValueError("invalid diagnosis schema")
            components = value.get("componentAttribution")
            if not isinstance(components, list) or {item.get("component") for item in components} != set(COMPONENT_FILES):
                raise ValueError("diagnosis must cover P/S/T/W/L exactly")
        return call_json_model(
            model, system, user, task_root / "diagnosis", validator=validate,
            normalizer=normalize_diagnosis,
        )

    def validate_patch(self, patch, component, parent_id):
        if not isinstance(patch, dict) or patch.get("schemaVersion") != 1:
            raise ValueError("invalid patch schema")
        if patch.get("parentHarnessId") != parent_id:
            raise ValueError("patch parentHarnessId mismatch")
        if patch.get("decision") not in ("patch", "no_change"):
            raise ValueError("invalid patch decision")
        operations = patch.get("operations")
        if not isinstance(operations, list):
            raise ValueError("patch operations must be a list")
        if patch["decision"] == "patch" and patch.get("targetComponent") != component:
            raise ValueError("patch target mismatch")
        if patch["decision"] == "patch" and not operations:
            raise ValueError("patch decision requires operations")
        if patch["decision"] == "no_change" and operations:
            raise ValueError("no_change patch has operations")

    def patch_candidate(
        self,
        harness,
        task,
        parent,
        component,
        diagnosis,
        task_root,
        candidate_root=None,
        child_id=None,
        status="probe_only",
        notes="ALFWorld STHT shared probe candidate.",
    ):
        parent_manifest = read_json(parent / "manifest.json")
        child_id = child_id or "stht-probe-{}-{}".format(
            safe_id(task["id"]), component.lower()
        )
        candidate_root = Path(
            candidate_root or self.pipeline_root / "probe" / harness / "candidates"
        )
        child = candidate_root / child_id
        patch_path = task_root / "patches" / component / "parsed.json"
        if patch_path.is_file():
            patch = normalize_schema_version(read_json(patch_path))
        else:
            system = (
                "You modify exactly one component of an ALFWorld coding-agent harness. Return one JSON "
                "object only, matching this exact shape: "
                '{"schemaVersion":1,"parentHarnessId":"string","decision":"patch|no_change",'
                '"targetComponent":"P|S|T|W|L","hypothesis":"string","evidenceTaskIds":[],'
                '"operations":[{"op":"write|delete","path":"relative/path",'
                '"expectedSha256":"hex-or-null","content":"required for write"}],'
                '"expectedRewardEffect":"string","preserve":["string"],'
                '"regressionRisks":["string"]}. For no_change, operations must be an empty array. '
                "Operation paths are relative to the selected component root and must include exact "
                "expectedSha256 values. Make a minimal generalizable change; never embed an answer, "
                "task ID, object name, room layout, oracle command, or benchmark-specific hidden data."
            )
            user = json.dumps({
                "parentHarnessId": parent_manifest["harnessId"],
                "targetComponent": component,
                "taskId": task["id"],
                "taskType": task["task_type"],
                "diagnosis": diagnosis,
                "componentFiles": self.component_snapshot(parent)[component],
                "rewardContract": "maximize episode success; then minimize invalid actions and steps",
            }, ensure_ascii=False)
            patch = call_json_model(
                self.config["models"]["modifier"], system, user, task_root / "patches" / component,
                validator=lambda value: self.validate_patch(value, component, parent_manifest["harnessId"]),
                normalizer=normalize_schema_version,
            )
        self.validate_patch(patch, component, parent_manifest["harnessId"])
        if child.exists():
            shutil.rmtree(child)
        shutil.copytree(parent, child)
        manifest = read_json(child / "manifest.json")
        manifest.update({
            "harnessId": child_id,
            "parentId": parent_manifest["harnessId"],
            "status": "draft",
            "allowedMutations": [component],
            "notes": notes,
        })
        write_json(child / "manifest.json", manifest)
        write_json(child / "proposal.json", patch)
        if patch["decision"] == "patch":
            component_root = (child / "components" / component).resolve()
            for operation in patch["operations"]:
                relative = Path(operation["path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("unsafe patch path: {}".format(relative))
                target = (component_root / relative).resolve()
                target.relative_to(component_root)
                expected = operation.get("expectedSha256")
                if target.exists():
                    actual = hashlib.sha256(target.read_bytes()).hexdigest()
                    content = operation.get("content")
                    if operation["op"] == "write" and isinstance(content, str):
                        if actual == hashlib.sha256(content.encode("utf-8")).hexdigest():
                            continue
                    if expected != actual:
                        raise ValueError("sha256 precondition failed: {}".format(relative))
                if not target.exists() and expected is not None:
                    raise ValueError("new file requires null expectedSha256")
                if operation["op"] == "delete":
                    target.unlink(missing_ok=True)
                elif operation["op"] == "write" and isinstance(operation.get("content"), str):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(operation["content"], encoding="utf-8")
                else:
                    raise ValueError("invalid patch operation")
        subprocess.run(
            [sys.executable, str(VALIDATE_SCRIPT), str(child),
             "--candidates-root", str(candidate_root), "--refresh-hashes"],
            cwd=str(PROJECT_ROOT), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        manifest = read_json(child / "manifest.json")
        manifest["status"] = status
        write_json(child / "manifest.json", manifest)
        return child, patch

    def qwen_model(self, codex_base_url=None):
        model = self.config["models"]["actor"]
        return {
            "provider": model["provider"],
            "model": model["model"],
            "baseUrl": model["baseUrl"],
            "codexBaseUrl": codex_base_url or model["baseUrl"],
        }

    @contextlib.contextmanager
    def codex_proxy(self, harness, root=None):
        if harness != "codex":
            yield self.config["models"]["actor"]["baseUrl"]
            return
        root = Path(root or self.pipeline_root / "probe" / harness / ".responses-proxy")
        root.mkdir(parents=True, exist_ok=True)
        ready_path = root / "ready.json"
        ready_path.unlink(missing_ok=True)
        stdout = (root / "stdout.log").open("w", encoding="utf-8")
        stderr = (root / "stderr.log").open("w", encoding="utf-8")
        process = subprocess.Popen(
            [str(base.DEFAULT_PYTHON), str(base.RESPONSES_PROXY), "--upstream",
             self.config["models"]["actor"]["baseUrl"], "--ready-file", str(ready_path)],
            cwd=str(PROJECT_ROOT), env=base.runtime_environment(), stdout=stdout, stderr=stderr,
        )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not ready_path.is_file():
            if process.poll() is not None:
                raise RuntimeError("Codex Responses proxy failed")
            time.sleep(0.1)
        try:
            yield read_json(ready_path)["baseUrl"]
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            stdout.close()
            stderr.close()

    def probe_task(self, harness, task, codex_base_url):
        probe_root = self.pipeline_root / "probe" / harness
        task_root = probe_root / "tasks" / safe_id(task["id"])
        record_path = task_root / "record.json"
        if record_path.is_file():
            return read_json(record_path)
        parent = base.HARNESSES[harness]
        parent_result = read_json(self.initial_result(harness, task))
        diagnosis = self.diagnosis(harness, task, parent, parent_result, task_root)
        candidates = []
        for component in self.probe_policy["candidateComponents"]:
            child, patch = self.patch_candidate(harness, task, parent, component, diagnosis, task_root)
            manifest = read_json(child / "manifest.json")
            cache_key = stable_hash("probe\0{}\0{}\0{}\0{}".format(
                manifest["contentDigest"], self.run_id, task["id"], component
            ))
            result = self._bridge_episode(
                task, child, harness, self.qwen_model(codex_base_url),
                task_root / "candidates" / component, cache_key, "probe",
            )
            candidates.append({
                "component": component,
                "candidateId": manifest["harnessId"],
                "candidateContentDigest": manifest["contentDigest"],
                "decision": patch["decision"],
                "complete": result.get("complete"),
                "success": bool(result.get("score", {}).get("success")),
                "score": result.get("score"),
            })
        success_count = sum(item["success"] for item in candidates)
        category = "all_failure" if success_count == 0 else (
            "all_success" if success_count == len(candidates) else "mixed_outcome"
        )
        record = {
            "schemaVersion": 1,
            "taskId": task["id"],
            "taskType": task["task_type"],
            "harness": harness,
            "parentSuccess": bool(parent_result.get("score", {}).get("success")),
            "candidateCount": len(candidates),
            "successCount": success_count,
            "category": category,
            "candidates": candidates,
        }
        write_json(record_path, record)
        return record

    def run_probe(self, harness):
        self.wait_for_initial_development(harness)
        candidate_root = self.pipeline_root / "probe" / harness / "candidates"
        parent = base.HARNESSES[harness]
        staged_parent = candidate_root / read_json(parent / "manifest.json")["harnessId"]
        if not staged_parent.exists():
            candidate_root.mkdir(parents=True, exist_ok=True)
            shutil.copytree(parent, staged_parent)
        records = []
        with self.codex_proxy(harness) as codex_base_url:
            for index, task in enumerate(self.tasks, 1):
                record = self.probe_task(harness, task, codex_base_url)
                records.append(record)
                counts = Counter(item["category"] for item in records)
                summary = {
                    "schemaVersion": 1,
                    "harness": harness,
                    "probeCandidates": 5,
                    "completedTasks": len(records),
                    "taskCount": len(self.tasks),
                    "categoryCounts": dict(sorted(counts.items())),
                    "records": records,
                }
                write_json(self.pipeline_root / "probe" / harness / "summary.json", summary)
                print(json.dumps({
                    "harness": harness,
                    "probeTask": index,
                    "taskId": task["id"],
                    "category": record["category"],
                    "successCount": record["successCount"],
                }, ensure_ascii=False), flush=True)
        return records

    def select_stht_tasks(self, harness):
        summary_path = self.pipeline_root / "probe" / harness / "summary.json"
        if not summary_path.is_file():
            raise RuntimeError("missing completed probe summary for {}".format(harness))
        summary = read_json(summary_path)
        if int(summary.get("completedTasks") or 0) != len(self.tasks):
            raise RuntimeError("probe is incomplete for {}".format(harness))
        records = summary["records"]
        priority = {"all_failure": 0, "mixed_outcome": 1, "all_success": 2}
        ordered = sorted(records, key=lambda item: (
            priority[item["category"]],
            item["successCount"],
            int(item.get("parentSuccess", False)),
            stable_hash("stht\0{}\0{}".format(harness, item["taskId"])),
        ))
        budget = int(self.teacher_policy["sthtTaskBudget"])
        return [self.task_by_id[item["taskId"]] for item in ordered[:budget]]

    def probe_and_stht(self, harness):
        self.run_probe(harness)
        tasks = self.select_stht_tasks(harness)
        return self.collect_teacher_set("stht-all-failure", tasks, harness=harness)


def main():
    parser = argparse.ArgumentParser(description="ALFWorld GPT teacher and STHT probe pipeline")
    parser.add_argument(
        "command",
        choices=("collect-uniform-gpt", "shared-probe", "collect-stht-gpt", "probe-and-stht"),
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--harness", choices=tuple(base.HARNESSES), default="pi")
    args = parser.parse_args()
    pipeline = Pipeline(args.config)
    if args.command == "collect-uniform-gpt":
        result = pipeline.collect_teacher_set("uniform", pipeline.uniform_tasks())
    elif args.command == "shared-probe":
        result = {"records": pipeline.run_probe(args.harness)}
    elif args.command == "collect-stht-gpt":
        result = pipeline.collect_teacher_set(
            "stht-all-failure", pipeline.select_stht_tasks(args.harness), harness=args.harness
        )
    else:
        result = pipeline.probe_and_stht(args.harness)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
