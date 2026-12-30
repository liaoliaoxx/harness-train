#!/usr/bin/env python3

import argparse
import concurrent.futures
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.runtime.codex_adapter import run_candidate as run_codex_candidate  # noqa: E402
from harness.runtime.opencode_adapter import run_candidate as run_opencode_candidate  # noqa: E402
from scripts.materialize_harness import materialize  # noqa: E402

SPLIT_ROOT = PROJECT_ROOT / "datasets" / "splits" / "alfworld"
BRIDGE = PROJECT_ROOT / "harness" / "runtime" / "alfworld_bridge.py"
CLIENT = PROJECT_ROOT / "harness" / "runtime" / "alfworld_client.py"
RESPONSES_PROXY = PROJECT_ROOT / "harness" / "runtime" / "openai_responses_proxy.py"
DEFAULT_PYTHON = PROJECT_ROOT / ".envs" / "alfworld" / "bin" / "python"
DEFAULT_OUTPUT = PROJECT_ROOT / "experiments" / "alfworld_sft_rl" / "smoke"
DEFAULT_INITIAL_OUTPUT = Path(
    "outputs/harness-sft-rl-v3-alfworld/initial"
)
DEFAULT_NODE = Path(
    "outputs/harness-runtime/"
    "node-v22.19.0-linux-x64-glibc-217/bin/node"
)
PI_CLI = PROJECT_ROOT / "pi" / "packages" / "coding-agent" / "dist" / "bundle" / "cli.js"
WORKSPACE_GUARD = PROJECT_ROOT / "harness" / "runtime" / "extensions" / "workspace-guard.ts"
MODEL_CONFIG = PROJECT_ROOT / "harness" / "training" / "configs" / "pi-models.json"
SETTINGS_CONFIG = PROJECT_ROOT / "harness" / "training" / "configs" / "pi-settings.json"
HARNESSES = {
    "pi": PROJECT_ROOT / "harness" / "candidates" / "pi-initial-v1",
    "codex": PROJECT_ROOT / "harness" / "candidates" / "codex-initial-v1",
    "opencode": PROJECT_ROOT / "harness" / "candidates" / "opencode-initial-v1",
}
INITIAL_CACHE_VERSION = "alfworld-initial-v2"
SPLITS = (
    "patch_development",
    "online_selection",
    "internal_holdout",
    "final_valid_seen",
    "final_valid_unseen",
)


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def parse_pi_events(path):
    event_count = 0
    event_types = {}
    final_text = ""
    usage = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "cost": 0.0}
    if not path.is_file():
        return {"eventCount": 0, "eventTypes": {}, "usage": usage, "finalText": ""}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        event_count += 1
        event_type = event.get("type", "unknown")
        event_types[event_type] = event_types.get(event_type, 0) + 1
        if event_type == "message_end":
            message = event.get("message") or {}
            if message.get("role") == "assistant":
                final_text = "\n".join(
                    item.get("text", "") for item in message.get("content") or []
                    if item.get("type") == "text"
                )
            event_usage = message.get("usage") or {}
            for key in ("input", "output", "cacheRead", "cacheWrite"):
                usage[key] += int(event_usage.get(key) or 0)
            cost = event_usage.get("cost") or {}
            if isinstance(cost, dict):
                usage["cost"] += float(cost.get("total") or 0.0)
    return {"eventCount": event_count, "eventTypes": event_types, "usage": usage, "finalText": final_text}


def load_split(name):
    if name not in SPLITS:
        raise ValueError("unknown split: {}".format(name))
    return read_json(SPLIT_ROOT / (name + ".json"))


def select_smoke_tasks():
    selected = {}
    for task in load_split("patch_development"):
        selected.setdefault(task["task_type"], task)
    if len(selected) != 6:
        raise RuntimeError("expected six executable TextWorld task types, found {}".format(sorted(selected)))
    return [selected[task_type] for task_type in sorted(selected)]


def runtime_environment():
    environment = dict(os.environ)
    environment["PYTHONNOUSERSITE"] = "1"
    environment.pop("PYTHONPATH", None)
    environment["ALFWORLD_DATA"] = str(PROJECT_ROOT / "datasets" / "ALFWorld-data")
    return environment


def validate_runtime(python_path):
    if not python_path.is_file():
        raise RuntimeError("missing ALFWorld Python environment: {}".format(python_path))
    for path in (BRIDGE, CLIENT, PI_CLI, DEFAULT_NODE):
        if not path.is_file():
            raise RuntimeError("missing ALFWorld runtime dependency: {}".format(path))
    manifest = read_json(SPLIT_ROOT / "split_manifest.json")
    expected = {
        "patch_development": 60,
        "online_selection": 40,
        "internal_holdout": 20,
        "final_valid_seen": 140,
        "final_valid_unseen": 134,
    }
    if manifest["counts"] != expected:
        raise RuntimeError("unexpected ALFWorld split counts")
    command = [
        str(python_path), "-c",
        "import sys,types;sys.modules['readline']=types.ModuleType('readline');"
        "j=types.ModuleType('jericho');j.FrotzEnv=type('FrotzEnv',(),{});"
        "j.UnsupportedGameWarning=type('UnsupportedGameWarning',(Warning,),{});"
        "j.TruncatedInputActionWarning=type('TruncatedInputActionWarning',(Warning,),{});"
        "sys.modules['jericho']=j;import textworld,alfworld;print(textworld.__version__)",
    ]
    completed = subprocess.run(
        command, cwd=str(PROJECT_ROOT), env=runtime_environment(),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
    )
    if completed.returncode != 0:
        raise RuntimeError("ALFWorld runtime import failed: {}".format(completed.stderr.strip()))
    return {
        "python": str(python_path),
        "textworldVersion": completed.stdout.strip(),
        "splitManifest": str(SPLIT_ROOT / "split_manifest.json"),
    }


def run_smoke_task(task, python_path, output_root, timeout_seconds):
    output_path = output_root / task["task_type"] / "result.json"
    completed = subprocess.run(
        [str(python_path), str(BRIDGE), "oracle-smoke", "--game",
         str(PROJECT_ROOT / task["game_path"]), "--max-steps", "50", "--output", str(output_path)],
        cwd=str(PROJECT_ROOT), env=runtime_environment(), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, timeout=timeout_seconds,
    )
    result = read_json(output_path) if output_path.is_file() else {}
    compact = {key: result.get(key) for key in (
        "gamePath", "success", "score", "maxScore", "environmentSteps",
        "stateChangingSteps", "invalidActionCount", "explicitVerification",
        "resetStable", "oraclePlanExhausted",
    )}
    record = {
        "taskType": task["task_type"], "taskId": task["id"],
        "returnCode": completed.returncode,
        "resultPath": output_path.relative_to(PROJECT_ROOT).as_posix(), "result": compact,
    }
    if completed.returncode != 0:
        record.update(stdout=completed.stdout[-2000:], stderr=completed.stderr[-4000:])
    return record


def run_smoke(args):
    python_path = Path(os.path.abspath(args.python))
    output_root = Path(args.output_root).resolve()
    runtime = validate_runtime(python_path)
    tasks = select_smoke_tasks()
    output_root.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(
            lambda task: run_smoke_task(task, python_path, output_root, args.timeout_seconds), tasks
        ))
    results.sort(key=lambda item: item["taskType"])
    summary = {
        "schemaVersion": 1, "completedAt": utc_now(), "runtime": runtime,
        "taskCount": len(results),
        "successCount": sum(bool(item["result"].get("success")) for item in results),
        "resetStableCount": sum(bool(item["result"].get("resetStable")) for item in results),
        "taskTypeCounts": dict(sorted(Counter(item["taskType"] for item in results).items())),
        "results": results,
    }
    write_json(output_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["successCount"] != 6 or summary["resetStableCount"] != 6:
        raise SystemExit(1)


def request_json(url, method="GET", payload=None, headers=None, timeout=15):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request_value = urllib.request.Request(
        url, data=body, method=method,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(request_value, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_for_bridge(ready_path, process, timeout_seconds=60):
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("ALFWorld bridge exited before becoming ready")
        if ready_path.is_file():
            ready = read_json(ready_path)
            base_url = "http://{}:{}".format(ready["host"], ready["port"])
            try:
                request_json(base_url + "/health", timeout=2)
                return base_url
            except Exception:
                pass
        time.sleep(0.1)
    raise RuntimeError("timed out waiting for ALFWorld bridge")


def actor_prompt(initial_state):
    commands = "\n".join("- " + command for command in initial_state["admissibleCommands"])
    return """You are controlling one ALFWorld TextWorld household episode.

Objective: {objective}

Use only the local helper below to observe and act:
  ./alfworld state
  ./alfworld step '<exact command>'

After every response, choose an exact command from `admissibleCommands`. Continue until `won` or
`done` is true. Do not inspect parent directories, processes, hidden files, or benchmark data.
Do not edit files. Your final response should briefly state whether the task succeeded.

Initial observation:
{observation}

Initial admissible commands:
{commands}
""".format(
        objective=initial_state.get("objective") or "Complete the household task.",
        observation=initial_state.get("observation") or "",
        commands=commands,
    )


def stage_workspace(workspace, base_url):
    workspace.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CLIENT, workspace / "alfworld")
    (workspace / "alfworld").chmod(0o755)
    write_json(workspace / ".alfworld_endpoint.json", {"baseUrl": base_url})


def prepare_pi_runtime(candidate, output_dir, model_config=MODEL_CONFIG):
    plan = materialize(candidate, candidates_root=Path(candidate).parent)
    runtime = plan["codingAgentSession"]
    agent_dir = output_dir / "pi-agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_config, agent_dir / "models.json")
    settings = read_json(SETTINGS_CONFIG)
    harness = plan.get("agentHarness") or {}
    retry = harness.get("retry") or {}
    settings["retry"] = {
        key: value for key, value in retry.items()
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
    return plan, runtime, agent_dir, loop_guard


def run_pi(candidate, workspace, output_dir, prompt, model, timeout_seconds):
    plan, runtime, agent_dir, loop_guard = prepare_pi_runtime(
        candidate, output_dir, model.get("piModelsPath", MODEL_CONFIG)
    )
    node = Path(model.get("nodeBinary", DEFAULT_NODE))
    events_path = output_dir / "events.jsonl"
    stderr_path = output_dir / "stderr.log"
    resources = runtime.get("resourceLoader") or {}
    tools = runtime.get("tools") or ["read", "bash"]
    allowed_tools = {"read", "bash", "edit", "write", "grep", "find", "ls"}
    if not set(tools).issubset(allowed_tools):
        raise ValueError("candidate requested unsupported Pi tools: {}".format(sorted(set(tools) - allowed_tools)))
    command = [
        str(node), str(PI_CLI), "--mode", "json", "--provider", model["provider"],
        "--model", model["model"], "--thinking", "off", "--tools", ",".join(tools),
        "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-context-files",
        "--no-session", "--approve", "--extension", str(WORKSPACE_GUARD),
        "--extension", str(loop_guard),
    ]
    for extension in resources.get("additionalExtensionPaths") or []:
        command.extend(["--extension", str(extension)])
    for skill in resources.get("additionalSkillPaths") or []:
        command.extend(["--skill", str(skill)])
    if resources.get("systemPrompt"):
        command.extend(["--system-prompt", str(resources["systemPrompt"])])
    append_prompt = resources.get("appendSystemPrompt") or []
    if append_prompt:
        command.extend(["--append-system-prompt", "\n\n".join(map(str, append_prompt))])
    command.append(prompt)
    write_json(output_dir / "command.json", {"argv": command[:-1] + ["<stored in prompt.txt>"]})
    environment = dict(os.environ)
    environment["PI_CODING_AGENT_DIR"] = str(agent_dir)
    environment["PATH"] = "/opt/conda/bin:{}:{}".format(node.parent, environment.get("PATH", ""))
    with events_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        try:
            completed = subprocess.run(
                command, cwd=str(workspace), env=environment, stdout=stdout, stderr=stderr,
                timeout=timeout_seconds,
            )
            status, return_code = ("completed" if completed.returncode == 0 else "failed"), completed.returncode
        except subprocess.TimeoutExpired:
            status, return_code = "timed_out", 124
    trace = parse_pi_events(events_path)
    return {"status": status, "returnCode": return_code, "events": trace,
            "harnessId": plan["harnessId"], "contentDigest": plan["contentDigest"]}


def run_actor(harness, candidate, workspace, output_dir, prompt, model, timeout_seconds):
    if harness == "pi":
        return run_pi(candidate, workspace, output_dir, prompt, model, timeout_seconds)
    if harness == "codex":
        extra_args = [
            "--dangerously-bypass-approvals-and-sandbox",
            "-c", 'model_provider="qwen_local"',
            "-c", 'model_providers.qwen_local.name="Qwen Local"',
            "-c", 'model_providers.qwen_local.base_url="{}"'.format(model.get("codexBaseUrl") or model["baseUrl"]),
            "-c", 'model_providers.qwen_local.env_key="QWEN_API_KEY"',
            "-c", 'model_providers.qwen_local.wire_api="responses"',
            "-c", "model_providers.qwen_local.requires_openai_auth=false",
            "-c", "model_providers.qwen_local.supports_websockets=false",
        ]
        return run_codex_candidate(
            candidate, workspace, output_dir, prompt, model=model["model"],
            timeout_seconds=timeout_seconds, extra_args=extra_args,
        )
    return run_opencode_candidate(
        candidate, workspace, output_dir, prompt,
        model="qwen-local/{}".format(model["model"]), timeout_seconds=timeout_seconds,
        provider_base_url=model["baseUrl"], provider_api_key_env="QWEN_API_KEY",
        provider_npm="@ai-sdk/openai-compatible", provider_model_id=model["model"],
    )


def run_initial_task(task, harness, seed, split, args):
    candidate = HARNESSES[harness]
    manifest = read_json(candidate / "manifest.json")
    cache_key = sha256_text("{}\0{}\0{}\0{}".format(
        INITIAL_CACHE_VERSION, manifest["contentDigest"], seed, task["id"]
    ))
    output_dir = Path(args.initial_output_root).resolve() / harness / str(seed) / split / task["id"]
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
    token = secrets.token_hex(32)
    bridge_env = runtime_environment()
    bridge_env["ALFWORLD_EVALUATOR_TOKEN"] = token
    bridge_stdout = (output_dir / "bridge.stdout.log").open("w", encoding="utf-8")
    bridge_stderr = (output_dir / "bridge.stderr.log").open("w", encoding="utf-8")
    process = subprocess.Popen(
        [args.python, str(BRIDGE), "serve", "--game", str(PROJECT_ROOT / task["game_path"]),
         "--max-steps", str(args.max_environment_steps), "--ready-file", str(ready_path)],
        cwd=str(PROJECT_ROOT), env=bridge_env, stdout=bridge_stdout, stderr=bridge_stderr,
    )
    started = utc_now()
    started_monotonic = time.monotonic()
    actor_result = {}
    summary = {}
    error = None
    try:
        base_url = wait_for_bridge(ready_path, process, args.bridge_ready_timeout_seconds)
        stage_workspace(workspace, base_url)
        initial_state = request_json(base_url + "/state")
        prompt = actor_prompt(initial_state)
        (output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        actor_result = run_actor(
            harness, candidate, workspace, output_dir / "actor", prompt,
            {"provider": args.pi_provider, "model": args.model, "baseUrl": args.base_url,
             "codexBaseUrl": args.codex_base_url},
            args.actor_timeout_seconds,
        )
        summary = request_json(
            base_url + "/evaluator/summary",
            headers={"X-ALFWorld-Evaluator-Token": token},
        )
    except Exception as exception:
        error = "{}: {}".format(type(exception).__name__, exception)
    finally:
        try:
            if ready_path.is_file():
                ready = read_json(ready_path)
                request_json("http://{}:{}/shutdown".format(ready["host"], ready["port"]), method="POST")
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
        "schemaVersion": 1, "cacheKey": cache_key, "complete": complete,
        "harness": harness, "harnessId": manifest["harnessId"],
        "candidateContentDigest": manifest["contentDigest"], "seed": seed,
        "split": split, "taskId": task["id"], "taskType": task["task_type"],
        "startedAt": started, "completedAt": utc_now(),
        "elapsedSeconds": round(time.monotonic() - started_monotonic, 3),
        "actor": actor_result, "score": summary, "error": error,
    }
    write_json(result_path, result)
    return result


def summarize_initial(results, output_path):
    completed = [item for item in results if item.get("complete")]
    summary = {
        "schemaVersion": 1, "completedAt": utc_now(), "taskCount": len(results),
        "completedCount": len(completed),
        "successCount": sum(bool(item.get("score", {}).get("success")) for item in completed),
        "meanEnvironmentSteps": (
            sum(item["score"].get("environmentSteps", 0) for item in completed) / len(completed)
            if completed else None
        ),
        "explicitVerificationCoverage": (
            sum(bool(item["score"].get("explicitVerification")) for item in completed) / len(completed)
            if completed else None
        ),
        "results": [{
            "harness": item["harness"], "seed": item["seed"], "split": item["split"],
            "taskId": item["taskId"], "success": item.get("score", {}).get("success"),
            "complete": item.get("complete"), "error": item.get("error"),
        } for item in results],
    }
    write_json(output_path, summary)
    return summary


def initial_summary_path(args, harnesses, seeds, smoke_only):
    root = Path(args.initial_output_root).resolve()
    if smoke_only:
        name = "{}-{}-actor-smoke.json".format("-".join(harnesses), "-".join(map(str, seeds)))
    else:
        name = "{}-{}-{}.json".format(
            "-".join(harnesses), "-".join(map(str, seeds)), sha256_text(args.splits)[:8]
        )
    return root / "summaries" / name


def show_status(args):
    root = Path(args.initial_output_root).resolve()
    records = []
    for result_path in root.glob("*/*/*/**/result.json"):
        try:
            result = read_json(result_path)
        except (OSError, ValueError):
            continue
        records.append(result)
    groups = {}
    for result in records:
        key = (result.get("harness"), result.get("seed"), result.get("split"))
        group = groups.setdefault(key, {"total": 0, "complete": 0, "success": 0, "failed": 0})
        group["total"] += 1
        if result.get("complete"):
            group["complete"] += 1
            group["success"] += int(bool(result.get("score", {}).get("success")))
        else:
            group["failed"] += 1
    payload = [
        {"harness": key[0], "seed": key[1], "split": key[2], **value}
        for key, value in sorted(groups.items(), key=lambda item: tuple(str(part) for part in item[0]))
    ]
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def run_initial(args, smoke_only=False):
    validate_runtime(Path(os.path.abspath(args.python)))
    if not os.environ.get("QWEN_API_KEY"):
        os.environ["QWEN_API_KEY"] = args.api_key
    harnesses = list(HARNESSES) if args.harness == "all" else [args.harness]
    proxy_process = None
    proxy_stdout = None
    proxy_stderr = None
    if "codex" in harnesses:
        proxy_root = (
            Path(args.initial_output_root).resolve()
            / ".responses-proxy"
            / "run-{}-{}".format(os.getpid(), secrets.token_hex(4))
        )
        proxy_root.mkdir(parents=True, exist_ok=True)
        ready_path = proxy_root / "ready.json"
        ready_path.unlink(missing_ok=True)
        proxy_stdout = (proxy_root / "stdout.log").open("w", encoding="utf-8")
        proxy_stderr = (proxy_root / "stderr.log").open("w", encoding="utf-8")
        proxy_process = subprocess.Popen(
            [args.python, str(RESPONSES_PROXY), "--upstream", args.base_url,
             "--ready-file", str(ready_path), "--timeout-seconds", str(args.actor_timeout_seconds)],
            cwd=str(PROJECT_ROOT), env=runtime_environment(), stdout=proxy_stdout, stderr=proxy_stderr,
        )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not ready_path.is_file():
            if proxy_process.poll() is not None:
                raise RuntimeError("Qwen Responses compatibility proxy failed to start")
            time.sleep(0.1)
        if not ready_path.is_file():
            raise RuntimeError("Qwen Responses compatibility proxy timed out")
        args.codex_base_url = read_json(ready_path)["baseUrl"]
    else:
        args.codex_base_url = args.base_url
    seeds = [int(value) for value in args.seeds.split(",") if value]
    splits = [value for value in args.splits.split(",") if value]
    jobs = []
    for harness in harnesses:
        for seed in seeds:
            for split in splits:
                tasks = select_smoke_tasks() if smoke_only else load_split(split)
                jobs.extend((task, harness, seed, split) for task in tasks)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = [executor.submit(run_initial_task_with_retries, *job, args) for job in jobs]
            results = []
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                results.append(result)
                print(json.dumps({
                    "harness": result["harness"], "seed": result["seed"],
                    "split": result["split"], "taskId": result["taskId"],
                    "complete": result["complete"], "success": result.get("score", {}).get("success"),
                    "error": result.get("error"),
                }, ensure_ascii=False), flush=True)
    finally:
        if proxy_process is not None:
            proxy_process.terminate()
            try:
                proxy_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proxy_process.kill()
                proxy_process.wait()
            proxy_stdout.close()
            proxy_stderr.close()
    summary = summarize_initial(results, initial_summary_path(args, harnesses, seeds, smoke_only))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["completedCount"] != summary["taskCount"]:
        raise SystemExit(1)

def run_initial_task_with_retries(task, harness, seed, split, args):
    result = None
    for attempt in range(1, args.task_attempts + 1):
        result = run_initial_task(task, harness, seed, split, args)
        if result.get("complete"):
            return result
        if attempt < args.task_attempts:
            print(json.dumps({
                "event": "initial_task_retry",
                "harness": harness,
                "seed": seed,
                "split": split,
                "taskId": task["id"],
                "attempt": attempt,
                "error": result.get("error"),
            }, ensure_ascii=False), flush=True)
    return result


def add_initial_arguments(parser):
    parser.add_argument("--python", default=str(DEFAULT_PYTHON))
    parser.add_argument("--harness", choices=("all", *HARNESSES), default="all")
    parser.add_argument("--seeds", default="20260922")
    parser.add_argument("--splits", default=",".join(SPLITS))
    parser.add_argument("--initial-output-root", default=str(DEFAULT_INITIAL_OUTPUT))
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--max-environment-steps", type=int, default=50)
    parser.add_argument("--actor-timeout-seconds", type=int, default=900)
    parser.add_argument("--bridge-ready-timeout-seconds", type=int, default=300)
    parser.add_argument("--task-attempts", type=int, default=2)
    parser.add_argument("--pi-provider", default="qwen-local")
    parser.add_argument("--model", default="Qwen3.6-35B-A3B")
    parser.add_argument("--base-url", default=os.environ.get("QWEN_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("QWEN_API_KEY", "local"))


def main():
    parser = argparse.ArgumentParser(description="ALFWorld TextWorld experiment runner")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate-runtime")
    validate.add_argument("--python", default=str(DEFAULT_PYTHON))
    smoke = subparsers.add_parser("smoke")
    smoke.add_argument("--python", default=str(DEFAULT_PYTHON))
    smoke.add_argument("--output-root", default=str(DEFAULT_OUTPUT))
    smoke.add_argument("--timeout-seconds", type=int, default=180)
    actor_smoke = subparsers.add_parser("actor-smoke")
    add_initial_arguments(actor_smoke)
    actor_smoke.set_defaults(seeds="20260922", splits="patch_development")
    initial = subparsers.add_parser("initial")
    add_initial_arguments(initial)
    status = subparsers.add_parser("status")
    status.add_argument("--initial-output-root", default=str(DEFAULT_INITIAL_OUTPUT))
    args = parser.parse_args()
    if args.command == "status":
        show_status(args)
    elif args.command == "validate-runtime":
        print(json.dumps(validate_runtime(Path(os.path.abspath(args.python))), ensure_ascii=False, indent=2))
    elif args.command == "smoke":
        run_smoke(args)
    else:
        run_initial(args, smoke_only=args.command == "actor-smoke")


if __name__ == "__main__":
    main()
