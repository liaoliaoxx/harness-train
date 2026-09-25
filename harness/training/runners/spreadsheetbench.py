#!/usr/bin/env python3

import argparse
import concurrent.futures
import contextlib
import copy
import hashlib
import json
import os
import random
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.spreadsheet_sft_rl.run_experiment import (  # noqa: E402
    Experiment as SpreadsheetExperimentV1,
    evaluate_workbook,
    json_text,
    read_json,
    render_prompt,
    sha256_file,
    utc_now,
    write_json,
)
from harness.runtime.codex_adapter import DEFAULT_CODEX_BINARY  # noqa: E402
from harness.runtime.codex_adapter import run_candidate as run_codex_candidate  # noqa: E402
from harness.semantic_actions import codex_trace_actions, semantic_ned  # noqa: E402
from harness.training.lifecycle import LaunchRecorder, reconcile_stale_launches  # noqa: E402
from harness.training.search import (  # noqa: E402
    build_selection_folds,
    candidate_plan,
    deterministic_partition,
    fold_for_iteration,
    shortlist_candidates,
)
from harness.training.stht import (  # noqa: E402
    classify_candidate_group,
    resolve_probe_summary_path,
    select_teacher_tasks,
    summarize_probe_candidate_budgets,
    summarize_probe_records,
)
from harness.training.usage import recover_usage  # noqa: E402


DEFAULT_CONFIG = PROJECT_ROOT / "harness" / "training" / "configs" / "spreadsheetbench-v3.json"
TRAINING_ROOT = PROJECT_ROOT / "harness" / "training"
SHARED_CONFIG_ROOT = TRAINING_ROOT / "configs"
LEGACY_RUNNER = PROJECT_ROOT / "experiments" / "spreadsheet_sft_rl" / "run_experiment.py"
RESPONSES_PROXY = PROJECT_ROOT / "harness" / "runtime" / "openai_responses_proxy.py"
CODEX_CLI = Path(os.environ.get(
    "HARNESS_CODEX_BINARY",
    str(DEFAULT_CODEX_BINARY),
))

SFT_SUPERVISION_CONDITIONS = {
    "correct",
    "shuffled",
    "corrupted",
    "no_trace",
    "self_contrast",
}
RL_REWARD_POLICIES = {
    "accuracy_first",
    "success_first_lexicographic",
    "cost_aware_lexicographic",
    "step_aware_lexicographic",
    "verification_aware_lexicographic",
}

@contextlib.contextmanager
def responses_proxy(upstream, output_root):
    proxy_root = Path(output_root) / ".responses-proxy" / "run-{}".format(os.getpid())
    proxy_root.mkdir(parents=True, exist_ok=True)
    ready_path = proxy_root / "ready.json"
    ready_path.unlink(missing_ok=True)
    stdout_handle = (proxy_root / "stdout.log").open("a", encoding="utf-8")
    stderr_handle = (proxy_root / "stderr.log").open("a", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, str(RESPONSES_PROXY), "--upstream", upstream,
         "--ready-file", str(ready_path),
         "--request-log", str(proxy_root / "requests.jsonl")],
        cwd=str(PROJECT_ROOT), stdout=stdout_handle, stderr=stderr_handle,
    )
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            if ready_path.is_file():
                yield read_json(ready_path)["baseUrl"]
                return
            if process.poll() is not None:
                raise RuntimeError("Responses proxy exited before becoming ready")
            time.sleep(0.1)
        raise RuntimeError("Responses proxy readiness timed out")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        stdout_handle.close()
        stderr_handle.close()


def build_positive_training_schedule(tasks, teacher_task_ids, task_limit=None, example_count=None):
    eligible = [task for task in tasks if task["id"] in teacher_task_ids]
    if task_limit is not None:
        eligible = eligible[:int(task_limit)]
    if not eligible:
        raise ValueError("positive-only SFT has no eligible training tasks")
    if example_count is None:
        return eligible
    return [eligible[index % len(eligible)] for index in range(int(example_count))]

def retained_candidate_timeline(state):
    history = sorted(state.get("history") or [], key=lambda item: int(item["iteration"]))
    initialization = state.get("initialization") or {}
    if history:
        candidate_id = history[0].get("parent") or "pi-initial-v1"
    else:
        candidate_id = (
            initialization.get("destinationCandidateId")
            or state.get("currentCandidateId")
            or "pi-initial-v1"
        )
    timeline = [{"iteration": 0, "candidateId": candidate_id, "accepted": False}]
    for decision in history:
        if decision.get("accepted") and decision.get("child"):
            candidate_id = decision["child"]
        timeline.append({
            "iteration": int(decision["iteration"]),
            "candidateId": candidate_id,
            "accepted": bool(decision.get("accepted")),
        })
    return timeline


def _corrupt_sequence(items, randomizer):
    if not items:
        return []
    shuffled = copy.deepcopy(items)
    randomizer.shuffle(shuffled)
    keep_count = max(1, (len(shuffled) * 2 + 2) // 3)
    return shuffled[:keep_count]


def _corrupt_events(events, randomizer):
    blocks = []
    index = 0
    while index < len(events):
        block = [copy.deepcopy(events[index])]
        if (
            events[index].get("type") == "tool_call"
            and index + 1 < len(events)
            and events[index + 1].get("type") == "tool_result"
        ):
            block.append(copy.deepcopy(events[index + 1]))
            index += 1
        blocks.append(block)
        index += 1
    corrupted_blocks = _corrupt_sequence(blocks, randomizer)
    corrupted = [event for block in corrupted_blocks for event in block]
    if len(blocks) == 1:
        for event in corrupted:
            if event.get("type") == "tool_call":
                event["args"] = {}
            elif event.get("type") == "tool_result":
                event["result"] = ""
    for index, event in enumerate(corrupted, 1):
        event["eventId"] = "e{:04d}".format(index)
    return corrupted


def prepare_sft_supervision(
    teachers, condition, seed, corruption_target="unrelated_workbook_region"
):
    if condition not in SFT_SUPERVISION_CONDITIONS:
        raise ValueError("unknown SFT supervision condition: {}".format(condition))
    records = {item["taskId"]: copy.deepcopy(item) for item in teachers}
    mapping = {task_id: task_id for task_id in records}
    if condition == "shuffled":
        successful_ids = sorted(
            task_id for task_id, item in records.items() if item["score"]["hardSuccess"]
        )
        order = list(successful_ids)
        random.Random("{}:shuffled".format(seed)).shuffle(order)
        if len(order) > 1:
            for index, task_id in enumerate(order):
                mapping[task_id] = order[(index + 1) % len(order)]

    transformed = []
    report = []
    for task_id in sorted(records):
        source_task_id = mapping[task_id]
        record = copy.deepcopy(records[source_task_id])
        record["taskId"] = task_id
        original_action_count = len((record.get("trace") or {}).get("semanticActions") or [])
        original_event_count = len((record.get("trace") or {}).get("events") or [])
        if condition == "corrupted" and record["score"]["hardSuccess"]:
            randomizer = random.Random("{}:corrupted:{}".format(seed, task_id))
            trace = record.setdefault("trace", {})
            trace["semanticActions"] = _corrupt_sequence(
                trace.get("semanticActions") or [], randomizer
            )
            if trace["semanticActions"]:
                first_action = dict(trace["semanticActions"][0])
                first_action["target"] = corruption_target
                trace["semanticActions"][0] = first_action
            trace["events"] = _corrupt_events(trace.get("events") or [], randomizer)
        record["supervisionTransform"] = {
            "condition": condition,
            "targetTaskId": task_id,
            "sourceTaskId": source_task_id,
            "seed": seed,
        }
        transformed.append(record)
        report.append({
            **record["supervisionTransform"],
            "teacherHardSuccess": record["score"]["hardSuccess"],
            "originalActionCount": original_action_count,
            "transformedActionCount": len((record.get("trace") or {}).get("semanticActions") or []),
            "originalEventCount": original_event_count,
            "transformedEventCount": len((record.get("trace") or {}).get("events") or []),
        })
    return transformed, report

def load_self_contrast_records(root, tasks):
    records = []
    for task in tasks:
        path = Path(root) / task["id"] / "evidence.json"
        if not path.is_file():
            continue
        evidence = read_json(path)
        if not evidence.get("hasPairedContrast"):
            continue
        success = copy.deepcopy(evidence.get("bestSuccess"))
        failure = copy.deepcopy(evidence.get("bestFailure"))
        if not success or not failure:
            continue
        success["taskId"] = task["id"]
        success["contrastFailure"] = failure
        success["contrastEvidence"] = {
            "attemptCount": evidence.get("attemptCount"),
            "successCount": evidence.get("successCount"),
            "failureCount": evidence.get("failureCount"),
        }
        records.append(success)
    return records


def trace_tool_call_count(result):
    return sum(
        1 for event in (result.get("trace") or {}).get("events") or []
        if event.get("type") == "tool_call"
    )


def trace_semantic_action_count(result):
    return len((result.get("trace") or {}).get("semanticActions") or [])


def distinct_successful_strategies(results):
    distinct = {}
    for result in results:
        if not (result.get("score") or {}).get("hardSuccess"):
            continue
        signature = json_text((result.get("trace") or {}).get("semanticActions") or [])
        distinct.setdefault(signature, result)
    return list(distinct.values())


def fix_regression_table(parent_summary, child_summary):
    parent = {item["taskId"]: item for item in parent_summary.get("taskScores", [])}
    child = {item["taskId"]: item for item in child_summary.get("taskScores", [])}
    table = {"fixed": [], "regressed": [], "stillFailing": [], "stillPassing": []}
    for task_id in sorted(set(parent) & set(child)):
        before = bool(parent[task_id]["hardSuccess"])
        after = bool(child[task_id]["hardSuccess"])
        if not before and after:
            table["fixed"].append(task_id)
        elif before and not after:
            table["regressed"].append(task_id)
        elif before:
            table["stillPassing"].append(task_id)
        else:
            table["stillFailing"].append(task_id)
    table["netGain"] = len(table["fixed"]) - len(table["regressed"])
    return table


def component_relative_path(value, component):
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe patch path: {}".format(relative))
    parts = relative.parts
    if len(parts) >= 2 and parts[:2] == ("components", component):
        parts = parts[2:]
    elif parts and parts[0] == "components":
        raise ValueError("patch path targets a different component: {}".format(relative))
    if not parts:
        raise ValueError("patch path must name a file within component {}".format(component))
    return Path(*parts).as_posix()


class SpreadsheetExperiment(SpreadsheetExperimentV1):
    def call_modifier(self, stage, system_prompt, user_prompt, output_dir, validator):
        output_dir = Path(output_dir)
        parsed_path = output_dir / "parsed.json"
        if parsed_path.is_file():
            try:
                cached = read_json(parsed_path)
                validator(cached)
                return cached
            except (OSError, TypeError, ValueError):
                parsed_path.unlink(missing_ok=True)
        transport_attempts = int(
            self.config.get("engineeringPolicy", {}).get("modifierTransportAttempts", 8)
        )
        for transport_attempt in range(1, transport_attempts + 1):
            transport_error = None
            try:
                return super().call_modifier(
                    stage, system_prompt, user_prompt, output_dir, validator
                )
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as error:
                transport_error = error
                retryable = True
                status_code = None
                response_text = None
            except requests.exceptions.HTTPError as error:
                transport_error = error
                response = error.response
                status_code = response.status_code if response is not None else None
                response_text = response.text if response is not None else None
                retryable = status_code == 429 or (status_code is not None and status_code >= 500)
            if not retryable or transport_attempt >= transport_attempts:
                raise transport_error
            delay = min(120, 2 ** transport_attempt)
            write_json(
                output_dir / "transport-error-{:02d}.json".format(transport_attempt),
                {
                    "stage": stage,
                    "attempt": transport_attempt,
                    "statusCode": status_code,
                    "errorType": type(transport_error).__name__,
                    "message": str(transport_error),
                    "response": response_text,
                    "retryDelaySeconds": delay,
                    "recordedAt": utc_now(),
                },
            )
            self.event(
                "modifier_transport_retry",
                stage=stage,
                attempt=transport_attempt,
                status=status_code,
                delaySeconds=delay,
                path=str(output_dir),
            )
            time.sleep(delay)

    def prepare_child_with_cached_proposal(
        self, method, parent_id, child_id, allowed_components, validator
    ):
        child_path = self.candidate_root(method) / child_id
        patch = None
        if child_path.exists():
            proposal_path = child_path / "proposal.json"
            if proposal_path.is_file():
                try:
                    patch = read_json(proposal_path)
                    validator(patch)
                except (OSError, TypeError, ValueError):
                    patch = None
            shutil.rmtree(child_path)
        child = self.create_child(method, parent_id, child_id, allowed_components)
        if patch is not None:
            write_json(child / "proposal.json", patch)
        return child, patch

    def __init__(self, config_path):
        super().__init__(config_path)
        self.configure_runtime_harness()
        self.teacher_policy = self.config.get("teacherPolicy", {
            "attempts": int(self.training["teacherAttempts"]),
            "requireEvaluatorVerifiedPositive": True,
            "failureAwareDiagnostics": False,
            "fallbackTeacher": None,
        })
        self.reward_policy = self.config.get("rewardPolicy", {
            "rl": "accuracy_first",
            "sft": "mean_ned",
            "sftSuccessNonRegression": False,
            "recordPairedSuccessTransitions": True,
        })
        self.reward_policy.setdefault("sft", "mean_ned")
        if self.reward_policy["rl"] not in RL_REWARD_POLICIES:
            raise ValueError("unknown RL reward policy: {}".format(self.reward_policy["rl"]))
        if self.reward_policy["sft"] not in {"mean_ned", "success_first_lexicographic"}:
            raise ValueError("unknown SFT reward policy: {}".format(self.reward_policy["sft"]))
        self.training["teacherAttempts"] = int(self.teacher_policy["attempts"])
        self.sft_supervision = self.config.get("sftSupervision", {
            "condition": "correct",
            "seed": 20260916,
        })
        if self.sft_supervision["condition"] not in SFT_SUPERVISION_CONDITIONS:
            raise ValueError(
                "unknown SFT supervision condition: {}".format(
                    self.sft_supervision["condition"]
                )
            )
        configured_node = self.config.get("runtime", {}).get("nodePath")
        if configured_node:
            self.node = Path(configured_node)

    def configure_runtime_harness(self):
        self.runtime_harness = self.config.get("runtimeHarness", "pi")
        if self.runtime_harness not in {"pi", "codex"}:
            raise ValueError("unsupported runtimeHarness: {}".format(self.runtime_harness))
        self.initial_candidate_id = self.config.get(
            "initialCandidateId", "{}-initial-v1".format(self.runtime_harness)
        )
        self.initial_candidate_source = (
            PROJECT_ROOT / "harness" / "candidates" / self.initial_candidate_id
        )
        self.config.setdefault("evaluationPolicy", {})["initialCandidateId"] = (
            self.initial_candidate_id
        )
        protocol = self.config["splitProtocol"]
        source_tasks = self.tasks["train"] + self.tasks["validation"]
        partition = deterministic_partition(
            source_tasks,
            protocol["patchDevelopmentCount"],
            protocol["onlineSelectionCount"],
            protocol["internalHoldoutCount"],
            protocol["splitSeed"],
        )
        self.tasks["train"] = partition["development"]
        self.tasks["validation"] = partition["selection"]
        self.tasks["holdout"] = partition["holdout"]
        self.selection_folds = build_selection_folds(
            self.tasks["validation"],
            protocol["selectionFoldCount"],
            protocol["selectionFoldSeed"],
        )
        non_test_ids = {task["id"] for tasks in partition.values() for task in tasks}
        test_ids = {task["id"] for task in self.tasks["test"]}
        if non_test_ids & test_ids:
            raise ValueError("non-test partition overlaps final test")

    def partition_manifest(self):
        protocol = self.config["splitProtocol"]
        return {
            "schemaVersion": 1,
            "sourceSplits": protocol["sourceSplits"],
            "splitSeed": protocol["splitSeed"],
            "selectionFoldSeed": protocol["selectionFoldSeed"],
            "patchDevelopment": [task["id"] for task in self.tasks["train"]],
            "onlineSelection": [task["id"] for task in self.tasks["validation"]],
            "internalHoldout": [task["id"] for task in self.tasks["holdout"]],
            "selectionFolds": {
                "fold-{:02d}".format(index): [task["id"] for task in fold]
                for index, fold in enumerate(self.selection_folds, 1)
            },
            "finalTest": [task["id"] for task in self.tasks["test"]],
        }

    def initialize_arm(self, method):
        state_path = self.output_root / "checkpoints" / (method + ".json")
        initialization = self.config.get("armInitialization", {}).get(method)
        if state_path.exists():
            return super().initialize_arm(method)
        if not initialization and self.runtime_harness != "pi":
            root = self.candidate_root(method)
            root.mkdir(parents=True, exist_ok=True)
            destination = root / self.initial_candidate_id
            if not destination.exists():
                shutil.copytree(str(self.initial_candidate_source), str(destination))
            self.validate_candidate(destination, root)
            state = {
                "schemaVersion": 1,
                "method": method,
                "status": "initialized",
                "iteration": 0,
                "currentCandidateId": self.initial_candidate_id,
                "history": [],
                "updatedAt": utc_now(),
            }
            write_json(state_path, state)
            return state
        if not initialization:
            return super().initialize_arm(method)

        source_method = initialization.get("sourceMethod")
        source_root = Path(initialization.get("sourceRoot", self.output_root))
        source_id = initialization.get("sourceCandidateId")
        match_selection = initialization.get("profileMatchSelection")
        if match_selection:
            match_path = Path(match_selection["path"])
            if not match_path.is_absolute():
                match_path = (PROJECT_ROOT / match_path).resolve()
            if not match_path.is_file():
                raise RuntimeError("missing profile-match report: {}".format(match_path))
            match_report = read_json(match_path)
            match = (match_report.get("matches") or {}).get(match_selection["target"])
            selected = (match or {}).get("selected")
            if not selected:
                raise RuntimeError(
                    "no eligible profile match for {} in {}".format(
                        match_selection["target"], match_path
                    )
                )
            source_root = Path(selected["sourceRoot"])
            source_method = selected["sourceMethod"]
            source_id = selected["candidateId"]
        if not source_root.is_absolute():
            source_root = (PROJECT_ROOT / source_root).resolve()
        if not source_method:
            raise ValueError("armInitialization.{}.sourceMethod is required".format(method))
        source_state_path = source_root / "checkpoints" / (source_method + ".json")
        if not source_state_path.is_file():
            raise RuntimeError("missing source checkpoint for {}: {}".format(method, source_state_path))
        source_state = read_json(source_state_path)
        if source_state.get("status") != "trained":
            raise RuntimeError(
                "cannot initialize {} from {} before source training completes".format(
                    method, source_method
                )
            )

        source_id = source_id or source_state["currentCandidateId"]
        source_candidate = source_root / "runs" / source_method / "candidates" / source_id
        if not source_candidate.is_dir():
            raise RuntimeError("missing source candidate for {}: {}".format(method, source_candidate))
        destination_id = initialization.get("destinationCandidateId", "{}-init".format(method))
        destination_root = self.candidate_root(method)
        destination_root.mkdir(parents=True, exist_ok=True)
        destination = destination_root / destination_id
        if not destination.exists():
            shutil.copytree(str(source_candidate), str(destination))
        manifest_path = destination / "manifest.json"
        manifest = read_json(manifest_path)
        manifest["harnessId"] = destination_id
        manifest["parentId"] = None
        manifest["allowedMutations"] = []
        manifest["status"] = "accepted"
        manifest["notes"] = "Initialized {} from {}/{}.".format(
            method, source_method, source_id
        )
        write_json(manifest_path, manifest)
        self.validate_candidate(destination, destination_root, refresh=True)
        state = {
            "schemaVersion": 1,
            "method": method,
            "status": "initialized",
            "iteration": 0,
            "currentCandidateId": destination_id,
            "history": [],
            "initialization": {
                "sourceRoot": str(source_root),
                "sourceMethod": source_method,
                "sourceCandidateId": source_id,
            },
            "updatedAt": utc_now(),
        }
        write_json(state_path, state)
        return state

    def initial_candidate(self):
        candidate_id = self.config.get("evaluationPolicy", {}).get(
            "initialCandidateId", "pi-initial-v1"
        )
        methods = ["sft_only"]
        methods.extend(self.config.get("evaluationPolicy", {}).get("methods") or [])
        methods.extend(("rl_only", "rl_full", "rl_skill_then_full"))
        runs_root = self.output_root / "runs"
        if runs_root.is_dir():
            methods.extend(path.name for path in runs_root.iterdir() if path.is_dir())

        checked = []
        for method in dict.fromkeys(methods):
            candidate = self.candidate_root(method) / candidate_id
            checked.append(candidate)
            if (
                candidate.is_dir()
                and (candidate / "manifest.json").is_file()
                and (candidate / "components" / "W" / "middleware.json").is_file()
            ):
                return candidate
        raise RuntimeError(
            "missing valid Initial candidate {} (checked: {})".format(
                candidate_id, ", ".join(str(path) for path in checked)
            )
        )

    def prepare(self):
        reconcile_stale_launches(self.output_root)
        super().prepare()

        shutil.copy2(SHARED_CONFIG_ROOT / "pi-models.json", self.pi_agent_dir / "models.json")
        shutil.copy2(SHARED_CONFIG_ROOT / "pi-settings.json", self.pi_agent_dir / "settings.json")

        snapshots = self.output_root / "artifacts" / "source-snapshots"
        source_files = {
            "spreadsheetbench.py": Path(__file__),
            "legacy-base-runner.py": LEGACY_RUNNER,
            "component_scheduler.py": TRAINING_ROOT / "search" / "component_scheduler.py",
            "selection_protocol.py": TRAINING_ROOT / "search" / "selection_protocol.py",
            "lifecycle.py": TRAINING_ROOT / "lifecycle.py",
            "usage.py": TRAINING_ROOT / "usage.py",
            "stht.py": TRAINING_ROOT / "stht.py",
            "search_policy.json": TRAINING_ROOT / "search_policy.json",
            self.config_path.name: self.config_path,
            "pi-models.json": SHARED_CONFIG_ROOT / "pi-models.json",
            "pi-settings.json": SHARED_CONFIG_ROOT / "pi-settings.json",
        }
        for name, path in source_files.items():
            shutil.copy2(path, snapshots / name)

        partition_path = self.output_root / "configs" / "task-partition.json"
        partition = self.partition_manifest()
        if partition_path.exists() and read_json(partition_path) != partition:
            raise RuntimeError("existing task partition differs from the configured deterministic partition")
        write_json(partition_path, partition)
        write_json(snapshots / "task-partition.json", partition)

        runtime_path = snapshots / "runtime.json"
        runtime = read_json(runtime_path) if runtime_path.exists() else {"schemaVersion": 1}
        runtime.update({
            "schemaVersion": self.config.get("schemaVersion", 2),
            "preparedAt": utc_now(),
            "entrypoint": "harness/training/runners/spreadsheetbench.py",
            "entrypointSha256": sha256_file(Path(__file__)),
            "legacyBaseRunnerSha256": sha256_file(LEGACY_RUNNER),
            "componentSchedulerSha256": sha256_file(TRAINING_ROOT / "search" / "component_scheduler.py"),
            "selectionProtocolSha256": sha256_file(TRAINING_ROOT / "search" / "selection_protocol.py"),
            "lifecycleSha256": sha256_file(TRAINING_ROOT / "lifecycle.py"),
            "usageRecoverySha256": sha256_file(TRAINING_ROOT / "usage.py"),
            "searchPolicySha256": sha256_file(TRAINING_ROOT / "search_policy.json"),
            "experimentConfigSha256": sha256_file(self.config_path),
            "taskPartitionSha256": sha256_file(partition_path),
            "piModelsConfigSha256": sha256_file(SHARED_CONFIG_ROOT / "pi-models.json"),
            "piSettingsConfigSha256": sha256_file(SHARED_CONFIG_ROOT / "pi-settings.json"),
        })
        write_json(runtime_path, runtime)

        manifest_path = self.output_root / "manifests" / "experiment.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else {}
        manifest.update({
            "schemaVersion": self.config.get("schemaVersion", 2),
            "experimentId": self.config["experimentId"],
            "createdOn": manifest.get("createdOn", utc_now()[:10]),
            "status": manifest.get("status", "prepared"),
            "benchmark": "SpreadsheetBench",
            "splits": {
                "patchDevelopment": len(self.tasks["train"]),
                "onlineSelection": len(self.tasks["validation"]),
                "internalHoldout": len(self.tasks["holdout"]),
                "test": len(self.tasks["test"]),
                "selectionFolds": len(self.selection_folds),
            },
            "methods": self.config.get("evaluationPolicy", {}).get("methods") or [
                "sft_only", "rl_only", "rl_full", "rl_skill_then_full"
            ],
            "commonInitialHarness": "pi-initial-v1",
            "models": {
                role: {"provider": model["provider"], "model": model["model"]}
                for role, model in self.config["models"].items()
            },
            "training": {
                **self.training,
                "sftSelectionGate": self.config["training"]["acceptanceRule"]["sft_only"],
                "rlSelectionGate": self.config["training"]["acceptanceRule"]["rl"],
                "parentChildPairing": "same rotating selection fold",
                "fullHarnessExploration": "one P, S, T, W, and L candidate per iteration",
                "stagedExploration": "S-only first, then one P, S, T, W, and L candidate per iteration",
            },
            "dataUsage": {
                "patchDevelopment": "modifier-visible trajectories and candidate prefiltering",
                "onlineSelection": "acceptance feedback only; task contents and traces are hidden from modifier",
                "internalHoldout": "evaluated once after training; never used for candidate acceptance",
                "finalTest": "evaluated only after training",
            },
            "teacherPolicy": self.teacher_policy,
            "teacherSourceRoot": str(self.teacher_source_root()),
            "sftSupervision": self.sft_supervision,
            "rewardPolicy": self.reward_policy,
            "engineeringPolicy": self.config.get("engineeringPolicy", {}),
            "runtime": {
                "nodePath": str(self.node),
                "nodeSha256": sha256_file(self.node) if self.node.is_file() else None,
                "piBundlePath": str(self.pi_cli),
                "piBundleSha256": sha256_file(self.pi_cli) if self.pi_cli.is_file() else None,
            },
            "sourceOfTruth": "harness/training",
            "sourceSnapshot": "artifacts/source-snapshots",
            "taskPartition": "configs/task-partition.json",
            "preparedAt": utc_now(),
        })
        write_json(manifest_path, manifest)
        self.event(
            "training_prepared",
            entrypointSha256=runtime["entrypointSha256"],
            searchPolicySha256=runtime["searchPolicySha256"],
            taskPartitionSha256=runtime["taskPartitionSha256"],
        )

    def training_batches(self):
        batch_size = int(self.training["batchSize"])
        iteration_count = int(self.training["iterations"])
        expected = batch_size * iteration_count
        if len(self.tasks["train"]) != expected:
            raise ValueError(
                "patch-development count must equal batchSize * iterations ({} != {})".format(
                    len(self.tasks["train"]), expected
                )
            )
        return [
            self.tasks["train"][index:index + batch_size]
            for index in range(0, len(self.tasks["train"]), batch_size)
        ]

    def tasks_from_manifest(self, split, path_value):
        path = Path(path_value)
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        manifest = read_json(path)
        tasks_by_id = {task["id"]: task for task in self.tasks[split]}
        unknown = [task_id for task_id in manifest["taskIds"] if task_id not in tasks_by_id]
        if unknown:
            raise ValueError("task manifest contains IDs outside {}: {}".format(split, unknown))
        return [tasks_by_id[task_id] for task_id in manifest["taskIds"]]

    def reward_training_batches(self):
        path_value = self.training.get("taskIdsPath")
        if not path_value:
            return self.training_batches()
        tasks = self.tasks_from_manifest("train", path_value)
        example_count = int(self.training.get(
            "trainingExampleCount",
            int(self.training["batchSize"]) * int(self.training["iterations"]),
        ))
        if not tasks:
            raise ValueError("reward training task manifest is empty")
        schedule = [tasks[index % len(tasks)] for index in range(example_count)]
        batch_size = int(self.training["batchSize"])
        batches = [schedule[index:index + batch_size] for index in range(0, len(schedule), batch_size)]
        if len(batches) != int(self.training["iterations"]) or any(len(batch) != batch_size for batch in batches):
            raise ValueError("reward trainingExampleCount must equal batchSize * iterations")
        return batches

    def reward_selection_context(self, iteration):
        path_value = self.training.get("selectionTaskIdsPath")
        if not path_value:
            return self.selection_context(iteration)
        tasks = self.tasks_from_manifest("validation", path_value)
        fold_count = min(int(self.config["splitProtocol"]["selectionFoldCount"]), len(tasks))
        folds = build_selection_folds(
            tasks,
            fold_count,
            int(self.config["splitProtocol"]["selectionFoldSeed"]),
        )
        return fold_for_iteration(folds, iteration)

    def validate_training_reflection(self, value, iteration):
        required = {"schemaVersion", "iteration", "patterns", "discardedHypotheses", "nextPriorities"}
        if set(value) != required:
            raise ValueError("training reflection fields do not match schema")
        if value["schemaVersion"] != 1 or int(value["iteration"]) != int(iteration):
            raise ValueError("training reflection version or iteration mismatch")
        if not all(isinstance(value[key], list) for key in ("patterns", "discardedHypotheses", "nextPriorities")):
            raise ValueError("training reflection lists are malformed")

    def selection_context(self, iteration):
        return fold_for_iteration(self.selection_folds, iteration)

    def selection_summary(self, method, candidate_id, candidate, fold_id, fold_tasks, iteration_root, teachers=None):
        cache_path = self.output_root / "runs" / method / "selection-cache" / fold_id / (candidate_id + ".json")
        if cache_path.exists():
            return read_json(cache_path)
        results = self.run_task_set(
            fold_tasks,
            candidate,
            "actor",
            iteration_root / "selection" / fold_id / candidate_id,
        )
        summary = self.summarize_results(results, teachers)
        if teachers:
            write_json(iteration_root / "selection" / fold_id / candidate_id / "summary.json", summary)
            write_json(iteration_root / "selection" / fold_id / candidate_id / "summary-with-ned.json", summary)
        write_json(cache_path, summary)
        return summary

    def stht_policy(self):
        policy = self.config.get("stht")
        if not policy:
            raise ValueError("STHT command requires a top-level stht configuration")
        return policy

    def run_stht_probe(self):
        policy = self.stht_policy()
        method = policy.get("probeMethod", "stht_probe")
        state = self.initialize_arm(method)
        parent_id = state["currentCandidateId"]
        parent = self.candidate_root(method) / parent_id
        candidate_count = int(policy.get("probeCandidates", 5))
        report_budgets = sorted({
            int(value)
            for value in policy.get("reportCandidateBudgets", [candidate_count])
        })
        if not report_budgets or report_budgets[0] < 1 or report_budgets[-1] > candidate_count:
            raise ValueError("STHT reportCandidateBudgets must be between 1 and probeCandidates")
        mode = policy.get("downstreamMode", "full")
        plan = candidate_plan(
            mode,
            1,
            candidate_count,
            int(self.training.get("stagedSkillIterations", 5)),
        )
        visible_components = sorted({item["component"] for item in plan})
        teacher_by_id = {item["taskId"]: item for item in self.selected_teachers("train")}
        probe_root = self.output_root / "artifacts" / "stht" / "probe"
        records = []

        for task in self.tasks["train"]:
            task_root = probe_root / "tasks" / task["id"]
            record_path = task_root / "record.json"
            if record_path.exists():
                records.append(read_json(record_path))
                continue

            if task_root.exists():
                safe_task_id = task["id"].replace("/", "-")
                for stale_child in self.candidate_root(method).glob(
                    "stht-probe-{}-*".format(safe_task_id)
                ):
                    shutil.rmtree(str(stale_child))
                shutil.rmtree(str(task_root))
                self.event("stht_probe_incomplete_task_reset", taskId=task["id"])

            parent_result = self.run_task_set(
                [task], parent, "actor", task_root / "parent-rollout"
            )[0]
            parent_summary = self.summarize_results([parent_result])
            diagnosis_prompt = render_prompt("rl/component-attribution.md", {
                "PARENT_HARNESS_ID": parent_id,
                "REWARD_CONTRACT": self.rl_reward_contract(),
                "TRAIN_BATCH_RESULTS": json_text([{
                    "taskId": task["id"],
                    "score": parent_result["score"],
                }]),
                "OBSERVABLE_TRACES": json_text([{
                    "taskId": task["id"],
                    "events": parent_result["trace"]["events"],
                }]),
                "HARNESS_COMPONENT_SUMMARIES": json_text(
                    self.component_files(parent, visible_components)
                ),
                "COST_SUMMARY": json_text(parent_summary),
            })
            diagnosis = self.call_modifier(
                "stht_probe_component_attribution",
                self.modifier_system(
                    "rl-component-attribution.schema.json", ",".join(visible_components)
                ),
                diagnosis_prompt,
                task_root / "diagnosis",
                lambda value: self.validate_diagnosis(value, "component attribution"),
            )

            candidates = []
            for item in plan:
                component = item["component"]
                slot = item["slot"]
                safe_task_id = task["id"].replace("/", "-")
                child_id = "stht-probe-{}-{}".format(safe_task_id, slot.lower())
                child = self.create_child(method, parent_id, child_id, [component])
                patch_prompt = render_prompt("rl/component-conditioned-patch.md", {
                    "PARENT_HARNESS_ID": parent_id,
                    "TARGET_COMPONENT": component,
                    "CANDIDATE_SLOT": slot,
                    "REWARD_CONTRACT": self.rl_reward_contract(),
                    "COMPONENT_FILES": json_text(
                        self.component_files(parent, ("P", "S", "T", "W", "L"))
                    ),
                    "COMPONENT_DIAGNOSIS": json_text(diagnosis),
                    "PATCH_HISTORY": "[]",
                    "COMPONENT_ROOT": "components/{}".format(component),
                })
                patch = self.call_modifier(
                    "stht_probe_component_patch_{}".format(slot.lower()),
                    self.modifier_system("rl-harness-patch.schema.json", component),
                    patch_prompt,
                    task_root / "patches" / slot,
                    lambda value, target=component: self.validate_component_patch(value, target),
                )
                write_json(child / "proposal.json", patch)
                self.apply_full_patch(child, patch)
                self.validate_candidate(child, self.candidate_root(method), refresh=True)
                result = self.run_task_set(
                    [task], child, "actor", task_root / "candidates" / child_id
                )[0]
                manifest_path = child / "manifest.json"
                manifest = read_json(manifest_path)
                manifest["status"] = "probe_only"
                write_json(manifest_path, manifest)
                candidates.append({
                    "candidateId": child_id,
                    "component": component,
                    "slot": slot,
                    "decision": patch["decision"],
                    "score": result["score"],
                })

            classification = classify_candidate_group(
                [candidate["score"] for candidate in candidates]
            )
            teacher = teacher_by_id.get(task["id"])
            parent_teacher_ned = None
            if teacher and teacher["score"]["hardSuccess"]:
                parent_teacher_ned = semantic_ned(
                    parent_result["trace"].get("semanticActions") or [],
                    teacher["trace"].get("semanticActions") or [],
                )
            record = {
                "schemaVersion": 1,
                "taskId": task["id"],
                "parentHarnessId": parent_id,
                "parentScore": parent_result["score"],
                "parentTeacherNed": parent_teacher_ned,
                "teacherVerified": bool(teacher and teacher["score"]["hardSuccess"]),
                "candidates": candidates,
                **classification,
            }
            write_json(record_path, record)
            records.append(record)
            self.event(
                "stht_probe_task_completed",
                taskId=task["id"],
                category=record["category"],
                successCount=record["successCount"],
                candidateCount=record["candidateCount"],
            )
            write_json(probe_root / "summary.json", {
                "schemaVersion": 1,
                "probeCandidates": candidate_count,
                "reportCandidateBudgets": report_budgets,
                "downstreamMode": mode,
                "records": records,
                "candidateBudgetSummaries": summarize_probe_candidate_budgets(
                    records, report_budgets
                ),
                **summarize_probe_records(records),
            })
            self.write_usage_ledger()

        summary = {
            "schemaVersion": 1,
            "probeCandidates": candidate_count,
            "reportCandidateBudgets": report_budgets,
            "downstreamMode": mode,
            "records": records,
            "candidateBudgetSummaries": summarize_probe_candidate_budgets(
                records, report_budgets
            ),
            **summarize_probe_records(records),
        }
        write_json(probe_root / "summary.json", summary)
        self.event("stht_probe_completed", summary=summarize_probe_records(records))
        self.write_usage_ledger()
        return summary

    def self_trace_policy(self):
        policy = self.config.get("selfTracePolicy")
        if not policy:
            raise ValueError("collect-self-traces requires a top-level selfTracePolicy configuration")
        return policy

    def collect_self_trace_task(self, task, candidate, split, attempts):
        trace_root = self.output_root / "runs" / "shared" / "self-traces" / split / task["id"]
        record_path = trace_root / "record.json"
        if record_path.exists():
            return read_json(record_path), True

        results = [
            self.run_rollout(
                task,
                candidate,
                "actor",
                trace_root / "attempt-{:02d}".format(attempt),
                attempt,
            )
            for attempt in range(1, attempts + 1)
        ]
        successes = [result for result in results if result["score"]["hardSuccess"]]
        failures = [result for result in results if not result["score"]["hardSuccess"]]
        best_success = max(
            successes,
            key=lambda result: (result["score"]["accuracy"], -result["attempt"]),
            default=None,
        )
        best_failure = max(
            failures,
            key=lambda result: (result["score"]["accuracy"], -result["attempt"]),
            default=None,
        )

        if best_success is not None:
            write_json(
                self.output_root / "runs" / "shared" / "self-success" / split / task["id"] / "selected.json",
                best_success,
            )
        write_json(
            self.output_root / "runs" / "shared" / "self-contrast" / split / task["id"] / "evidence.json",
            {
                "schemaVersion": 1,
                "taskId": task["id"],
                "attemptCount": len(results),
                "bestSuccess": best_success,
                "bestFailure": best_failure,
                "hasPairedContrast": best_success is not None and best_failure is not None,
            },
        )
        record = {
            "schemaVersion": 1,
            "taskId": task["id"],
            "attemptCount": len(results),
            "successCount": len(successes),
            "failureCount": len(failures),
            "hasSelfSuccess": best_success is not None,
            "hasPairedContrast": best_success is not None and best_failure is not None,
            "bestSuccessAttempt": best_success["attempt"] if best_success else None,
            "bestFailureAttempt": best_failure["attempt"] if best_failure else None,
        }
        write_json(record_path, record)
        return record, False

    def collect_self_traces(self):
        policy = self.self_trace_policy()
        attempts = int(policy.get("attemptsPerTask", 5))
        concurrency = max(1, int(policy.get("concurrency", self.training["actorConcurrency"])))
        splits = policy.get("splits", ["train"])
        if attempts < 1:
            raise ValueError("selfTracePolicy.attemptsPerTask must be positive")

        method = policy.get("method", "self_trace_collection")
        self.initialize_arm(method)
        candidate = self.candidate_root(method) / self.initial_candidate_id
        overall = {"schemaVersion": 1, "attemptsPerTask": attempts, "splits": {}}
        for split in splits:
            if split not in self.tasks:
                raise ValueError("unknown self-trace split: {}".format(split))
            records_by_id = {}
            self.event(
                "self_trace_collection_split_started",
                split=split,
                taskCount=len(self.tasks[split]),
                attemptsPerTask=attempts,
                concurrency=concurrency,
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {
                    executor.submit(
                        self.collect_self_trace_task, task, candidate, split, attempts
                    ): task["id"]
                    for task in self.tasks[split]
                }
                for future in concurrent.futures.as_completed(futures):
                    task_id = futures[future]
                    record, cached = future.result()
                    records_by_id[task_id] = record
                    self.event(
                        "self_trace_task_completed",
                        split=split,
                        taskId=task_id,
                        successCount=record["successCount"],
                        failureCount=record["failureCount"],
                        hasPairedContrast=record["hasPairedContrast"],
                        cached=cached,
                    )
                    if not cached:
                        self.write_usage_ledger()

            records = [records_by_id[task["id"]] for task in self.tasks[split]]
            task_count = len(records)
            summary = {
                "taskCount": task_count,
                "rolloutCount": sum(record["attemptCount"] for record in records),
                "selfSuccessTaskCount": sum(int(record["hasSelfSuccess"]) for record in records),
                "selfSuccessCoverage": (
                    sum(int(record["hasSelfSuccess"]) for record in records) / float(task_count)
                    if task_count else None
                ),
                "pairedContrastTaskCount": sum(
                    int(record["hasPairedContrast"]) for record in records
                ),
                "pairedContrastCoverage": (
                    sum(int(record["hasPairedContrast"]) for record in records) / float(task_count)
                    if task_count else None
                ),
                "records": records,
            }
            overall["splits"][split] = summary
            write_json(
                self.output_root / "artifacts" / "self-traces" / "{}-summary.json".format(split),
                summary,
            )
        write_json(self.output_root / "artifacts" / "self-traces" / "summary.json", overall)
        self.event("self_trace_collection_completed", summary=overall["splits"])
        self.write_usage_ledger()
        return overall

    def select_stht_supervision(self):
        policy = self.stht_policy()
        probe_path = resolve_probe_summary_path(
            self.output_root,
            policy.get("probeSourceRoot"),
        )
        if not probe_path.is_file():
            raise RuntimeError(
                "run the STHT reward probe before task selection: {}".format(probe_path)
            )
        probe = read_json(probe_path)
        records = probe.get("records")
        if not isinstance(records, list):
            raise ValueError("STHT probe summary records must be a list")
        expected_task_ids = {task["id"] for task in self.tasks["train"]}
        probe_task_ids = [record.get("taskId") for record in records]
        duplicate_task_ids = sorted({
            task_id for task_id in probe_task_ids
            if task_id is not None and probe_task_ids.count(task_id) > 1
        })
        missing_task_ids = sorted(expected_task_ids - set(probe_task_ids))
        unknown_task_ids = sorted(set(probe_task_ids) - expected_task_ids - {None})
        if duplicate_task_ids or missing_task_ids or unknown_task_ids or None in probe_task_ids:
            raise RuntimeError(
                "STHT probe is incomplete or inconsistent: expected {} unique tasks, got {}; "
                "missing={}, duplicates={}, unknown={}, missingTaskId={}".format(
                    len(expected_task_ids),
                    len(set(probe_task_ids) - {None}),
                    missing_task_ids,
                    duplicate_task_ids,
                    unknown_task_ids,
                    None in probe_task_ids,
                )
            )
        selection = select_teacher_tasks(
            records,
            self.selected_teachers("train"),
            policy["teacherBudget"],
            policy.get("selector", "all_failure"),
            policy.get("selectionSeed", 20260916),
        )
        selection.update({
            "schemaVersion": 1,
            "probeSourcePath": str(probe_path),
            "probeSourceSha256": sha256_file(probe_path),
            "probeSummary": summarize_probe_records(records),
        })
        selection_path = self.output_root / "artifacts" / "stht" / "selection.json"
        write_json(selection_path, selection)
        self.event(
            "stht_selection_completed",
            selector=selection["selector"],
            selectedTaskCount=selection["selectedTaskCount"],
            fallbackCount=selection["fallbackCount"],
        )
        return selection

    def run_rollout(self, task, candidate, model_role, output_dir, attempt=1):
        runtime_error = self.candidate_runtime_error(candidate)
        if runtime_error:
            result_path = output_dir / "result.json"
            if result_path.exists():
                return read_json(result_path)
            output_dir.mkdir(parents=True, exist_ok=True)
            event = {
                "eventId": "runtime-error",
                "type": "tool_result",
                "tool": "candidate_runtime",
                "isError": True,
                "result": runtime_error,
            }
            usage = {
                "input": 0,
                "output": 0,
                "cost": 0.0,
                "reported": False,
                "estimated": False,
                "costAvailable": False,
                "source": "missing",
            }
            result = {
                "schemaVersion": 1,
                "taskId": task["id"],
                "role": model_role,
                "candidateId": read_json(candidate / "manifest.json")["harnessId"],
                "attempt": attempt,
                "startedAt": utc_now(),
                "completedAt": utc_now(),
                "elapsedSeconds": 0.0,
                "returnCode": 2,
                "error": "invalid_candidate_runtime",
                "inputSha256": None,
                "outputSha256": None,
                "score": {
                    "hardSuccess": 0,
                    "accuracy": 0.0,
                    "matchCount": 0,
                    "totalCount": 1,
                    "mismatches": [{"reason": runtime_error}],
                },
                "trace": {
                    "events": [event],
                    "finalText": "",
                    "tokens": [],
                    "semanticActions": [],
                    "semanticActionVersion": "semantic-actions-v1",
                    "usage": usage,
                },
            }
            write_json(output_dir / "runtime-validation-error.json", {
                "schemaVersion": 1,
                "candidateId": result["candidateId"],
                "taskId": task["id"],
                "error": runtime_error,
            })
            write_json(result_path, result)
            self.event(
                "candidate_runtime_rejected",
                taskId=task["id"],
                candidateId=result["candidateId"],
                error=runtime_error,
            )
            return result
        if self.runtime_harness == "codex":
            return self.run_codex_rollout(task, candidate, model_role, output_dir, attempt)
        result = super().run_rollout(task, candidate, model_role, output_dir, attempt)
        usage = recover_usage(output_dir / "events.jsonl", output_dir / "system-prompt.txt")
        result["trace"]["usage"] = usage
        write_json(output_dir / "usage-recovery.json", usage)
        write_json(output_dir / "result.json", result)
        return result

    def codex_model_arguments(self, model, proxy_base_url):
        api_key_env = model.get("apiKeyEnv") or "QWEN_API_KEY"
        if not model.get("apiKeyEnv"):
            os.environ.setdefault(api_key_env, model.get("apiKey", "local"))
        return [
            "--dangerously-bypass-approvals-and-sandbox",
            "-c", 'model_provider="harness_gateway"',
            "-c", 'model_providers.harness_gateway.name="Harness Gateway"',
            "-c", 'model_providers.harness_gateway.base_url={}'.format(json.dumps(proxy_base_url)),
            "-c", 'model_providers.harness_gateway.env_key={}'.format(json.dumps(api_key_env)),
            "-c", 'model_providers.harness_gateway.wire_api="responses"',
            "-c", "model_providers.harness_gateway.requires_openai_auth=false",
            "-c", "model_providers.harness_gateway.supports_websockets=false",
        ]

    def codex_trace(self, output_dir, benchmark):
        events_path = output_dir / "events.jsonl"
        execution = read_json(output_dir / "execution.json")
        event_summary = execution.get("events") or {}
        usage_value = event_summary.get("usage") or {}
        return {
            "events": [],
            "finalText": event_summary.get("finalText") or "",
            "tokens": [],
            "semanticActions": codex_trace_actions(events_path, benchmark),
            "semanticActionVersion": "semantic-actions-v1",
            "usage": {
                "input": int(usage_value.get("input_tokens") or usage_value.get("input") or 0),
                "output": int(usage_value.get("output_tokens") or usage_value.get("output") or 0),
                "cost": 0.0,
                "reported": bool(usage_value),
                "estimated": False,
                "costAvailable": False,
                "source": "codex-events" if usage_value else "missing",
            },
        }

    def run_codex_rollout(self, task, candidate, model_role, output_dir, attempt=1):
        result_path = output_dir / "result.json"
        if result_path.is_file():
            return read_json(result_path)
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
                "TASK_ID": task["id"], "TASK_TEXT": task["instruction"],
                "PUBLIC_INPUTS": "workbook.xlsx",
                "OUTPUT_REQUIREMENTS": "Save the completed workbook as output.xlsx.",
                "WORKSPACE_POLICY": "the current task workspace only",
            }) + "\n\n" + prompt
        system_prompt = render_prompt("common/actor-system.md", {
            "BENCHMARK_NAME": "SpreadsheetBench",
            "WORKSPACE_POLICY": "the current task workspace only",
        })
        model = self.config["models"][model_role]
        started = utc_now()
        self.event("rollout_started", taskId=task["id"], role=model_role, path=str(output_dir))
        with responses_proxy(model["baseUrl"], output_dir) as proxy_base_url:
            execution = run_codex_candidate(
                candidate, workspace, output_dir, system_prompt + "\n\n" + prompt,
                codex_binary=CODEX_CLI, model=model["model"], timeout_seconds=1800,
                extra_args=self.codex_model_arguments(model, proxy_base_url),
            )
        case = self.task_case(task)
        score = evaluate_workbook(workspace / "output.xlsx", case["golden"], case["answerPosition"])
        result = {
            "schemaVersion": 1, "taskId": task["id"], "role": model_role,
            "candidateId": read_json(candidate / "manifest.json")["harnessId"],
            "attempt": attempt, "startedAt": started, "completedAt": utc_now(),
            "elapsedSeconds": execution.get("elapsedSeconds"),
            "returnCode": execution.get("returnCode"),
            "error": None if execution.get("status") == "completed" else execution.get("status"),
            "inputSha256": sha256_file(workspace / "workbook.xlsx"),
            "outputSha256": sha256_file(workspace / "output.xlsx") if (workspace / "output.xlsx").is_file() else None,
            "score": score, "trace": self.codex_trace(output_dir, "spreadsheetbench"),
        }
        write_json(result_path, result)
        self.event("rollout_completed", taskId=task["id"], role=model_role, path=str(output_dir), score=score["accuracy"])
        return result

    def candidate_runtime_error(self, candidate):
        tools_path = candidate / "components" / "T" / "tools.json"
        if tools_path.is_file():
            tool_config = read_json(tools_path)
            tools = tool_config.get("activeTools") or [
                "read", "bash", "edit", "write"
            ]
            if getattr(self, "runtime_harness", "pi") == "codex":
                selection_mode = tool_config.get(
                    "selectionMode", "inherit-codex-default"
                )
                if selection_mode != "inherit-codex-default" or tool_config.get(
                    "activeTools"
                ):
                    return (
                        "Codex does not expose a stable arbitrary built-in tool "
                        "allow-list; use T.configOverrides/features or MCP "
                        "enabled_tools instead"
                    )
                if tool_config.get("customTools"):
                    return "Codex custom tools must be represented as MCP servers"
            else:
                allowed_tools = {"read", "bash", "edit", "write", "grep", "find", "ls"}
                unsupported_tools = sorted(set(tools) - allowed_tools)
                if unsupported_tools:
                    return "candidate requested unsupported tools: {}".format(
                        unsupported_tools
                    )
        middleware_path = candidate / "components" / "W" / "middleware.json"
        middleware = read_json(middleware_path)
        for extension in middleware.get("extensions") or []:
            if not isinstance(extension, str):
                return (
                    "components/W/middleware.json extensions must contain relative string paths; "
                    "structured extension descriptors are unsupported"
                )
            suffix = Path(extension).suffix.lower()
            if suffix not in (".ts", ".js", ".mjs", ".cjs"):
                return (
                    "Pi middleware extensions must be JavaScript or TypeScript modules; "
                    "unsupported extension path: {}"
                ).format(extension)
        if getattr(self, "runtime_harness", "pi") == "codex":
            routing = middleware.get("routing") or {}
            if routing.get("mode", "single-model") != "single-model":
                return "Codex adapter currently supports only W.routing.mode=single-model"
            retry = middleware.get("retry") or {}
            if retry.get("mode", "inherit-codex-default") != "inherit-codex-default":
                return "Codex retry policy must be expressed through W.configOverrides"
            loop_path = candidate / "components" / "L" / "loop.json"
            if loop_path.is_file() and read_json(loop_path).get("maxTurns") is not None:
                return (
                    "Codex exec exposes one agent turn; enforce L budgets with "
                    "timeout/token limits"
                )
        return None

    def summarize_results(self, results, teacher_results=None):
        summary = super().summarize_results(results, teacher_results)
        usage_sources = {"reported": 0, "estimated": 0, "mixed": 0, "missing": 0}
        tool_calls = 0
        tool_errors = 0
        workspace_policy_errors = 0
        python_tracebacks = 0
        semantic_action_count = 0
        verified_task_count = 0
        for item in results:
            usage = item["trace"].get("usage") or {}
            if usage.get("reported") and usage.get("estimated"):
                usage_sources["mixed"] += 1
            elif usage.get("reported"):
                usage_sources["reported"] += 1
            elif usage.get("estimated"):
                usage_sources["estimated"] += 1
            else:
                usage_sources["missing"] += 1
            semantic_actions = item["trace"].get("semanticActions") or []
            semantic_action_count += len(semantic_actions)
            verified_task_count += int(any(
                str(action.get("family") or "").upper() == "VERIFY"
                or str(action.get("action") or "").upper().startswith("VERIFY")
                for action in semantic_actions
            ))
            for event in item["trace"].get("events") or []:
                if event.get("type") == "tool_call":
                    tool_calls += 1
                if event.get("type") != "tool_result" or not event.get("isError"):
                    continue
                tool_errors += 1
                text = str(event.get("result") or "").lower()
                workspace_policy_errors += int(
                    "workspace policy" in text or "outside the task workspace" in text
                )
                python_tracebacks += int("traceback (most recent call last)" in text)
        cost_available = bool(results) and all(
            bool((item["trace"].get("usage") or {}).get("costAvailable")) for item in results
        )
        summary.update({
            "usageSources": usage_sources,
            "tokenAccounting": "provider-reported when available; otherwise observable message characters divided by four",
            "monetaryCostAvailable": cost_available,
            "reportedCost": summary.get("reportedCost") if cost_available else None,
            "toolCallCount": tool_calls,
            "meanToolCalls": tool_calls / float(len(results)) if results else 0.0,
            "semanticActionCount": semantic_action_count,
            "meanSemanticActionCount": semantic_action_count / float(len(results)) if results else 0.0,
            "verifiedTaskCount": verified_task_count,
            "verificationCoverage": verified_task_count / float(len(results)) if results else 0.0,
            "toolErrorCount": tool_errors,
            "toolErrorRate": tool_errors / float(tool_calls) if tool_calls else 0.0,
            "workspacePolicyErrorCount": workspace_policy_errors,
            "pythonTracebackCount": python_tracebacks,
        })
        summary["taskScores"] = [
            {
                "taskId": item["taskId"],
                "hardSuccess": item["score"]["hardSuccess"],
                "accuracy": item["score"]["accuracy"],
            }
            for item in sorted(results, key=lambda value: value["taskId"])
        ]
        if teacher_results is None:
            return summary

        teacher_by_id = {item["taskId"]: item for item in teacher_results}
        solved_ids = {
            task_id for task_id, item in teacher_by_id.items()
            if item["score"]["hardSuccess"]
        }
        unsolved_ids = set(teacher_by_id) - solved_ids

        def student_stratum(task_ids):
            selected = [item for item in results if item["taskId"] in task_ids]
            if not selected:
                return {"count": 0, "meanAccuracy": None, "hardSuccessRate": None}
            return {
                "count": len(selected),
                "meanAccuracy": sum(item["score"]["accuracy"] for item in selected) / len(selected),
                "hardSuccessRate": sum(item["score"]["hardSuccess"] for item in selected) / float(len(selected)),
            }

        coverage_total = len(teacher_results)
        coverage_count = len(solved_ids)
        summary.update({
            "conditionalMeanNed": summary.get("meanNed"),
            "teacherCoverageCount": coverage_count,
            "teacherCoverageTotal": coverage_total,
            "teacherCoverageRate": coverage_count / float(coverage_total) if coverage_total else 0.0,
            "teacherSolvedTaskIds": sorted(solved_ids),
            "teacherUnsolvedTaskIds": sorted(unsolved_ids),
            "teacherSolvedStudentPerformance": student_stratum(solved_ids),
            "teacherUnsolvedStudentPerformance": student_stratum(unsolved_ids),
            "supervisionUtility": (
                coverage_count / float(coverage_total) * (1.0 - summary["meanNed"])
                if coverage_total and summary.get("meanNed") is not None else None
            ),
        })
        return summary

    def write_usage_ledger(self):
        records = []
        runs_root = self.output_root / "runs"

        def stable_files(filename):
            if not runs_root.exists():
                return
            ignored_directories = {
                ".git",
                "__pycache__",
                "components",
                "node_modules",
                "pi-agent",
                "workspace",
            }
            for directory, child_directories, files in os.walk(
                str(runs_root), topdown=True, onerror=lambda _: None
            ):
                child_directories[:] = [
                    name for name in child_directories if name not in ignored_directories
                ]
                if filename in files:
                    yield Path(directory) / filename

        for path in stable_files("result.json"):
            try:
                result = read_json(path)
            except Exception:
                continue
            usage = (result.get("trace") or {}).get("usage") or {}
            relative = path.relative_to(runs_root)
            records.append({
                "kind": "rollout",
                "arm": relative.parts[0] if relative.parts else "unknown",
                "role": result.get("role"),
                "taskId": result.get("taskId"),
                "path": str(relative),
                "inputTokens": int(usage.get("input") or 0),
                "outputTokens": int(usage.get("output") or 0),
                "tokenSource": (
                    "mixed" if usage.get("reported") and usage.get("estimated")
                    else "reported" if usage.get("reported")
                    else "estimated" if usage.get("estimated")
                    else "missing"
                ),
                "elapsedSeconds": result.get("elapsedSeconds"),
                "monetaryCost": usage.get("cost") if usage.get("costAvailable") else None,
            })
        for path in stable_files("usage.json"):
            try:
                usage = read_json(path)
            except Exception:
                continue
            if not any(key in usage for key in ("prompt_tokens", "completion_tokens", "total_tokens")):
                continue
            relative = path.relative_to(runs_root)
            records.append({
                "kind": "modifier",
                "arm": relative.parts[0] if relative.parts else "unknown",
                "role": "modifier",
                "path": str(relative),
                "inputTokens": int(usage.get("prompt_tokens") or 0),
                "outputTokens": int(usage.get("completion_tokens") or 0),
                "tokenSource": "reported",
                "elapsedSeconds": None,
                "monetaryCost": None,
            })

        groups = {}
        for record in records:
            key = "{}:{}".format(record["arm"], record["role"])
            group = groups.setdefault(key, {
                "arm": record["arm"],
                "role": record["role"],
                "calls": 0,
                "inputTokens": 0,
                "outputTokens": 0,
                "elapsedSeconds": 0.0,
                "reportedTokenCalls": 0,
                "estimatedTokenCalls": 0,
                "missingTokenCalls": 0,
                "monetaryCost": None,
            })
            group["calls"] += 1
            group["inputTokens"] += record["inputTokens"]
            group["outputTokens"] += record["outputTokens"]
            group["elapsedSeconds"] += float(record.get("elapsedSeconds") or 0.0)
            source = record["tokenSource"]
            group["reportedTokenCalls"] += int(source in ("reported", "mixed"))
            group["estimatedTokenCalls"] += int(source in ("estimated", "mixed"))
            group["missingTokenCalls"] += int(source == "missing")
        ledger = {
            "schemaVersion": 1,
            "generatedAt": utc_now(),
            "tokenAccounting": {
                "actor": "provider-reported when available; otherwise observable message characters divided by four",
                "modifier": "provider-reported prompt_tokens and completion_tokens",
            },
            "monetaryCost": "unavailable unless the provider reports a non-zero cost or explicit pricing is configured",
            "groups": sorted(groups.values(), key=lambda item: (item["arm"], str(item["role"]))),
            "records": records,
        }
        write_json(self.output_root / "artifacts" / "usage-ledger.json", ledger)
        return ledger

    def teacher_concurrency(self):
        return max(1, int(self.training.get("teacherConcurrency", self.training["actorConcurrency"])))

    def teacher_source_root(self):
        configured = self.config.get("teacherSourceRoot")
        if configured:
            path = Path(configured)
            return path if path.is_absolute() else PROJECT_ROOT / path
        return self.output_root / "runs" / "shared" / "teacher"

    def supervision_source_root(self, split):
        override_key = {
            "train": "trainingSourceRoot",
            "validation": "validationSourceRoot",
        }.get(split)
        configured = self.sft_supervision.get(override_key) if override_key else None
        if configured:
            path = Path(configured)
            return path if path.is_absolute() else PROJECT_ROOT / path
        return self.teacher_source_root()

    def selected_teachers(self, split):
        root = self.supervision_source_root(split) / split
        if split == "train" and self.sft_supervision["condition"] == "self_contrast":
            return load_self_contrast_records(root, self.tasks[split])
        records = []
        missing = []
        for task in self.tasks[split]:
            path = root / task["id"] / "selected.json"
            if path.is_file():
                records.append(read_json(path))
            else:
                missing.append(task["id"])
        sparse_positive_training_source = (
            split == "train"
            and bool(self.sft_supervision.get("positiveOnly"))
            and bool(self.sft_supervision.get("trainingSourceRoot"))
        )
        if missing and not sparse_positive_training_source:
            raise FileNotFoundError(
                "missing supervision records under {} for tasks {}".format(root, missing)
            )
        return records

    def collect_teacher_task(self, task, candidate, split_root):
        chosen_path = split_root / task["id"] / "selected.json"
        if chosen_path.exists():
            return read_json(chosen_path), True
        attempts = []
        for attempt in range(1, int(self.training["teacherAttempts"]) + 1):
            result = self.run_rollout(
                task,
                candidate,
                "teacher",
                split_root / task["id"] / "attempt-{}".format(attempt),
                attempt,
            )
            attempts.append(result)
            if result["score"]["hardSuccess"]:
                break
        chosen = sorted(
            attempts,
            key=lambda item: (item["score"]["hardSuccess"], item["score"]["accuracy"]),
            reverse=True,
        )[0]
        write_json(chosen_path, chosen)
        return chosen, False

    def collect_teachers(self):
        candidate_root = self.candidate_root("sft_only")
        self.initialize_arm("sft_only")
        candidate = candidate_root / self.initial_candidate_id
        all_summaries = {}
        concurrency = self.teacher_concurrency()
        for split in ("train", "validation"):
            split_root = self.output_root / "runs" / "shared" / "teacher" / split
            split_root.mkdir(parents=True, exist_ok=True)
            selected_by_id = {}
            self.event(
                "teacher_collection_split_started",
                split=split,
                taskCount=len(self.tasks[split]),
                concurrency=concurrency,
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {
                    executor.submit(self.collect_teacher_task, task, candidate, split_root): task["id"]
                    for task in self.tasks[split]
                }
                for future in concurrent.futures.as_completed(futures):
                    task_id = futures[future]
                    chosen, cached = future.result()
                    selected_by_id[task_id] = chosen
                    self.event(
                        "teacher_task_selected",
                        split=split,
                        taskId=task_id,
                        attempt=chosen.get("attempt"),
                        hardSuccess=chosen["score"]["hardSuccess"],
                        cached=cached,
                    )
            selected = [selected_by_id[task["id"]] for task in self.tasks[split]]
            summary = self.summarize_results(selected)
            write_json(split_root / "summary.json", summary)
            all_summaries[split] = summary
        self.event("teacher_collection_completed", summaries=all_summaries)
        coverage = {
            "schemaVersion": 1,
            "teacherPolicy": self.teacher_policy,
            "splits": {},
        }
        for split in ("train", "validation"):
            selected = self.selected_teachers(split)
            solved = [item for item in selected if item["score"]["hardSuccess"]]
            unsolved = [item for item in selected if not item["score"]["hardSuccess"]]
            tasks_by_id = {task["id"]: task for task in self.tasks[split]}
            by_instruction_type = {}
            for item in selected:
                instruction_type = tasks_by_id[item["taskId"]]["publicMetadata"].get(
                    "instructionType", "unknown"
                )
                stratum = by_instruction_type.setdefault(
                    instruction_type, {"taskCount": 0, "verifiedSuccessCount": 0}
                )
                stratum["taskCount"] += 1
                stratum["verifiedSuccessCount"] += int(item["score"]["hardSuccess"])
            for stratum in by_instruction_type.values():
                stratum["verifiedSuccessRate"] = (
                    stratum["verifiedSuccessCount"] / float(stratum["taskCount"])
                )
            coverage["splits"][split] = {
                "taskCount": len(selected),
                "verifiedSuccessCount": len(solved),
                "verifiedSuccessRate": len(solved) / float(len(selected)) if selected else 0.0,
                "teacherUnsolvedTaskIds": sorted(item["taskId"] for item in unsolved),
                "selectedAttemptByTask": {
                    item["taskId"]: item.get("attempt") for item in selected
                },
                "byInstructionType": by_instruction_type,
            }
        write_json(self.output_root / "artifacts" / "teacher-coverage.json", coverage)
        self.event("teacher_coverage_recorded", coverage=coverage["splits"])
        self.write_usage_ledger()

    def collect_conflict_teacher_task(self, task, candidate, split_root, source_root):
        task_root = split_root / task["id"]
        evidence_path = task_root / "conflict-evidence.json"
        selected_path = task_root / "selected.json"
        if evidence_path.is_file() and selected_path.is_file():
            return read_json(evidence_path), True

        policy = self.config.get("teacherConflictPolicy") or {}
        additional_attempts = int(policy.get("additionalAttempts", 4))
        source_path = source_root / task["id"] / "selected.json"
        attempts = []
        if source_path.is_file():
            source_record = copy.deepcopy(read_json(source_path))
            source_record["conflictAttempt"] = "cached-selected"
            attempts.append(source_record)
        for attempt in range(1, additional_attempts + 1):
            result = self.run_rollout(
                task,
                candidate,
                "teacher",
                task_root / "attempt-{:02d}".format(attempt),
                attempt,
            )
            result["conflictAttempt"] = attempt
            attempts.append(result)

        successes = distinct_successful_strategies(attempts)
        successes.sort(
            key=lambda item: (
                trace_tool_call_count(item),
                trace_semantic_action_count(item),
                item["score"]["accuracy"],
            )
        )
        shortest = successes[0] if successes else None
        longest = successes[-1] if successes else None
        tool_call_gap = (
            trace_tool_call_count(longest) - trace_tool_call_count(shortest)
            if len(successes) >= 2 else 0
        )
        minimum_successes = int(policy.get("minimumSuccessfulStrategies", 2))
        minimum_gap = int(policy.get("minimumToolCallGap", 1))
        qualified = len(successes) >= minimum_successes and tool_call_gap >= minimum_gap
        chosen = longest or max(
            attempts,
            key=lambda item: (item["score"]["hardSuccess"], item["score"]["accuracy"]),
        )
        write_json(selected_path, chosen)
        evidence = {
            "schemaVersion": 1,
            "taskId": task["id"],
            "attemptCount": len(attempts),
            "successfulStrategyCount": len(successes),
            "qualifiedConflict": qualified,
            "minimumSuccessfulStrategies": minimum_successes,
            "minimumToolCallGap": minimum_gap,
            "toolCallGap": tool_call_gap,
            "shortestSuccess": {
                "conflictAttempt": shortest.get("conflictAttempt"),
                "toolCalls": trace_tool_call_count(shortest),
                "semanticActions": trace_semantic_action_count(shortest),
            } if shortest else None,
            "longestTeacher": {
                "conflictAttempt": longest.get("conflictAttempt"),
                "toolCalls": trace_tool_call_count(longest),
                "semanticActions": trace_semantic_action_count(longest),
            } if longest else None,
        }
        write_json(evidence_path, evidence)
        return evidence, False

    def collect_conflict_teachers(self):
        self.initialize_arm("sft_only")
        candidate = self.candidate_root("sft_only") / self.initial_candidate_id
        policy = self.config.get("teacherConflictPolicy") or {}
        source_root = Path(policy.get(
            "sourceRoot",
            "outputs/harness-sft-rl-v3/runs/shared/teacher",
        ))
        concurrency = self.teacher_concurrency()
        report = {"schemaVersion": 1, "policy": policy, "splits": {}}
        for split in policy.get("splits", ["train", "validation"]):
            split_root = self.output_root / "runs" / "shared" / "teacher" / split
            split_root.mkdir(parents=True, exist_ok=True)
            evidence_by_id = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {
                    executor.submit(
                        self.collect_conflict_teacher_task,
                        task,
                        candidate,
                        split_root,
                        source_root / split,
                    ): task["id"]
                    for task in self.tasks[split]
                }
                for future in concurrent.futures.as_completed(futures):
                    task_id = futures[future]
                    evidence, cached = future.result()
                    evidence_by_id[task_id] = evidence
                    self.event(
                        "conflict_teacher_task_completed",
                        split=split,
                        taskId=task_id,
                        qualified=evidence["qualifiedConflict"],
                        successfulStrategyCount=evidence["successfulStrategyCount"],
                        toolCallGap=evidence["toolCallGap"],
                        cached=cached,
                    )
            qualified_ids = [
                task["id"] for task in self.tasks[split]
                if evidence_by_id[task["id"]]["qualifiedConflict"]
            ]
            manifest = {
                "schemaVersion": 1,
                "description": "Tasks with at least two distinct verified-success teacher strategies and the required tool-call gap.",
                "split": split,
                "taskIds": qualified_ids,
            }
            manifest_path = self.output_root / "artifacts" / "conflict-{}-task-ids.json".format(split)
            write_json(manifest_path, manifest)
            report["splits"][split] = {
                "taskCount": len(self.tasks[split]),
                "qualifiedCount": len(qualified_ids),
                "taskIdsPath": str(manifest_path),
                "meanToolCallGap": (
                    sum(evidence_by_id[task_id]["toolCallGap"] for task_id in qualified_ids)
                    / float(len(qualified_ids)) if qualified_ids else 0.0
                ),
            }
        write_json(self.output_root / "artifacts" / "teacher-conflict-summary.json", report)
        self.event("conflict_teacher_collection_completed", report=report)
        self.write_usage_ledger()
        return report

    def paired_success_transitions(self, parent_summary, child_summary):
        parent = {item["taskId"]: item for item in parent_summary.get("taskScores", [])}
        child = {item["taskId"]: item for item in child_summary.get("taskScores", [])}
        if set(parent) != set(child):
            raise ValueError("parent and child summaries must cover the same tasks")
        counts = {"failToSuccess": 0, "successToFail": 0, "successToSuccess": 0, "failToFail": 0}
        for task_id in sorted(parent):
            before = bool(parent[task_id]["hardSuccess"])
            after = bool(child[task_id]["hardSuccess"])
            if not before and after:
                counts["failToSuccess"] += 1
            elif before and not after:
                counts["successToFail"] += 1
            elif before and after:
                counts["successToSuccess"] += 1
            else:
                counts["failToFail"] += 1
        counts["netSuccess"] = counts["failToSuccess"] - counts["successToFail"]
        return counts

    def rl_reward_key(self, summary):
        policy = self.reward_policy["rl"]
        if policy == "success_first_lexicographic":
            return summary["hardSuccessRate"], summary["meanAccuracy"]
        if policy == "accuracy_first":
            return (summary["meanAccuracy"],)
        if policy == "cost_aware_lexicographic":
            return summary["hardSuccessRate"], -summary["meanToolCalls"], summary["meanAccuracy"]
        if policy == "step_aware_lexicographic":
            return (
                summary["hardSuccessRate"],
                -summary["meanSemanticActionCount"],
                summary["meanAccuracy"],
            )
        if policy == "verification_aware_lexicographic":
            return (
                summary["hardSuccessRate"],
                summary["verificationCoverage"],
                summary["meanAccuracy"],
            )
        raise ValueError("unknown RL reward policy: {}".format(policy))

    def rl_objective_name(self):
        return {
            "accuracy_first": "meanAccuracy",
            "success_first_lexicographic": "hardSuccessRate_then_meanAccuracy",
            "cost_aware_lexicographic": "hardSuccessRate_then_minMeanToolCalls_then_meanAccuracy",
            "step_aware_lexicographic": "hardSuccessRate_then_minMeanSemanticActionCount_then_meanAccuracy",
            "verification_aware_lexicographic": "hardSuccessRate_then_verificationCoverage_then_meanAccuracy",
        }[self.reward_policy["rl"]]

    def rl_candidate_better(self, child_summary, parent_summary):
        return self.rl_reward_key(child_summary) > self.rl_reward_key(parent_summary)

    def sft_candidate_better(self, child_summary, parent_summary):
        if child_summary.get("meanNed") is None or parent_summary.get("meanNed") is None:
            return False
        if (
            self.reward_policy["sftSuccessNonRegression"]
            and child_summary["hardSuccessRate"] < parent_summary["hardSuccessRate"]
        ):
            return False
        return child_summary["meanNed"] < parent_summary["meanNed"]

    def sft_selection_objective(self, no_trace=False):
        if no_trace:
            return "success_first_lexicographic"
        return self.reward_policy.get("sft", "mean_ned")

    def rl_reward_contract(self):
        policy = self.reward_policy["rl"]
        if policy == "success_first_lexicographic":
            return (
                "Optimize lexicographically: maximize hard_success first, then maximize cell_accuracy among "
                "candidates with equal hard_success. Never trade away a complete task success for partial-cell gains."
            )
        if policy == "cost_aware_lexicographic":
            return (
                "Optimize lexicographically: maximize hard_success first, then minimize tool calls, then maximize "
                "cell_accuracy. Never trade away a complete task success to reduce cost."
            )
        if policy == "step_aware_lexicographic":
            return (
                "Optimize lexicographically: maximize hard_success first, then minimize semantic action steps, then "
                "maximize cell_accuracy. Never trade away a complete task success to shorten the trajectory."
            )
        if policy == "verification_aware_lexicographic":
            return (
                "Optimize lexicographically: maximize hard_success first, then maximize task-level verification "
                "coverage, then maximize cell_accuracy. A task is verified when its semantic trace contains a "
                "VERIFY-family or VERIFY-prefixed action."
            )
        return "Maximize mean cell_accuracy; hard_success is secondary. No teacher similarity term."

    def shortlist_rl_candidates(self, candidates, limit):
        eligible = [item for item in candidates if item.get("decision") == "patch"]
        return sorted(
            eligible,
            key=lambda item: tuple(-value for value in self.rl_reward_key(item["developmentSummary"]))
            + (item["candidateId"],),
        )[:int(limit)]

    def update_candidate_statuses(self, method, evaluated, accepted_id):
        for item in evaluated:
            manifest_path = self.candidate_root(method) / item["candidateId"] / "manifest.json"
            manifest = read_json(manifest_path)
            manifest["status"] = "accepted" if item["candidateId"] == accepted_id else "rejected"
            write_json(manifest_path, manifest)

    def validate_component_patch(self, value, component):
        self.validate_full_patch(value, [component])
        if value.get("decision") == "patch" and value.get("targetComponent") != component:
            raise ValueError("component-conditioned candidate must target {}".format(component))

    def normalize_component_patch_paths(self, patch, component):
        normalized = dict(patch)
        normalized["operations"] = []
        for operation in patch.get("operations", []):
            normalized_operation = dict(operation)
            normalized_operation["path"] = component_relative_path(operation["path"], component)
            normalized["operations"].append(normalized_operation)
        return normalized

    def apply_skill_patch(self, candidate, patch):
        super().apply_skill_patch(candidate, self.normalize_component_patch_paths(patch, "S"))

    def validate_skill_patch_preconditions(self, candidate, patch):
        normalized = self.normalize_component_patch_paths(patch, "S")
        if normalized["decision"] == "no_change":
            return
        component_root = (candidate / "components" / "S").resolve()
        for operation in normalized["operations"]:
            relative = Path(operation["path"])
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
                    if actual == hashlib.sha256(content.encode("utf-8")).hexdigest():
                        continue
                if expected != actual:
                    raise ValueError("sha256 precondition failed for {}".format(relative))
            elif expected is not None:
                raise ValueError("new file must use null expectedSha256: {}".format(relative))

    def apply_full_patch(self, candidate, patch):
        component = patch.get("targetComponent")
        if patch.get("decision") == "no_change":
            return super().apply_full_patch(candidate, patch)
        return super().apply_full_patch(
            candidate,
            self.normalize_component_patch_paths(patch, component),
        )

    def validate_failure_diagnosis(self, value):
        self.validate_diagnosis(value, "failure-aware SFT diagnosis")
        if value.get("supervisionCondition") != "teacher_failure":
            raise ValueError("failure-aware diagnosis must use teacher_failure supervisionCondition")

    def validate_supervision_diagnosis(self, value, condition):
        self.validate_diagnosis(value, "{} SFT diagnosis".format(condition))
        if value.get("supervisionCondition") != condition:
            raise ValueError(
                "SFT diagnosis must use {} supervisionCondition".format(condition)
            )

    def train_sft(self, method="sft_only"):
        state = self.initialize_arm(method)
        no_trace = self.sft_supervision["condition"] == "no_trace"
        task_ids_path = self.sft_supervision.get("taskIdsPath")
        configured_training_tasks = self.tasks["train"]
        selected_task_ids_from_file = None
        selected_teachers = self.selected_teachers("train")
        if task_ids_path:
            resolved_task_ids_path = Path(task_ids_path)
            if not resolved_task_ids_path.is_absolute():
                resolved_task_ids_path = self.output_root / resolved_task_ids_path
            selection = read_json(resolved_task_ids_path)
            selected_task_ids_from_file = selection["taskIds"]
            tasks_by_id = {task["id"]: task for task in self.tasks["train"]}
            unknown_task_ids = [
                task_id for task_id in selected_task_ids_from_file
                if task_id not in tasks_by_id
            ]
            if unknown_task_ids:
                raise ValueError(
                    "SFT task selection contains tasks outside patch-development: {}".format(
                        unknown_task_ids
                    )
                )
            configured_training_tasks = [
                tasks_by_id[task_id] for task_id in selected_task_ids_from_file
            ]
            selected_task_id_set = set(selected_task_ids_from_file)
            selected_teachers = [
                item for item in selected_teachers
                if item["taskId"] in selected_task_id_set
            ]
        transformed_teachers, transform_report = prepare_sft_supervision(
            selected_teachers,
            self.sft_supervision["condition"],
            int(self.sft_supervision["seed"]),
            self.sft_supervision.get("corruptionTarget", "unrelated_workbook_region"),
        )
        positive_only = bool(self.sft_supervision.get("positiveOnly", False))
        excluded_teacher_task_ids = []
        if positive_only:
            excluded_teacher_task_ids = sorted(
                item["taskId"]
                for item in transformed_teachers
                if not item["score"]["hardSuccess"]
            )
            transformed_teachers = [
                item for item in transformed_teachers if item["score"]["hardSuccess"]
            ]
        task_limit = self.sft_supervision.get("taskLimit")
        training_example_count = self.sft_supervision.get("trainingExampleCount")
        write_json(self.output_root / "artifacts" / "sft-supervision.json", {
            "schemaVersion": 1,
            "condition": self.sft_supervision["condition"],
            "positiveOnly": positive_only,
            "seed": int(self.sft_supervision["seed"]),
            "trainingSourceRoot": str(self.supervision_source_root("train")),
            "validationSourceRoot": str(self.supervision_source_root("validation")),
            "validationSupervision": "correct",
            "includedTeacherTaskCount": len(transformed_teachers),
            "excludedTeacherTaskIds": excluded_teacher_task_ids,
            "taskLimit": task_limit,
            "trainingExampleCount": training_example_count,
            "taskIdsPath": str(task_ids_path) if task_ids_path else None,
            "selectedTaskIds": selected_task_ids_from_file,
            "transforms": transform_report,
        })
        self.event(
            "sft_supervision_prepared",
            condition=self.sft_supervision["condition"],
            positiveOnly=positive_only,
            seed=int(self.sft_supervision["seed"]),
            transformedTaskCount=len(transformed_teachers),
            excludedTeacherTaskIds=excluded_teacher_task_ids,
        )
        train_teachers = {item["taskId"]: item for item in transformed_teachers}
        selection_teachers = {item["taskId"]: item for item in self.selected_teachers("validation")}
        candidate_count = int(self.training.get("candidatesPerIteration", 5))
        prefilter_top_k = int(self.training.get("prefilterTopK", 2))
        if positive_only:
            training_tasks = build_positive_training_schedule(
                configured_training_tasks,
                set(train_teachers),
                task_limit=task_limit,
                example_count=training_example_count,
            )
            selected_task_ids = list(dict.fromkeys(task["id"] for task in training_tasks))
            write_json(self.output_root / "artifacts" / "sft-task-subset.json", {
                "schemaVersion": 1,
                "taskLimit": task_limit,
                "trainingExampleCount": len(training_tasks),
                "uniqueTaskCount": len(selected_task_ids),
                "taskIds": selected_task_ids,
            })
            batch_size = int(self.training["batchSize"])
            training_batches = [
                training_tasks[index:index + batch_size]
                for index in range(0, len(training_tasks), batch_size)
            ]
            if len(training_batches) != int(self.training["iterations"]):
                raise ValueError(
                    "positive-only SFT produced {} batches, expected {}".format(
                        len(training_batches), self.training["iterations"]
                    )
                )
        else:
            training_batches = self.training_batches()

        for iteration, batch in enumerate(training_batches, 1):
            if iteration <= state["iteration"]:
                continue
            parent_id = state["currentCandidateId"]
            parent = self.candidate_root(method) / parent_id
            iteration_root = self.output_root / "runs" / method / "iterations" / "{:02d}".format(iteration)
            batch_teachers = [train_teachers[task["id"]] for task in batch]
            student_results = self.run_task_set(batch, parent, "actor", iteration_root / "train-rollouts")
            parent_development_summary = self.summarize_results(
                student_results, None if no_trace else batch_teachers
            )
            write_json(iteration_root / "train-rollouts" / "summary.json", parent_development_summary)
            write_json(iteration_root / "train-rollouts" / "summary-with-ned.json", parent_development_summary)
            diagnoses = []
            student_by_id = {item["taskId"]: item for item in student_results}
            for task in sorted(batch, key=lambda item: item["id"]):
                student = student_by_id[task["id"]]
                teacher = train_teachers[task["id"]]
                diagnosis_dir = iteration_root / "diagnoses" / task["id"]
                if no_trace:
                    user_prompt = render_prompt("sft/trace-diagnosis.md", {
                        "TASK_ID": task["id"],
                        "SUPERVISION_CONDITION": "no_trace",
                        "TASK_TEXT": task["instruction"],
                        "CURRENT_SKILL": json_text(self.component_files(parent)),
                        "STUDENT_TRACE": json_text(student["trace"]["events"]),
                        "TEACHER_TRACE": "[]",
                        "TRAJECTORY_ALIGNMENT": json_text({
                            "available": False,
                            "reason": "No teacher trace or NED is exposed in this control.",
                        }),
                        "PUBLIC_EVALUATOR_RESULT": json_text(student["score"]),
                    })
                    diagnoses.append(self.call_modifier(
                        "sft_no_trace_diagnosis",
                        self.modifier_system("sft-trace-diagnosis.schema.json"),
                        user_prompt,
                        diagnosis_dir,
                        lambda value: self.validate_supervision_diagnosis(value, "no_trace"),
                    ))
                    continue
                if self.sft_supervision["condition"] == "self_contrast":
                    failure = teacher.get("contrastFailure")
                    if not failure:
                        raise ValueError(
                            "self-contrast supervision lacks a paired failure for task {}".format(
                                task["id"]
                            )
                        )
                    student_actions = student["trace"].get("semanticActions") or []
                    success_actions = teacher["trace"].get("semanticActions") or []
                    failure_actions = failure["trace"].get("semanticActions") or []
                    contrast_alignment = {
                        "nedVersion": "semantic-actions-v1",
                        "studentToSuccessNed": semantic_ned(student_actions, success_actions),
                        "studentToFailureNed": semantic_ned(student_actions, failure_actions),
                        "successToFailureNed": semantic_ned(success_actions, failure_actions),
                        "studentActions": student_actions,
                        "successActions": success_actions,
                        "failureActions": failure_actions,
                    }
                    user_prompt = render_prompt("sft/self-contrast-diagnosis.md", {
                        "TASK_ID": task["id"],
                        "TASK_TEXT": task["instruction"],
                        "CURRENT_SKILL": json_text(self.component_files(parent)),
                        "STUDENT_TRACE": json_text(student["trace"]["events"]),
                        "SUCCESS_TRACE": json_text(teacher["trace"]["events"]),
                        "FAILURE_TRACE": json_text(failure["trace"]["events"]),
                        "CONTRAST_ALIGNMENT": json_text(contrast_alignment),
                        "STUDENT_EVALUATOR_RESULT": json_text(student["score"]),
                        "SUCCESS_EVALUATOR_RESULT": json_text(teacher["score"]),
                        "FAILURE_EVALUATOR_RESULT": json_text(failure["score"]),
                    })
                    diagnoses.append(self.call_modifier(
                        "sft_self_contrast_diagnosis",
                        self.modifier_system("sft-trace-diagnosis.schema.json"),
                        user_prompt,
                        diagnosis_dir,
                        lambda value: self.validate_supervision_diagnosis(
                            value, "self_contrast"
                        ),
                    ))
                    continue
                if not teacher["score"]["hardSuccess"]:
                    if not self.teacher_policy["failureAwareDiagnostics"]:
                        write_json(diagnosis_dir / "skipped.json", {
                            "schemaVersion": 1,
                            "taskId": task["id"],
                            "reason": "No correct teacher trajectory was obtained within the configured attempt budget.",
                            "teacherScore": teacher["score"],
                        })
                        continue
                    failure_prompt = render_prompt("sft/failure-aware-diagnosis.md", {
                        "TASK_ID": task["id"],
                        "TASK_TEXT": task["instruction"],
                        "CURRENT_SKILL": json_text(self.component_files(parent)),
                        "STUDENT_TRACE": json_text(student["trace"]["events"]),
                        "FAILED_TEACHER_TRACE": json_text(teacher["trace"]["events"]),
                        "STUDENT_EVALUATOR_RESULT": json_text(student["score"]),
                        "TEACHER_EVALUATOR_RESULT": json_text(teacher["score"]),
                    })
                    diagnoses.append(self.call_modifier(
                        "sft_failure_aware_diagnosis",
                        self.modifier_system("sft-trace-diagnosis.schema.json"),
                        failure_prompt,
                        diagnosis_dir,
                        self.validate_failure_diagnosis,
                    ))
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
                    "TASK_ID": task["id"],
                    "SUPERVISION_CONDITION": self.sft_supervision["condition"],
                    "TASK_TEXT": task["instruction"],
                    "CURRENT_SKILL": json_text(self.component_files(parent)),
                    "STUDENT_TRACE": json_text(student["trace"]["events"]),
                    "TEACHER_TRACE": json_text(teacher["trace"]["events"]),
                    "TRAJECTORY_ALIGNMENT": json_text(alignment),
                    "PUBLIC_EVALUATOR_RESULT": json_text(student["score"]),
                })
                diagnoses.append(self.call_modifier(
                    "sft_diagnosis",
                    self.modifier_system("sft-trace-diagnosis.schema.json"),
                    user_prompt,
                    diagnosis_dir,
                    lambda value: self.validate_supervision_diagnosis(
                        value, self.sft_supervision["condition"]
                    ),
                ))

            evaluated = []
            for item in candidate_plan("skill", iteration, candidate_count):
                slot = item["slot"]
                child_id = "sft-iter-{:02d}-{}".format(iteration, slot.lower())
                child, patch = self.prepare_child_with_cached_proposal(
                    method, parent_id, child_id, ["S"], self.validate_patch
                )
                patch_template = "sft/no-trace-skill-patch.md" if no_trace else "sft/skill-patch.md"
                patch_prompt = render_prompt(patch_template, {
                    "PARENT_HARNESS_ID": parent_id,
                    "CURRENT_SKILL_FILES": json_text(self.component_files(parent)),
                    "BATCH_DIAGNOSES": json_text(diagnoses),
                    "MOMENTUM_MEMORY": (
                        "Generate independent candidate slot {} of {}. Prefer a materially distinct, evidence-supported "
                        "intervention rather than duplicating another plausible candidate."
                    ).format(slot, candidate_count),
                    "ALLOWED_SKILL_ROOT": "components/S",
                })
                proposal_path = child / "proposal.json"
                patch_output_dir = iteration_root / "patches" / slot

                def patch_validator(value):
                    self.validate_patch(value)
                    self.validate_skill_patch_preconditions(child, value)

                if patch is not None:
                    try:
                        patch_validator(patch)
                    except (TypeError, ValueError):
                        patch = None
                        proposal_path.unlink(missing_ok=True)
                        (patch_output_dir / "parsed.json").unlink(missing_ok=True)
                if patch is None:
                    patch = self.call_modifier(
                        "sft_patch_{}".format(slot.lower()),
                        self.modifier_system("sft-skill-patch.schema.json"),
                        patch_prompt,
                        patch_output_dir,
                        patch_validator,
                    )
                    write_json(proposal_path, patch)
                self.apply_skill_patch(child, patch)
                self.validate_candidate(child, self.candidate_root(method), refresh=True)
                if patch["decision"] == "no_change":
                    development_summary = dict(parent_development_summary)
                else:
                    development_results = self.run_task_set(
                        batch,
                        child,
                        "actor",
                        iteration_root / "prefilter" / child_id,
                    )
                    development_summary = self.summarize_results(
                        development_results, None if no_trace else batch_teachers
                    )
                    write_json(
                        iteration_root / "prefilter" / child_id / "summary.json",
                        development_summary,
                    )
                    write_json(
                        iteration_root / "prefilter" / child_id / "summary-with-ned.json",
                        development_summary,
                    )
                evaluated.append({
                    "candidateId": child_id,
                    "component": "S",
                    "slot": slot,
                    "decision": patch["decision"],
                    "developmentSummary": development_summary,
                    "selectionSummary": None,
                    "shortlisted": False,
                })

            sft_objective = self.sft_selection_objective(no_trace)
            if sft_objective == "success_first_lexicographic":
                shortlist = sorted(
                    evaluated,
                    key=lambda item: (
                        -item["developmentSummary"]["hardSuccessRate"],
                        -item["developmentSummary"]["meanAccuracy"],
                        item["candidateId"],
                    ),
                )
            else:
                shortlist = shortlist_candidates(evaluated, "meanNed", "minimize", candidate_count)
                shortlist.sort(key=lambda item: (
                    item["developmentSummary"]["meanNed"],
                    -item["developmentSummary"]["hardSuccessRate"],
                    item["candidateId"],
                ))
            shortlist = shortlist[:prefilter_top_k]
            shortlisted_ids = {item["candidateId"] for item in shortlist}
            fold_id, fold_tasks = self.reward_selection_context(iteration)
            fold_teachers = None if no_trace else [selection_teachers[task["id"]] for task in fold_tasks]
            parent_summary = self.selection_summary(
                method, parent_id, parent, fold_id, fold_tasks, iteration_root, fold_teachers
            )
            for item in evaluated:
                item["shortlisted"] = item["candidateId"] in shortlisted_ids
                if not item["shortlisted"]:
                    continue
                child = self.candidate_root(method) / item["candidateId"]
                item["selectionSummary"] = self.selection_summary(
                    method, item["candidateId"], child, fold_id, fold_tasks, iteration_root, fold_teachers
                )

            selectable = [item for item in shortlist if item["selectionSummary"] is not None]
            if sft_objective == "mean_ned":
                selectable = [item for item in selectable if item["selectionSummary"]["meanNed"] is not None]
            if sft_objective == "mean_ned" and self.reward_policy["sftSuccessNonRegression"]:
                selectable = [
                    item for item in selectable
                    if item["selectionSummary"]["hardSuccessRate"] >= parent_summary["hardSuccessRate"]
                ]
            if sft_objective == "success_first_lexicographic":
                best = max(
                    selectable,
                    key=lambda item: self.rl_reward_key(item["selectionSummary"]),
                ) if selectable else None
                accepted = best is not None and self.rl_candidate_better(
                    best["selectionSummary"], parent_summary
                )
            else:
                best = min(
                    selectable,
                    key=lambda item: (
                        item["selectionSummary"]["meanNed"],
                        -item["selectionSummary"]["hardSuccessRate"],
                        item["candidateId"],
                    ),
                ) if selectable else None
                accepted = best is not None and self.sft_candidate_better(
                    best["selectionSummary"], parent_summary
                )
            accepted_id = best["candidateId"] if accepted else None
            transitions = (
                self.paired_success_transitions(parent_summary, best["selectionSummary"])
                if best is not None and self.reward_policy["recordPairedSuccessTransitions"] else None
            )
            decision = {
                "iteration": iteration,
                "selectionFold": fold_id,
                "parent": parent_id,
                "child": best["candidateId"] if best else None,
                "accepted": accepted,
                "objective": "success_first" if sft_objective == "success_first_lexicographic" else "meanNed",
                "parentSummary": parent_summary,
                "childSummary": best["selectionSummary"] if best else None,
                "candidateSummaries": evaluated,
                "prefilterObjective": "success_first" if sft_objective == "success_first_lexicographic" else "meanNed",
                "prefilterTopK": prefilter_top_k,
                "successNonRegression": self.reward_policy["sftSuccessNonRegression"],
                "pairedSuccessTransitions": transitions,
                "acceptanceRule": "success_first_without_teacher_trace" if no_trace else (
                    "success_first_with_teacher_trace"
                    if sft_objective == "success_first_lexicographic"
                    else (
                    "strict_parent_mean_ned_reduction_with_success_non_regression"
                    if self.reward_policy["sftSuccessNonRegression"]
                    else "strict_parent_mean_ned_reduction"
                    )
                ),
            }
            write_json(iteration_root / "acceptance.json", decision)
            self.update_candidate_statuses(method, evaluated, accepted_id)
            state["iteration"] = iteration
            state["currentCandidateId"] = accepted_id or parent_id
            state["history"].append(decision)
            state["status"] = "training"
            state["updatedAt"] = utc_now()
            write_json(self.output_root / "checkpoints" / (method + ".json"), state)
            self.event("iteration_completed", method=method, **decision)
            self.write_usage_ledger()

        state["status"] = "trained"
        state["updatedAt"] = utc_now()
        write_json(self.output_root / "checkpoints" / (method + ".json"), state)
        self.evaluate_validation_ned(methods=[method], include_initial=False)

    def train_stht_sft(self):
        self.train_sft(method=self.stht_policy().get("sftMethod", "stht_sft"))

    def train_stht_rl(self):
        policy = self.stht_policy()
        self.train_rl(
            method=policy.get("rlMethod", "stht_rl_full"),
            mode=policy.get("downstreamMode", "full"),
        )

    def run_stht(self):
        self.run_stht_probe()
        self.run_stht_downstream()

    def run_stht_downstream(self):
        self.select_stht_supervision()
        self.train_stht_sft()
        self.train_stht_rl()
        self.evaluate_final()

    def evaluate_sft_learning_curve(self):
        policy = self.config.get("learningCurvePolicy", {})
        method = policy.get("method", "sft_only")
        state_path = self.output_root / "checkpoints" / (method + ".json")
        if not state_path.is_file():
            raise RuntimeError("missing trained SFT checkpoint: {}".format(state_path))
        state = read_json(state_path)
        if state.get("status") != "trained":
            raise RuntimeError(
                "cannot evaluate SFT learning curve before training completes (status={})".format(
                    state.get("status")
                )
            )

        teachers = self.selected_teachers("validation")
        include_training = bool(policy.get("includeTraining", False))
        training_teachers = self.selected_teachers("train") if include_training else None
        summaries_by_candidate = {}
        points = []
        for point in retained_candidate_timeline(state):
            candidate_id = point["candidateId"]
            if candidate_id not in summaries_by_candidate:
                candidate = self.candidate_root(method) / candidate_id
                validation_results = self.run_evaluation_task_set(
                    self.tasks["validation"],
                    candidate,
                    self.output_root / "runs" / method / "validation-ned" / candidate_id,
                )
                final_results = self.run_evaluation_task_set(
                    self.tasks["test"],
                    candidate,
                    self.output_root / "runs" / method / "final-test" / candidate_id,
                )
                summaries_by_candidate[candidate_id] = {
                    "validation": self.summarize_results(validation_results, teachers),
                    "finalTest": self.summarize_results(final_results),
                }
                if include_training:
                    training_results = self.run_evaluation_task_set(
                        self.tasks["train"],
                        candidate,
                        self.output_root / "runs" / method / "training-ned" / candidate_id,
                    )
                    summaries_by_candidate[candidate_id]["training"] = self.summarize_results(
                        training_results, training_teachers
                    )
            points.append({**point, **summaries_by_candidate[candidate_id]})

        summary = {
            "schemaVersion": 1,
            "method": method,
            "includeTraining": include_training,
            "uniqueCandidateCount": len(summaries_by_candidate),
            "points": points,
        }
        write_json(
            self.output_root / "runs" / method / "learning-curve-summary.json",
            summary,
        )
        self.event(
            "sft_learning_curve_completed",
            method=method,
            pointCount=len(points),
            uniqueCandidateCount=len(summaries_by_candidate),
        )
        self.write_usage_ledger()

    def evaluate_rl_learning_curve(self, method=None):
        policy = self.config.get("learningCurvePolicy", {})
        if method is None:
            configured = policy.get("method")
            methods = self.config.get("evaluationPolicy", {}).get("methods") or []
            method = configured or next(
                (value for value in methods if value.endswith("rl_full") or value == "rl_full"),
                "rl_full",
            )
        state_path = self.output_root / "checkpoints" / (method + ".json")
        if not state_path.is_file():
            raise RuntimeError("missing trained RL checkpoint: {}".format(state_path))
        state = read_json(state_path)
        if state.get("status") != "trained":
            raise RuntimeError(
                "cannot evaluate RL learning curve before training completes (status={})".format(
                    state.get("status")
                )
            )

        summaries_by_candidate = {}
        points = []
        cumulative_rollouts = 0
        previous_iteration = 0
        for point in retained_candidate_timeline(state):
            candidate_id = point["candidateId"]
            iteration = int(point["iteration"])
            for completed_iteration in range(previous_iteration + 1, iteration + 1):
                iteration_root = (
                    self.output_root / "runs" / method / "iterations"
                    / "{:02d}".format(completed_iteration)
                )
                cumulative_rollouts += sum(1 for _ in iteration_root.rglob("result.json"))
            previous_iteration = iteration
            if candidate_id not in summaries_by_candidate:
                candidate = self.candidate_root(method) / candidate_id
                validation_results = self.run_evaluation_task_set(
                    self.tasks["validation"],
                    candidate,
                    self.output_root / "runs" / method / "validation-ned" / candidate_id,
                )
                final_results = self.run_evaluation_task_set(
                    self.tasks["test"],
                    candidate,
                    self.output_root / "runs" / method / "final-test" / candidate_id,
                )
                summaries_by_candidate[candidate_id] = {
                    "validation": self.summarize_results(validation_results),
                    "finalTest": self.summarize_results(final_results),
                }
            points.append({
                **point,
                "rolloutsThroughIteration": cumulative_rollouts,
                **summaries_by_candidate[candidate_id],
            })

        metric = policy.get("metric", "hardSuccessRate")
        threshold = float(policy.get("thresholdQ", 0.5))
        auc = 0.0
        threshold_rollouts = None
        for index, point in enumerate(points):
            reward = float(point["finalTest"][metric])
            if threshold_rollouts is None and reward >= threshold:
                threshold_rollouts = point["rolloutsThroughIteration"]
            if index:
                previous = points[index - 1]
                previous_reward = float(previous["finalTest"][metric])
                delta = point["rolloutsThroughIteration"] - previous["rolloutsThroughIteration"]
                auc += delta * (previous_reward + reward) / 2.0
        total_rollouts = points[-1]["rolloutsThroughIteration"] if points else 0
        summary = {
            "schemaVersion": 1,
            "method": method,
            "metric": metric,
            "metricSplit": "finalTest",
            "thresholdQ": threshold,
            "rewardAuc": auc,
            "normalizedRewardAuc": auc / total_rollouts if total_rollouts else None,
            "thresholdRollouts": threshold_rollouts,
            "uniqueCandidateCount": len(summaries_by_candidate),
            "points": points,
        }
        write_json(
            self.output_root / "runs" / method / "learning-curve-summary.json",
            summary,
        )
        self.event(
            "rl_learning_curve_completed",
            method=method,
            pointCount=len(points),
            uniqueCandidateCount=len(summaries_by_candidate),
            normalizedRewardAuc=summary["normalizedRewardAuc"],
            thresholdRollouts=threshold_rollouts,
        )
        self.write_usage_ledger()
        return summary

    def evaluate_validation_ned(self, methods=None, include_initial=None):
        policy = self.config.get("evaluationPolicy", {})
        if methods is None:
            methods = policy["methods"] if "methods" in policy else [
                method
                for method in ("sft_only", "rl_only", "rl_full", "rl_skill_then_full", "skillgrad", "autosaddler")
                if (self.output_root / "checkpoints" / (method + ".json")).exists()
                and read_json(self.output_root / "checkpoints" / (method + ".json")).get("status") == "trained"
            ]
        if include_initial is None:
            include_initial = policy.get("includeInitial", True)

        validation_tasks = self.tasks["validation"]
        validation_task_ids_path = policy.get("validationTaskIdsPath")
        if validation_task_ids_path:
            validation_tasks = self.tasks_from_manifest("validation", validation_task_ids_path)
        validation_ids = {task["id"] for task in validation_tasks}
        teachers = [
            item for item in self.selected_teachers("validation")
            if item["taskId"] in validation_ids
        ]
        summaries = {}

        def evaluate(label, candidate, output_root):
            results = self.run_evaluation_task_set(validation_tasks, candidate, output_root)
            summary = self.summarize_results(results, teachers)
            summary["candidateId"] = read_json(candidate / "manifest.json")["harnessId"]
            write_json(output_root / "summary.json", summary)
            write_json(output_root / "summary-with-ned.json", summary)
            summaries[label] = summary

        if include_initial:
            initial_candidate = self.initial_candidate()
            evaluate(
                "initial",
                initial_candidate,
                self.output_root / "runs" / "shared" / "validation-ned" / self.initial_candidate_id,
            )

        for method in methods:
            state = self.initialize_arm(method)
            if state.get("status") != "trained":
                continue
            candidate = self.candidate_root(method) / state["currentCandidateId"]
            output_root = (
                self.output_root / "runs" / method / "validation-ned" / state["currentCandidateId"]
            )
            evaluate(method, candidate, output_root)
            write_json(
                self.output_root / "runs" / method / "validation-ned-summary.json",
                summaries[method],
            )

        write_json(self.output_root / "artifacts" / "validation-ned-comparison.json", summaries)
        self.event("validation_ned_completed", summaries=summaries)
        self.write_usage_ledger()
        return summaries

    def train_rl(self, method="rl_only", mode="skill", optimizer_style="parent_acceptance"):
        state = self.initialize_arm(method)
        candidate_count = int(self.training.get("candidatesPerIteration", 5))
        prefilter_top_k = int(self.training.get("prefilterTopK", 2))
        staged_iterations = int(self.training.get("stagedSkillIterations", 5))

        autosaddler = optimizer_style == "autosaddler"
        skillgrad = optimizer_style == "skillgrad"
        for iteration, batch in enumerate(self.reward_training_batches(), 1):
            if iteration <= state["iteration"]:
                continue
            parent_id = state["currentCandidateId"]
            parent = self.candidate_root(method) / parent_id
            iteration_root = self.output_root / "runs" / method / "iterations" / "{:02d}".format(iteration)
            plan = candidate_plan(mode, iteration, candidate_count, staged_iterations)
            visible_components = sorted({item["component"] for item in plan})
            train_results = self.run_task_set(batch, parent, "actor", iteration_root / "train-rollouts")
            parent_development_summary = self.summarize_results(train_results)
            diagnosis_prompt = render_prompt("rl/component-attribution.md", {
                "PARENT_HARNESS_ID": parent_id,
                "REWARD_CONTRACT": self.rl_reward_contract(),
                "TRAIN_BATCH_RESULTS": json_text([
                    {"taskId": item["taskId"], "score": item["score"]} for item in train_results
                ]),
                "OBSERVABLE_TRACES": json_text([
                    {"taskId": item["taskId"], "events": item["trace"]["events"]} for item in train_results
                ]),
                "HARNESS_COMPONENT_SUMMARIES": json_text(self.component_files(parent, visible_components)),
                "COST_SUMMARY": json_text(parent_development_summary),
            })
            diagnosis = self.call_modifier(
                "rl_component_attribution",
                self.modifier_system("rl-component-attribution.schema.json", ",".join(visible_components)),
                diagnosis_prompt,
                iteration_root / "diagnosis",
                lambda value: self.validate_diagnosis(value, "component attribution"),
            )

            evaluated = []
            for item in plan:
                component = item["component"]
                slot = item["slot"]
                child_id = "{}-iter-{:02d}-{}".format(method.replace("_", "-"), iteration, slot.lower())
                child, patch = self.prepare_child_with_cached_proposal(
                    method,
                    parent_id,
                    child_id,
                    [component],
                    lambda value, target=component: self.validate_component_patch(value, target),
                )
                patch_prompt = render_prompt("rl/component-conditioned-patch.md", {
                    "PARENT_HARNESS_ID": parent_id,
                    "TARGET_COMPONENT": component,
                    "CANDIDATE_SLOT": slot,
                    "REWARD_CONTRACT": self.rl_reward_contract(),
                    "COMPONENT_FILES": json_text(self.component_files(parent, ("P", "S", "T", "W", "L"))),
                    "COMPONENT_DIAGNOSIS": json_text(diagnosis),
                    "PATCH_HISTORY": json_text(
                        {
                            "evolutionHistory": state["history"],
                            "reflectionMemory": state.get("evolutionMemory"),
                        } if autosaddler else {
                            "gradientHistory": state["history"],
                            "momentum": state.get("skillgradMomentum"),
                        } if skillgrad else state["history"]
                    ),
                    "COMPONENT_ROOT": "components/{}".format(component),
                })
                proposal_path = child / "proposal.json"
                if patch is None:
                    patch = self.call_modifier(
                        "rl_component_patch_{}".format(slot.lower()),
                        self.modifier_system("rl-harness-patch.schema.json", component),
                        patch_prompt,
                        iteration_root / "patches" / slot,
                        lambda value, target=component: self.validate_component_patch(value, target),
                    )
                    write_json(proposal_path, patch)
                self.apply_full_patch(child, patch)
                self.validate_candidate(child, self.candidate_root(method), refresh=True)
                if patch["decision"] == "no_change":
                    development_summary = dict(parent_development_summary)
                else:
                    development_results = self.run_task_set(
                        batch,
                        child,
                        "actor",
                        iteration_root / "prefilter" / child_id,
                    )
                    development_summary = self.summarize_results(development_results)
                evaluated.append({
                    "candidateId": child_id,
                    "component": component,
                    "slot": slot,
                    "decision": patch["decision"],
                    "developmentSummary": development_summary,
                    "selectionSummary": None,
                    "shortlisted": False,
                })

            shortlist = self.shortlist_rl_candidates(evaluated, prefilter_top_k)
            shortlisted_ids = {item["candidateId"] for item in shortlist}
            fold_id, fold_tasks = self.reward_selection_context(iteration)
            parent_summary = self.selection_summary(
                method, parent_id, parent, fold_id, fold_tasks, iteration_root
            )
            for item in evaluated:
                item["shortlisted"] = item["candidateId"] in shortlisted_ids
                if not item["shortlisted"]:
                    continue
                child = self.candidate_root(method) / item["candidateId"]
                item["selectionSummary"] = self.selection_summary(
                    method, item["candidateId"], child, fold_id, fold_tasks, iteration_root
                )

            selectable = [item for item in shortlist if item["selectionSummary"] is not None]
            best = max(
                selectable,
                key=lambda item: self.rl_reward_key(item["selectionSummary"]) + (item["candidateId"],),
            ) if selectable else None
            accepted = best is not None and self.rl_candidate_better(best["selectionSummary"], parent_summary)
            accepted_id = best["candidateId"] if accepted else None
            transitions = (
                self.paired_success_transitions(parent_summary, best["selectionSummary"])
                if best is not None and self.reward_policy["recordPairedSuccessTransitions"] else None
            )
            decision = {
                "iteration": iteration,
                "selectionFold": fold_id,
                "parent": parent_id,
                "child": best["candidateId"] if best else None,
                "accepted": accepted,
                "objective": self.rl_objective_name(),
                "parentSummary": parent_summary,
                "childSummary": best["selectionSummary"] if best else None,
                "candidateSummaries": evaluated,
                "prefilterObjective": self.rl_objective_name(),
                "prefilterTopK": prefilter_top_k,
                "pairedSuccessTransitions": transitions,
                "acceptanceRule": self.reward_policy["rl"],
                "optimizerStyle": optimizer_style,
            }
            if best is not None:
                decision["fixRegressionTable"] = fix_regression_table(
                    parent_summary,
                    best["selectionSummary"],
                )
            if autosaddler:
                reflection_prompt = render_prompt("rl/reflection.md", {
                    "ITERATION": iteration,
                    "REWARD_CONTRACT": self.rl_reward_contract(),
                    "PREVIOUS_MEMORY": json_text(state.get("evolutionMemory") or {}),
                    "CANDIDATE_OUTCOMES": json_text(evaluated),
                    "FIX_REGRESSION_TABLE": json_text(decision.get("fixRegressionTable") or {}),
                })
                reflection = self.call_modifier(
                    "autosaddler_reflection",
                    self.modifier_system("training-reflection.schema.json", ",".join(visible_components)),
                    reflection_prompt,
                    iteration_root / "reflection",
                    lambda value, current_iteration=iteration: self.validate_training_reflection(
                        value, current_iteration
                    ),
                )
                decision["reflection"] = reflection
                state["evolutionMemory"] = reflection
            if skillgrad:
                momentum_prompt = render_prompt("rl/skillgrad-momentum.md", {
                    "ITERATION": iteration,
                    "REWARD_CONTRACT": self.rl_reward_contract(),
                    "PREVIOUS_MEMORY": json_text(state.get("skillgradMomentum") or {}),
                    "CANDIDATE_OUTCOMES": json_text(evaluated),
                    "FIX_REGRESSION_TABLE": json_text(decision.get("fixRegressionTable") or {}),
                })
                momentum = self.call_modifier(
                    "skillgrad_momentum",
                    self.modifier_system("training-reflection.schema.json", "S"),
                    momentum_prompt,
                    iteration_root / "momentum",
                    lambda value, current_iteration=iteration: self.validate_training_reflection(
                        value, current_iteration
                    ),
                )
                decision["skillgradMomentum"] = momentum
                state["skillgradMomentum"] = momentum
            write_json(iteration_root / "acceptance.json", decision)
            self.update_candidate_statuses(method, evaluated, accepted_id)
            state["iteration"] = iteration
            state["currentCandidateId"] = accepted_id or parent_id
            state["history"].append(decision)
            if autosaddler:
                dag = state.setdefault("evoDag", {"nodes": {}, "edges": []})
                dag["nodes"].setdefault(parent_id, {"candidateId": parent_id, "status": "parent"})
                for item in evaluated:
                    dag["nodes"][item["candidateId"]] = {
                        "candidateId": item["candidateId"],
                        "component": item["component"],
                        "status": "accepted" if item["candidateId"] == accepted_id else "rejected",
                        "developmentSummary": item["developmentSummary"],
                        "selectionSummary": item["selectionSummary"],
                    }
                    dag["edges"].append({
                        "iteration": iteration,
                        "parent": parent_id,
                        "child": item["candidateId"],
                        "component": item["component"],
                        "accepted": item["candidateId"] == accepted_id,
                    })
                write_json(self.output_root / "artifacts" / "autosaddler-evo-dag.json", dag)
            state["status"] = "training"
            state["updatedAt"] = utc_now()
            write_json(self.output_root / "checkpoints" / (method + ".json"), state)
            self.event("iteration_completed", method=method, **decision)
            self.write_usage_ledger()

        state["status"] = "trained"
        state["updatedAt"] = utc_now()
        write_json(self.output_root / "checkpoints" / (method + ".json"), state)

    def train_autosaddler(self):
        return self.train_rl(method="autosaddler", mode="full", optimizer_style="autosaddler")

    def train_skillgrad(self):
        return self.train_rl(method="skillgrad", mode="skill", optimizer_style="skillgrad")

    def evaluate_internal_holdout(self):
        policy = self.config.get("evaluationPolicy", {})
        methods = policy["methods"] if "methods" in policy else [
            method
            for method in ("sft_only", "rl_only", "rl_full", "rl_skill_then_full", "skillgrad", "autosaddler")
            if (self.output_root / "checkpoints" / (method + ".json")).exists()
            and read_json(self.output_root / "checkpoints" / (method + ".json")).get("status") == "trained"
        ]
        summaries = {}
        if policy.get("includeInitial", True):
            initial_candidate = self.initial_candidate()
            initial_results = self.run_evaluation_task_set(
                self.tasks["holdout"],
                initial_candidate,
                self.output_root / "runs" / "shared" / "internal-holdout" / self.initial_candidate_id,
            )
            summaries["initial"] = {
                **self.summarize_results(initial_results),
                "candidateId": self.initial_candidate_id,
            }
        for method in methods:
            state = self.initialize_arm(method)
            if state.get("status") != "trained":
                raise RuntimeError(
                    "cannot evaluate {} before training completes (status={})".format(
                        method, state.get("status")
                    )
                )
            candidate = self.candidate_root(method) / state["currentCandidateId"]
            results = self.run_evaluation_task_set(
                self.tasks["holdout"],
                candidate,
                self.output_root / "runs" / method / "internal-holdout" / state["currentCandidateId"],
            )
            summary = self.summarize_results(results)
            summary["candidateId"] = state["currentCandidateId"]
            write_json(self.output_root / "runs" / method / "internal-holdout-summary.json", summary)
            summaries[method] = summary
        write_json(self.output_root / "artifacts" / "internal-holdout-comparison.json", summaries)
        self.event("internal_holdout_completed", summaries=summaries)
        self.write_usage_ledger()

    def evaluate_final(self):
        self.evaluate_internal_holdout()
        policy = self.config.get("evaluationPolicy", {})
        methods = policy["methods"] if "methods" in policy else [
            method
            for method in ("sft_only", "rl_only", "rl_full", "rl_skill_then_full", "skillgrad", "autosaddler")
            if (self.output_root / "checkpoints" / (method + ".json")).exists()
            and read_json(self.output_root / "checkpoints" / (method + ".json")).get("status") == "trained"
        ]
        summaries = {}
        if policy.get("includeInitial", True):
            initial_candidate = self.initial_candidate()
            initial_results = self.run_evaluation_task_set(
                self.tasks["test"],
                initial_candidate,
                self.output_root / "runs" / "shared" / "final-test" / self.initial_candidate_id,
            )
            summaries["initial"] = {
                **self.summarize_results(initial_results),
                "candidateId": self.initial_candidate_id,
            }
        for method in methods:
            state = self.initialize_arm(method)
            candidate = self.candidate_root(method) / state["currentCandidateId"]
            results = self.run_evaluation_task_set(
                self.tasks["test"],
                candidate,
                self.output_root / "runs" / method / "final-test" / state["currentCandidateId"],
            )
            summary = self.summarize_results(results)
            summary["candidateId"] = state["currentCandidateId"]
            write_json(self.output_root / "runs" / method / "final-test-summary.json", summary)
            summaries[method] = summary
        write_json(self.output_root / "artifacts" / "final-comparison.json", summaries)
        self.event("final_evaluation_completed", summaries=summaries)
        self.write_usage_ledger()

    def run_evaluation_task_set(self, tasks, candidate, output_root):
        original_concurrency = self.training["actorConcurrency"]
        self.training["actorConcurrency"] = int(
            self.config.get("evaluationPolicy", {}).get("actorConcurrency", 5)
        )
        try:
            return self.run_task_set(tasks, candidate, "actor", output_root)
        finally:
            self.training["actorConcurrency"] = original_concurrency

    def baseline(self):
        super().baseline()
        self.write_usage_ledger()

    def smoke(self):
        state = self.initialize_arm("sft_only")
        candidate = self.candidate_root("sft_only") / state["currentCandidateId"]
        fold_id, tasks = self.selection_context(1)
        results = self.run_task_set(
            tasks,
            candidate,
            "actor",
            self.output_root / "runs" / "shared" / "engineering-smoke" / fold_id,
        )
        summary = self.summarize_results(results)
        gates = {
            "taskCountComplete": summary["count"] == len(tasks),
            "workspacePolicyErrorsZero": summary["workspacePolicyErrorCount"] == 0,
            "tokenAccountingComplete": summary["usageSources"]["missing"] == 0,
            "tokenTotalsNonzero": summary["totalInputTokens"] > 0 and summary["totalOutputTokens"] > 0,
        }
        report = {
            "schemaVersion": 1,
            "completedAt": utc_now(),
            "candidateId": state["currentCandidateId"],
            "selectionFold": fold_id,
            "taskIds": [task["id"] for task in tasks],
            "summary": summary,
            "gates": gates,
            "passed": all(gates.values()),
        }
        write_json(self.output_root / "artifacts" / "engineering-smoke.json", report)
        self.write_usage_ledger()
        self.event("engineering_smoke_completed", passed=report["passed"], gates=gates)
        if not report["passed"]:
            raise RuntimeError("engineering smoke gates failed: {}".format(gates))

    def diagnose_teacher_ned(self):
        diagnostic_config = self.config.get("diagnostics", {})
        sample_size = int(diagnostic_config.get("teacherTasksPerSplit", 8))
        attempt_limit = int(self.teacher_policy["attempts"])
        self.initialize_arm("sft_only")
        candidate = self.candidate_root("sft_only") / self.initial_candidate_id
        task_records = []

        for split in ("train", "validation"):
            teacher_root = self.output_root / "runs" / "shared" / "teacher" / split
            student_root = self.output_root / "runs" / "shared" / "teacher-ned-diagnostic" / "student" / split
            for task in self.tasks[split][:sample_size]:
                attempts = []
                for attempt in range(1, attempt_limit + 1):
                    attempt_path = teacher_root / task["id"] / "attempt-{}".format(attempt)
                    result = self.run_rollout(task, candidate, "teacher", attempt_path, attempt)
                    attempts.append(result)
                    if result["score"]["hardSuccess"]:
                        break
                chosen = sorted(
                    attempts,
                    key=lambda item: (item["score"]["hardSuccess"], item["score"]["accuracy"]),
                    reverse=True,
                )[0]
                write_json(teacher_root / task["id"] / "selected.json", chosen)
                student = self.run_rollout(task, candidate, "actor", student_root / task["id"])
                teacher_actions = chosen["trace"].get("semanticActions") or []
                student_actions = student["trace"].get("semanticActions") or []
                first_success_attempt = next(
                    (item["attempt"] for item in attempts if item["score"]["hardSuccess"]),
                    None,
                )
                ned = (
                    semantic_ned(student_actions, teacher_actions)
                    if chosen["score"]["hardSuccess"] and student_actions and teacher_actions else None
                )
                task_records.append({
                    "split": split,
                    "taskId": task["id"],
                    "instructionType": task["publicMetadata"].get("instructionType"),
                    "attemptsRun": len(attempts),
                    "firstVerifiedSuccessAttempt": first_success_attempt,
                    "teacherScore": chosen["score"],
                    "studentScore": student["score"],
                    "studentActionCount": len(student_actions),
                    "teacherActionCount": len(teacher_actions),
                    "ned": ned,
                })

        total = len(task_records)
        ned_values = [item["ned"] for item in task_records if item["ned"] is not None]
        success_at = {
            str(limit): sum(
                item["firstVerifiedSuccessAttempt"] is not None
                and item["firstVerifiedSuccessAttempt"] <= limit
                for item in task_records
            ) / float(total) if total else 0.0
            for limit in (1, 3, 5)
        }
        rounded_ned_values = sorted({round(value, 6) for value in ned_values})
        gates = {
            "taskCountComplete": total == sample_size * 2,
            "teacherSuccessAt5Sufficient": success_at["5"] >= float(
                diagnostic_config.get("minimumTeacherSuccessAt5", 0.75)
            ),
            "nedCoverageSufficient": len(ned_values) >= int(diagnostic_config.get("minimumNedCount", 8)),
            "nedBelowOne": (
                any(value < 1.0 for value in ned_values)
                if diagnostic_config.get("requireNedBelowOne", True) else True
            ),
            "nedHasVariation": len(rounded_ned_values) > 1,
        }
        report = {
            "schemaVersion": 1,
            "completedAt": utc_now(),
            "sampleSizePerSplit": sample_size,
            "teacherAttemptLimit": attempt_limit,
            "successAt": success_at,
            "ned": {
                "count": len(ned_values),
                "mean": sum(ned_values) / len(ned_values) if ned_values else None,
                "minimum": min(ned_values) if ned_values else None,
                "maximum": max(ned_values) if ned_values else None,
                "distinctRoundedValues": rounded_ned_values,
            },
            "tasks": task_records,
            "gates": gates,
            "passed": all(gates.values()),
        }
        write_json(self.output_root / "artifacts" / "teacher-ned-diagnostic.json", report)
        self.write_usage_ledger()
        self.event("teacher_ned_diagnostic_completed", passed=report["passed"], gates=gates)
        if not report["passed"]:
            raise RuntimeError("teacher/NED diagnostic gates failed: {}".format(gates))

    def status(self):
        reconcile_stale_launches(self.output_root)
        self.write_usage_ledger()
        super().status()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "prepare",
            "collect-teachers",
            "collect-conflict-teachers",
            "collect-self-traces",
            "baseline",
            "train-sft",
            "train-rl",
            "train-rl-full",
            "train-rl-skill-then-full",
            "train-autosaddler",
            "train-skillgrad",
            "evaluate-final",
            "resume-final",
            "evaluate-validation-ned",
            "run-all",
            "run-parallel",
            "status",
            "smoke",
            "diagnose-teacher-ned",
            "stht-probe",
            "stht-select",
            "train-stht-sft",
            "train-stht-rl",
            "run-stht",
            "run-stht-downstream",
            "evaluate-sft-learning-curve",
            "evaluate-rl-learning-curve",
            "evaluate-autosaddler-learning-curve",
        ],
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    experiment = SpreadsheetExperiment(args.config)
    commands = {
        "prepare": experiment.prepare,
        "collect-teachers": experiment.collect_teachers,
        "collect-conflict-teachers": experiment.collect_conflict_teachers,
        "collect-self-traces": experiment.collect_self_traces,
        "baseline": experiment.baseline,
        "train-sft": experiment.train_sft,
        "train-rl": experiment.train_rl,
        "train-rl-full": experiment.train_rl_full,
        "train-rl-skill-then-full": experiment.train_rl_skill_then_full,
        "train-autosaddler": experiment.train_autosaddler,
        "train-skillgrad": experiment.train_skillgrad,
        "evaluate-final": experiment.evaluate_final,
        "resume-final": experiment.resume_final,
        "evaluate-validation-ned": experiment.evaluate_validation_ned,
        "run-all": experiment.run_all,
        "run-parallel": experiment.run_parallel,
        "status": experiment.status,
        "smoke": experiment.smoke,
        "diagnose-teacher-ned": experiment.diagnose_teacher_ned,
        "stht-probe": experiment.run_stht_probe,
        "stht-select": experiment.select_stht_supervision,
        "train-stht-sft": experiment.train_stht_sft,
        "train-stht-rl": experiment.train_stht_rl,
        "run-stht": experiment.run_stht,
        "run-stht-downstream": experiment.run_stht_downstream,
        "evaluate-sft-learning-curve": experiment.evaluate_sft_learning_curve,
        "evaluate-rl-learning-curve": experiment.evaluate_rl_learning_curve,
        "evaluate-autosaddler-learning-curve": lambda: experiment.evaluate_rl_learning_curve(
            method="autosaddler"
        ),
    }
    if args.command == "status":
        commands[args.command]()
        return
    experiment.prepare()
    if args.command == "prepare":
        return

    recorder = LaunchRecorder(experiment, args.command, sys.argv)
    recorder.start()
    previous_handlers = {}

    def terminate(signum, frame):
        raise RuntimeError("received termination signal {}".format(signum))

    for signal_name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, signal_name):
            signal_value = getattr(signal, signal_name)
            previous_handlers[signal_value] = signal.getsignal(signal_value)
            signal.signal(signal_value, terminate)
    try:
        commands[args.command]()
    except BaseException as error:
        try:
            experiment.write_usage_ledger()
        except Exception:
            pass
        recorder.finish(error)
        raise
    else:
        recorder.finish()
    finally:
        for signal_value, handler in previous_handlers.items():
            signal.signal(signal_value, handler)


if __name__ == "__main__":
    main()
