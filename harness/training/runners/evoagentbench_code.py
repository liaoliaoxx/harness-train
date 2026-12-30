#!/usr/bin/env python3

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.training.runners.alfworld_pipeline import (  # noqa: E402
    COMPONENT_FILES,
    call_json_model,
    normalize_diagnosis,
)

BENCHMARK_ROOT = PROJECT_ROOT / "datasets" / "EvoAgentBench" / "benchmark"
PYTHON = PROJECT_ROOT / ".envs" / "evoagentbench" / "bin" / "python"
RUNNER = BENCHMARK_ROOT / "src" / "run.py"
VALIDATE_SCRIPT = PROJECT_ROOT / "scripts" / "validate_harness.py"
OUTPUT_ROOT = Path(os.environ.get(
    "HARNESS_EVOAGENTBENCH_OUTPUT_ROOT",
    PROJECT_ROOT / "outputs" / "evoagentbench-code",
))
TABLE10_ROOT = OUTPUT_ROOT / "table10"
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
NODE_BINARY = os.environ.get("HARNESS_NODE_BINARY", "node")
SEED = 20260916
METHODS = (
    "full-rl",
    "correct-sft",
    "self-sft-full-rl",
    "uniform-sft-full-rl",
    "stht-all-failure",
    "skillgrad-full-rl",
    "stht-autosaddler",
)
METHOD_PHASES = {
    "full-rl": (("rl", None),),
    "correct-sft": (("sft", "correct"),),
    "self-sft-full-rl": (("sft", "self"), ("rl", None)),
    "uniform-sft-full-rl": (("sft", "uniform"), ("rl", None)),
    "stht-all-failure": (("sft", "stht"), ("rl", None)),
    "skillgrad-full-rl": (("skillgrad", None), ("rl", None)),
    "stht-autosaddler": (("autosaddler", None),),
}
MODEL_CONFIG = {
    "actor": {"provider": "qwen-local", "model": "Qwen3.6-35B-A3B"},
    "teacher": {"provider": "jd-gateway", "model": "GPT-5.5-joybuilder"},
    "modifier": {
        "model": "GPT-5.5-joybuilder",
        "baseUrl": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "apiKeyEnv": OPENAI_API_KEY_ENV,
    },
}
POLICY = {
    "sftIterations": 1,
    "rlIterations": 10,
    "candidatesPerIteration": 5,
    "prefilterTopK": 2,
    "developmentBatchSize": 6,
    "selectionCount": 10,
    "teacherAttempts": 3,
    "parallel": 4,
}
EVALUATION_VERSION = 2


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


def split_ids():
    return read_json(BENCHMARK_ROOT / "data" / "splits" / "code_implementation.json")


def partition():
    path = TABLE10_ROOT / "shared" / "partition.json"
    if path.is_file():
        return read_json(path)
    ids = sorted(split_ids()["train"], key=lambda task_id: stable_hash("{}\0{}".format(SEED, task_id)))
    value = {
        "schemaVersion": 1,
        "seed": SEED,
        "patch_development": ids[:60],
        "online_selection": ids[60:100],
        "internal_holdout": ids[100:120],
        "unused_train": ids[120:],
        "final_test": split_ids()["test"],
    }
    write_json(path, value)
    return value


def probe_result(task_id, trial):
    return TABLE10_ROOT / "shared" / "pi" / "probe" / "{}__trial_{}".format(task_id, trial) / "result.json"


def result_reward(result):
    return float((result.get("verifier_result") or {}).get("reward") or 0.0)


def candidate_digest(candidate):
    return read_json(Path(candidate) / "manifest.json")["contentDigest"]


def runtime_env():
    environment = os.environ.copy()
    paths = []
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(path for path in paths if Path(path).is_dir())
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    if not environment.get(OPENAI_API_KEY_ENV):
        raise RuntimeError("missing {}".format(OPENAI_API_KEY_ENV))
    return environment


def agent_config(candidate, role, root, models=None):
    model = (models or MODEL_CONFIG)[role]
    agent_path = root / "agent.json"
    config_path = root / "config.json"
    write_json(agent_path, {
        "name": "pi",
        "command": NODE_BINARY,
        # Credentials are inherited from runtime_env, never copied to artifacts.
        "env": {},
        "harness": {
            "project_root": str(PROJECT_ROOT),
            "candidate": str(Path(candidate).resolve()),
            "node_binary": NODE_BINARY,
            "provider": model["provider"],
            "model": model["model"],
            **({"model_config": str(root / "pi-models.json")} if models else {}),
        },
    })
    if models:
        from harness.training.online_runtime import pi_config
        write_json(root / "pi-models.json", pi_config(models))
    write_json(config_path, {
        "agent_configs": {"pi": str(agent_path)},
        "agent": "pi",
        "domain": {
            "name": "code_implementation",
            "config": str(BENCHMARK_ROOT / "src/domains/code_implementation/code_implementation.yaml"),
        },
        "job_dir": str(root / "jobs"),
        "trials": 1,
        "parallel": POLICY["parallel"],
        "max_retries": 2,
        "live": False,
    })
    return config_path


def run_official(candidate, task_ids, output_root, role="actor", trials=1, models=None):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    global_lock_path = TABLE10_ROOT / "shared" / "pi" / ".official-evaluator.lock"
    global_lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output_root / ".run.lock"
    with global_lock_path.open("a", encoding="utf-8") as global_lock:
        fcntl.flock(global_lock.fileno(), fcntl.LOCK_EX)
        with lock_path.open("a", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            results_root = output_root / "runtime" / "jobs" / "results"
            for task_id in task_ids:
                for trial in range(1, trials + 1):
                    trial_root = results_root / "{}__trial_{}".format(task_id, trial)
                    result_path = trial_root / "result.json"
                    if invalid_candidate_cache(result_path):
                        shutil.rmtree(trial_root)
            cache_complete = all(
                (results_root / "{}__trial_{}".format(task_id, trial) / "result.json").is_file()
                for task_id in task_ids
                for trial in range(1, trials + 1)
            )
            if not cache_complete:
                config_path = agent_config(candidate, role, output_root / "runtime", models=models)
                command = [
                    str(PYTHON), str(RUNNER), "--config", str(config_path), "--agent", "pi",
                    "--domain", "code_implementation", "--task", ",".join(task_ids),
                    "--trials", str(trials), "--parallel", str(POLICY["parallel"]),
                    "--parallel-trials", "--job", "results",
                ]
                log_path = output_root / "run.log"
                with log_path.open("a", encoding="utf-8") as handle:
                    completed = subprocess.run(
                        command, cwd=str(BENCHMARK_ROOT), env=runtime_env(),
                        stdout=handle, stderr=subprocess.STDOUT,
                    )
                if completed.returncode:
                    raise RuntimeError("EvoAgentBench runner failed with rc={}: {}".format(
                        completed.returncode, log_path
                    ))
    results = []
    for task_id in task_ids:
        for trial in range(1, trials + 1):
            path = output_root / "runtime" / "jobs" / "results" / "{}__trial_{}".format(task_id, trial) / "result.json"
            if not path.is_file():
                raise RuntimeError("missing official verifier result: {}".format(path))
            results.append(read_json(path))
    return results


def invalid_candidate_cache(path):
    path = Path(path)
    if not path.is_file():
        return False
    try:
        result = read_json(path)
    except (OSError, ValueError):
        return True
    exception = result.get("exception_info") or {}
    message = str(exception.get("message") or "")
    return any(fragment in message for fragment in (
        "invalid status: training_candidate",
        "parent candidate does not exist",
    ))


def collect_teacher():
    root = TABLE10_ROOT / "shared" / "teacher"
    marker = root / "complete.json"
    if marker.is_file():
        return read_json(marker)
    candidate = PROJECT_ROOT / "harness" / "candidates" / "pi-initial-v1"
    split = partition()
    ids = split["patch_development"] + split["online_selection"] + split["internal_holdout"]
    results = run_official(candidate, ids, root, role="teacher", trials=POLICY["teacherAttempts"])
    by_task = {}
    for result in results:
        by_task.setdefault(result["task_name"], []).append(result)
    selected = []
    for task_id in ids:
        attempts = by_task[task_id]
        chosen = max(attempts, key=lambda item: (result_reward(item), -int(item.get("trial") or 0)))
        selected_path = root / "selected" / task_id / "result.json"
        write_json(selected_path, chosen)
        selected.append({
            "taskId": task_id,
            "trial": chosen.get("trial"),
            "reward": result_reward(chosen),
            "result": str(selected_path),
        })
    summary = {
        "schemaVersion": 1,
        "complete": True,
        "taskCount": len(ids),
        "successfulTrajectories": sum(item["reward"] > 0 for item in selected),
        "records": selected,
        "completedAt": utc_now(),
    }
    write_json(marker, summary)
    return summary


class Optimizer:
    def __init__(self, method):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.root = TABLE10_ROOT / "pi" / method
        self.candidate_root = self.root / "candidates"
        self.checkpoint_path = self.root / "checkpoint.json"
        self.status_path = self.root / "status.json"
        self.partition = partition()

    def stage_initial(self):
        source = PROJECT_ROOT / "harness" / "candidates" / "pi-initial-v1"
        target = self.candidate_root / "pi-initial-v1"
        if not target.exists():
            self.candidate_root.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target)
        return target

    def load_state(self):
        if self.checkpoint_path.is_file():
            return read_json(self.checkpoint_path)
        initial_candidate_id = "pi-initial-v1"
        if self.method == "stht-autosaddler":
            marker = TABLE10_ROOT / "pi" / "stht-all-failure" / "checkpoints" / "stht_sft" / "manifest.json"
            source = Path(read_json(marker)["candidatePath"])
            initial_candidate_id = read_json(source / "manifest.json")["harnessId"]
            target = self.candidate_root / initial_candidate_id
            if not target.exists():
                self.candidate_root.mkdir(parents=True, exist_ok=True)
                shutil.copytree(source, target)
        else:
            self.stage_initial()
        state = {
            "schemaVersion": 1,
            "status": "training",
            "method": self.method,
            "phaseIndex": 0,
            "phaseIteration": 0,
            "currentCandidateId": initial_candidate_id,
            "history": [],
            "skillgrad": {component: {"attempts": 0, "accepted": 0, "gain": 0.0}
                          for component in COMPONENT_FILES},
            "autosaddlerDag": {"nodes": {}, "edges": []},
            "updatedAt": utc_now(),
        }
        write_json(self.checkpoint_path, state)
        return state

    def candidate(self, candidate_id):
        return self.candidate_root / candidate_id

    def initial_ready(self):
        return all(probe_result(task_id, 1).is_file() for task_id in (
            self.partition["patch_development"]
            + self.partition["online_selection"]
            + self.partition["internal_holdout"]
        ))

    def evaluate(self, candidate, split, task_ids, label):
        manifest_path = candidate / "manifest.json"
        manifest = read_json(manifest_path)
        if manifest.get("status") == "training_candidate":
            manifest["status"] = "draft"
            write_json(manifest_path, manifest)
        digest = candidate_digest(candidate)
        summary_path = self.root / "runs" / label / "summary.json"
        if summary_path.is_file():
            summary = read_json(summary_path)
            if (
                summary.get("evaluationVersion") == EVALUATION_VERSION
                and summary.get("candidateContentDigest") == digest
                and summary.get("taskIds") == task_ids
            ):
                return summary
        if digest == candidate_digest(self.stage_initial()) and split != "final_test":
            missing = [task_id for task_id in task_ids if not probe_result(task_id, 1).is_file()]
            if missing:
                raise RuntimeError("Initial probe trial-1 missing for {} tasks".format(len(missing)))
            results = [read_json(probe_result(task_id, 1)) for task_id in task_ids]
        else:
            cache = TABLE10_ROOT / "shared" / "pi" / "evaluation-cache" / digest / split
            results = run_official(candidate, task_ids, cache)
        summary = {
            "schemaVersion": 1,
            "evaluationVersion": EVALUATION_VERSION,
            "candidateId": read_json(candidate / "manifest.json")["harnessId"],
            "candidateContentDigest": digest,
            "split": split,
            "taskIds": task_ids,
            "count": len(results),
            "successCount": sum(result_reward(result) > 0 for result in results),
            "successRate": sum(result_reward(result) > 0 for result in results) / len(results),
            "meanReward": sum(result_reward(result) for result in results) / len(results),
            "results": [{
                "taskId": result["task_name"],
                "reward": result_reward(result),
                "trial": result.get("trial"),
                "response": (result.get("agent_result") or {}).get("response", "")[-12000:],
                "verifier": result.get("verifier_result"),
            } for result in results],
            "completedAt": utc_now(),
        }
        write_json(summary_path, summary)
        return summary

    def selected_teacher_records(self, selector):
        summary = read_json(TABLE10_ROOT / "shared" / "teacher" / "complete.json")
        successful = [item for item in summary["records"] if item["reward"] > 0]
        if selector == "correct":
            chosen = successful
        elif selector == "uniform":
            chosen = sorted(successful, key=lambda item: stable_hash("uniform\0" + item["taskId"]))[:10]
        elif selector == "stht":
            scored = []
            for task_id in self.partition["patch_development"]:
                rewards = [result_reward(read_json(probe_result(task_id, trial)))
                           for trial in range(1, 9) if probe_result(task_id, trial).is_file()]
                if len(rewards) == 8:
                    scored.append((sum(rewards), task_id))
            selected_ids = {task_id for _, task_id in sorted(scored)[:10]}
            chosen = [item for item in successful if item["taskId"] in selected_ids]
        else:
            chosen = []
        if not chosen:
            raise RuntimeError("no verified teacher records for {}".format(selector))
        return [read_json(item["result"]) for item in chosen]

    def supervision(self, selector, parent_summary):
        if selector == "self":
            records = []
            for task_id in self.partition["patch_development"]:
                result = read_json(probe_result(task_id, 1))
                if result_reward(result) > 0:
                    records.append(result)
            return records
        if selector:
            return self.selected_teacher_records(selector)
        failures = [item for item in parent_summary["results"] if item["reward"] <= 0]
        return failures or parent_summary["results"]

    def component_snapshot(self, candidate):
        snapshot = {}
        for component in COMPONENT_FILES:
            root = candidate / "components" / component
            snapshot[component] = {
                path.relative_to(root).as_posix(): {
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "content": path.read_text(encoding="utf-8")[:12000],
                }
                for path in sorted(root.rglob("*")) if path.is_file()
            }
        return snapshot

    def diagnosis(self, parent, parent_summary, supervision, phase, output_dir, memory):
        parent_id = read_json(parent / "manifest.json")["harnessId"]
        system = (
            "Diagnose a five-component coding-agent harness for Code Implementation tasks. Return JSON "
            "with schemaVersion=1, parentHarnessId, summary, preserveBehaviors, and componentAttribution "
            "covering P,S,T,W,L exactly. Each attribution has component, supported, confidence, "
            "evidenceTaskIds, eventIds, cause, intervention. Optimize official verifier pass rate. "
            "Never encode task IDs, exact solutions, hidden tests, or benchmark answers into the harness."
        )
        def compact(result):
            if "task_name" in result:
                return {
                    "taskId": result["task_name"],
                    "reward": result_reward(result),
                    "response": (result.get("agent_result") or {}).get("response", "")[-8000:],
                    "verifier": result.get("verifier_result"),
                }
            return result
        user = json.dumps({
            "phase": phase,
            "parentHarnessId": parent_id,
            "rewardContract": "maximize official LiveCodeBench verifier pass rate",
            "parentResults": parent_summary["results"],
            "supervision": [compact(result) for result in supervision[:6]],
            "optimizerMemory": memory,
            "components": self.component_snapshot(parent),
        }, ensure_ascii=False)
        def validate(value):
            if value.get("schemaVersion") != 1 or value.get("parentHarnessId") != parent_id:
                raise ValueError("invalid diagnosis")
            if {item.get("component") for item in value.get("componentAttribution") or []} != set(COMPONENT_FILES):
                raise ValueError("diagnosis must cover P/S/T/W/L")
        return call_json_model(
            MODEL_CONFIG["modifier"], system, user, output_dir,
            validator=validate, normalizer=normalize_diagnosis,
        )

    def validate_patch(self, value, component, parent_id):
        if value.get("schemaVersion") != 1 or value.get("parentHarnessId") != parent_id:
            raise ValueError("invalid patch parent")
        if value.get("decision") not in ("patch", "no_change"):
            raise ValueError("invalid patch decision")
        if value.get("targetComponent") != component:
            raise ValueError("invalid patch component")
        operations = value.get("operations")
        if not isinstance(operations, list):
            raise ValueError("invalid patch operations")
        if value["decision"] == "patch" and not operations:
            raise ValueError("patch requires operations")
        if value["decision"] == "no_change" and operations:
            raise ValueError("no_change requires no operations")

    def patch_candidate(self, parent, component, diagnosis, child_id, output_dir):
        parent_manifest = read_json(parent / "manifest.json")
        child = self.candidate_root / child_id
        proposal_path = output_dir / "parsed.json"
        if proposal_path.is_file():
            patch = read_json(proposal_path)
        else:
            system = (
                "Modify exactly one component of a Code Implementation agent harness. Return JSON with "
                "schemaVersion=1, parentHarnessId, decision=patch|no_change, targetComponent, hypothesis, "
                "evidenceTaskIds, operations, expectedRewardEffect, preserve, regressionRisks. Operations "
                "contain op=write|delete, path relative to the component root, expectedSha256, and content "
                "for writes. Make a minimal generalizable improvement; never embed task solutions."
            )
            user = json.dumps({
                "parentHarnessId": parent_manifest["harnessId"],
                "targetComponent": component,
                "diagnosis": diagnosis,
                "componentFiles": self.component_snapshot(parent)[component],
            }, ensure_ascii=False)
            patch = call_json_model(
                MODEL_CONFIG["modifier"], system, user, output_dir,
                validator=lambda value: self.validate_patch(value, component, parent_manifest["harnessId"]),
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
            "notes": "EvoAgentBench Code Implementation candidate",
        })
        write_json(child / "manifest.json", manifest)
        if patch["decision"] == "patch":
            component_root = (child / "components" / component).resolve()
            for operation in patch["operations"]:
                relative = Path(operation["path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("unsafe patch path")
                target = (component_root / relative).resolve()
                target.relative_to(component_root)
                expected = operation.get("expectedSha256")
                if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                    raise ValueError("sha256 precondition failed for {}".format(relative))
                if not target.exists() and expected is not None:
                    raise ValueError("new file requires null expectedSha256")
                if operation["op"] == "delete":
                    target.unlink(missing_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(operation["content"], encoding="utf-8")
        subprocess.run(
            [sys.executable, str(VALIDATE_SCRIPT), str(child),
             "--candidates-root", str(self.candidate_root), "--refresh-hashes"],
            cwd=str(PROJECT_ROOT), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        manifest = read_json(child / "manifest.json")
        manifest["status"] = "draft"
        write_json(child / "manifest.json", manifest)
        write_json(child / "proposal.json", patch)
        return child, patch

    def phase_iterations(self, phase):
        return POLICY["sftIterations"] if phase == "sft" else POLICY["rlIterations"]

    def deterministic_batch(self, split, count, salt):
        ids = sorted(self.partition[split], key=lambda task_id: stable_hash(salt + "\0" + task_id))
        return ids[:min(count, len(ids))]

    def choose_components(self, state, phase, iteration):
        components = list(COMPONENT_FILES)
        if phase == "skillgrad":
            stats = state["skillgrad"]
            components.sort(key=lambda item: (
                stats[item]["attempts"] > 0,
                -(stats[item]["gain"] / max(1, stats[item]["attempts"])),
                item,
            ))
        else:
            offset = (iteration - 1) % len(components)
            components = components[offset:] + components[:offset]
        return components[:POLICY["candidatesPerIteration"]]

    def run_iteration(self, state, phase, selector, iteration):
        write_json(self.status_path, {
            "schemaVersion": 1,
            "state": "running",
            "complete": False,
            "method": self.method,
            "phase": phase,
            "iteration": iteration,
            "candidateId": state["currentCandidateId"],
            "updatedAt": utc_now(),
        })
        parent = self.candidate(state["currentCandidateId"])
        development_ids = self.deterministic_batch(
            "patch_development", POLICY["developmentBatchSize"],
            "{}-{}-{}-development".format(self.method, phase, iteration),
        )
        parent_development = self.evaluate(
            parent, "patch_development", development_ids,
            "phase-{:02d}-{}-iter-{:02d}-parent-development".format(state["phaseIndex"] + 1, phase, iteration),
        )
        supervision = self.supervision(selector, parent_development)
        iteration_root = self.root / "iterations" / "phase-{:02d}-{}".format(
            state["phaseIndex"] + 1, phase
        ) / "iteration-{:02d}".format(iteration)
        memory = state["skillgrad"] if phase == "skillgrad" else state["autosaddlerDag"]
        diagnosis = self.diagnosis(parent, parent_development, supervision, phase, iteration_root / "diagnosis", memory)
        candidates = []
        for index, component in enumerate(self.choose_components(state, phase, iteration), 1):
            child_id = "{}-p{:02d}-i{:02d}-c{:02d}-{}-{}".format(
                self.method, state["phaseIndex"] + 1, iteration, index,
                component.lower(), candidate_digest(parent)[:8],
            )
            child, patch = self.patch_candidate(
                parent, component, diagnosis, child_id, iteration_root / "patches" / child_id
            )
            development = parent_development if patch["decision"] == "no_change" else self.evaluate(
                child, "patch_development", development_ids, "{}-development".format(child_id)
            )
            candidates.append({
                "candidateId": child_id,
                "component": component,
                "patchDecision": patch["decision"],
                "development": development,
            })
        shortlist = sorted(
            candidates, key=lambda item: (item["development"]["successRate"], item["candidateId"]), reverse=True
        )[:POLICY["prefilterTopK"]]
        selection_ids = self.deterministic_batch(
            "online_selection", POLICY["selectionCount"],
            "{}-{}-{}-selection".format(self.method, phase, iteration),
        )
        parent_selection = self.evaluate(
            parent, "online_selection", selection_ids,
            "phase-{:02d}-{}-iter-{:02d}-parent-selection".format(state["phaseIndex"] + 1, phase, iteration),
        )
        for item in shortlist:
            item["selection"] = self.evaluate(
                self.candidate(item["candidateId"]), "online_selection", selection_ids,
                "{}-selection".format(item["candidateId"]),
            )
        best = max(shortlist, key=lambda item: (item["selection"]["successRate"], item["candidateId"]))
        accepted = best["selection"]["successRate"] > parent_selection["successRate"]
        old_id = state["currentCandidateId"]
        if accepted:
            state["currentCandidateId"] = best["candidateId"]
        decision = {
            "phase": phase,
            "selector": selector,
            "iteration": iteration,
            "parentCandidateId": old_id,
            "parentSelection": parent_selection,
            "candidates": candidates,
            "accepted": accepted,
            "acceptedCandidateId": state["currentCandidateId"],
            "completedAt": utc_now(),
        }
        if phase == "skillgrad":
            for item in candidates:
                stats = state["skillgrad"][item["component"]]
                stats["attempts"] += 1
                stats["gain"] += item["development"]["successRate"] - parent_development["successRate"]
                if accepted and item["candidateId"] == state["currentCandidateId"]:
                    stats["accepted"] += 1
        if phase == "autosaddler":
            dag = state["autosaddlerDag"]
            dag["nodes"].setdefault(old_id, {"status": "parent"})
            for item in candidates:
                dag["nodes"][item["candidateId"]] = {
                    "component": item["component"],
                    "status": "accepted" if accepted and item["candidateId"] == state["currentCandidateId"] else "rejected",
                }
                dag["edges"].append({"parent": old_id, "child": item["candidateId"], "iteration": iteration})
            write_json(self.root / "artifacts" / "autosaddler-dag.json", dag)
        write_json(iteration_root / "acceptance.json", decision)
        state["phaseIteration"] = iteration
        state["history"].append(decision)
        state["updatedAt"] = utc_now()
        write_json(self.checkpoint_path, state)

    def run(self):
        if not self.initial_ready():
            raise RuntimeError("required Initial trial-1 cache is incomplete")
        state = self.load_state()
        if state.get("status") == "complete":
            return
        phases = METHOD_PHASES[self.method]
        while state["phaseIndex"] < len(phases):
            phase, selector = phases[state["phaseIndex"]]
            for iteration in range(state["phaseIteration"] + 1, self.phase_iterations(phase) + 1):
                self.run_iteration(state, phase, selector, iteration)
            state["phaseIndex"] += 1
            state["phaseIteration"] = 0
            write_json(self.checkpoint_path, state)
            if self.method == "stht-all-failure" and phase == "sft":
                candidate = self.candidate(state["currentCandidateId"])
                write_json(self.root / "checkpoints" / "stht_sft" / "manifest.json", {
                    "schemaVersion": 1,
                    "method": self.method,
                    "phase": "stht_sft",
                    "candidateId": state["currentCandidateId"],
                    "candidatePath": str(candidate),
                    "candidateContentDigest": candidate_digest(candidate),
                    "completedAt": utc_now(),
                })
        candidate = self.candidate(state["currentCandidateId"])
        final = {
            "internal_holdout": self.evaluate(candidate, "internal_holdout", self.partition["internal_holdout"], "final-internal-holdout"),
            "final_test": self.evaluate(candidate, "final_test", self.partition["final_test"], "final-test"),
        }
        state["status"] = "complete"
        state["updatedAt"] = utc_now()
        write_json(self.checkpoint_path, state)
        write_json(self.status_path, {
            "schemaVersion": 1,
            "state": "complete",
            "complete": True,
            "method": self.method,
            "candidateId": state["currentCandidateId"],
            "finalEvaluation": final,
            "completedAt": utc_now(),
        })


def main():
    parser = argparse.ArgumentParser(description="EvoAgentBench Code Implementation trainer")
    parser.add_argument("command", choices=("collect-teacher", "run", "status"))
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    if args.command == "collect-teacher":
        print(json.dumps(collect_teacher(), ensure_ascii=False, indent=2))
        return
    if not args.method:
        parser.error("--method is required")
    optimizer = Optimizer(args.method)
    if args.command == "run":
        optimizer.run()
    elif optimizer.status_path.is_file():
        print(json.dumps(read_json(optimizer.status_path), ensure_ascii=False, indent=2))
    elif optimizer.checkpoint_path.is_file():
        print(json.dumps(read_json(optimizer.checkpoint_path), ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"state": "not_started"}))


if __name__ == "__main__":
    main()
