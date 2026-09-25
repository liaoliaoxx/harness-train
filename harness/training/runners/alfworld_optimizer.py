#!/usr/bin/env python3

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.training.runners import alfworld as base  # noqa: E402
from harness.training.runners.alfworld_pipeline import (  # noqa: E402
    COMPONENT_FILES,
    Pipeline,
    call_json_model,
    normalize_diagnosis,
    read_json,
    safe_id,
    stable_hash,
    task_lock,
    write_json,
)

DEFAULT_CONFIG = PROJECT_ROOT / "harness" / "training" / "configs" / "alfworld-v1.json"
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
    "stht-all-failure": (("sft", "stht-all-failure"), ("rl", None)),
    "skillgrad-full-rl": (("skillgrad", None), ("rl", None)),
    "stht-autosaddler": (("autosaddler", None),),
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def content_digest(candidate):
    return read_json(Path(candidate) / "manifest.json")["contentDigest"]


def result_success(result):
    return bool(result.get("complete") and result.get("score", {}).get("success"))


def summarize_results(results):
    completed = [result for result in results if result.get("complete")]
    successes = [result for result in completed if result_success(result)]
    steps = [
        int(result.get("score", {}).get("environmentSteps") or 0)
        for result in completed
        if result.get("score", {}).get("environmentSteps") is not None
    ]
    usage = defaultdict(float)
    for result in completed:
        actor_usage = result.get("actor", {}).get("usage") or {}
        for key in ("input", "output", "cacheRead", "cacheWrite", "cost"):
            usage[key] += float(actor_usage.get(key) or 0)
    return {
        "taskCount": len(results),
        "completedCount": len(completed),
        "successCount": len(successes),
        "successRate": len(successes) / len(results) if results else 0.0,
        "meanEnvironmentSteps": sum(steps) / len(steps) if steps else None,
        "usage": {
            key: int(value) if key != "cost" else value for key, value in usage.items()
        },
    }


def reward_key(summary):
    steps = summary.get("meanEnvironmentSteps")
    return (
        float(summary.get("successRate") or 0.0),
        -float(steps if steps is not None else 10 ** 9),
        int(summary.get("completedCount") or 0),
    )


class Optimizer:
    def __init__(self, config_path, harness, method):
        if method not in METHODS:
            raise ValueError("unknown Table 10 method: {}".format(method))
        self.pipeline = Pipeline(config_path)
        self.config = self.pipeline.config
        self.harness = harness
        self.method = method
        self.policy = self.config.get("table10Training") or {}
        self.root = Path(self.config["outputRoot"]) / "table10" / "methods" / harness / method
        self.candidate_root = self.root / "candidates"
        self.checkpoint_path = self.root / "checkpoint.json"
        self.status_path = self.root / "status.json"
        self.evaluation_cache = (
            Path(self.config["outputRoot"]) / "pipeline" / "evaluation-cache" / harness
        )
        self.tasks = {
            split: base.load_split(split)
            for split in (
                "patch_development",
                "online_selection",
                "internal_holdout",
                "final_valid_seen",
                "final_valid_unseen",
            )
        }
        self.task_by_id = {
            task["id"]: task for tasks in self.tasks.values() for task in tasks
        }

    def iterations(self, phase):
        defaults = {"sft": 1, "rl": 10, "skillgrad": 10, "autosaddler": 10}
        configured = self.policy.get("iterations") or {}
        return int(configured.get(phase, defaults[phase]))

    def candidates_per_iteration(self, phase):
        defaults = {"sft": 5, "rl": 5, "skillgrad": 5, "autosaddler": 5}
        configured = self.policy.get("candidatesPerIteration") or {}
        return int(configured.get(phase, defaults[phase]))

    def stage_initial(self):
        source = base.HARNESSES[self.harness]
        manifest = read_json(source / "manifest.json")
        destination = self.candidate_root / manifest["harnessId"]
        if not destination.exists():
            self.candidate_root.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, destination)
        return destination

    def initial_state(self):
        initial = self.stage_initial()
        source_checkpoint = None
        source_digest = None
        if self.method == "stht-autosaddler":
            marker = (
                Path(self.config["outputRoot"])
                / "table10" / "methods" / self.harness / "stht-all-failure"
                / "checkpoints" / "stht_sft" / "manifest.json"
            )
            marker_value = read_json(marker)
            source = Path(marker_value["candidatePath"])
            initial = self.candidate_root / read_json(source / "manifest.json")["harnessId"]
            if not initial.exists():
                self.candidate_root.mkdir(parents=True, exist_ok=True)
                shutil.copytree(source, initial)
            source_checkpoint = str(marker)
            source_digest = marker_value["candidateContentDigest"]
        return {
            "schemaVersion": 1,
            "harness": self.harness,
            "method": self.method,
            "status": "training",
            "phaseIndex": 0,
            "phaseIteration": 0,
            "currentCandidateId": read_json(initial / "manifest.json")["harnessId"],
            "history": [],
            "skillgrad": {component: {"attempts": 0, "accepted": 0, "gain": 0.0}
                          for component in COMPONENT_FILES},
            "autosaddlerDag": {"nodes": {}, "edges": []},
            "sourceCheckpoint": source_checkpoint,
            "sourceCandidateContentDigest": source_digest,
            "updatedAt": utc_now(),
        }

    def load_state(self):
        if self.checkpoint_path.is_file():
            return read_json(self.checkpoint_path)
        state = self.initial_state()
        write_json(self.checkpoint_path, state)
        return state

    def candidate(self, candidate_id):
        path = self.candidate_root / candidate_id
        if not path.is_dir():
            raise RuntimeError("missing ALFWorld candidate: {}".format(path))
        return path

    def deterministic_tasks(self, split, count, salt):
        tasks = self.tasks[split]
        ordered = sorted(tasks, key=lambda task: stable_hash("{}\0{}".format(salt, task["id"])))
        return ordered[:min(int(count), len(ordered))]

    def evaluation_path(self, candidate, split, task):
        return (
            self.evaluation_cache / content_digest(candidate) / split / safe_id(task["id"])
        )

    def evaluate_task(self, candidate, split, task, codex_base_url):
        manifest = read_json(candidate / "manifest.json")
        cache_key = stable_hash("\0".join((
            "alfworld-table10-eval-v1",
            self.harness,
            manifest["contentDigest"],
            split,
            task["id"],
            self.config["models"]["actor"]["model"],
        )))
        output_dir = self.evaluation_path(candidate, split, task)
        result_path = output_dir / "result.json"
        if result_path.is_file():
            result = read_json(result_path)
            if result.get("complete") and result.get("cacheKey") == cache_key:
                return result
        with task_lock(output_dir / ".lock"):
            if result_path.is_file():
                result = read_json(result_path)
                if result.get("complete") and result.get("cacheKey") == cache_key:
                    return result
            return self.pipeline._bridge_episode(
                task,
                candidate,
                self.harness,
                self.pipeline.qwen_model(codex_base_url),
                output_dir,
                cache_key,
                "candidate-evaluation",
            )

    def evaluate(self, candidate, split, tasks, label):
        summary_path = self.root / "runs" / label / "summary.json"
        task_ids = [task["id"] for task in tasks]
        if summary_path.is_file():
            summary = read_json(summary_path)
            if (
                summary.get("candidateContentDigest") == content_digest(candidate)
                and summary.get("taskIds") == task_ids
                and int(summary.get("completedCount") or 0) == len(tasks)
            ):
                return summary
        concurrency = int(self.policy.get("actorConcurrency") or 2)
        results = []
        proxy_root = self.root / ".responses-proxy"
        with self.pipeline.codex_proxy(self.harness, proxy_root) as codex_base_url:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {
                    executor.submit(self.evaluate_task, candidate, split, task, codex_base_url): task
                    for task in tasks
                }
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    results.append(result)
                    print(json.dumps({
                        "method": self.method,
                        "label": label,
                        "taskId": result["taskId"],
                        "complete": result.get("complete"),
                        "success": result.get("score", {}).get("success"),
                    }, ensure_ascii=False), flush=True)
        by_id = {result["taskId"]: result for result in results}
        ordered = [by_id[task_id] for task_id in task_ids]
        summary = {
            "schemaVersion": 1,
            "harness": self.harness,
            "method": self.method,
            "split": split,
            "label": label,
            "candidateId": read_json(candidate / "manifest.json")["harnessId"],
            "candidateContentDigest": content_digest(candidate),
            "taskIds": task_ids,
            **summarize_results(ordered),
            "results": [
                {
                    "taskId": result["taskId"],
                    "complete": result.get("complete"),
                    "success": result.get("score", {}).get("success"),
                    "environmentSteps": result.get("score", {}).get("environmentSteps"),
                    "cachePath": str(self.evaluation_path(candidate, split, self.task_by_id[result["taskId"]])),
                }
                for result in ordered
            ],
            "completedAt": utc_now(),
        }
        write_json(summary_path, summary)
        return summary

    def supervision_records(self, selector):
        if selector == "self":
            summary = read_json(self.pipeline.pipeline_root / "self" / self.harness / "summary.json")
            records = []
            for item in summary.get("records") or []:
                source = read_json(item["source"])
                if result_success(source):
                    records.append(source)
            return records
        root = self.pipeline.pipeline_root / "teachers" / "gpt-5.5" / "selectors" / selector
        if selector == "stht-all-failure":
            root /= self.harness
        summary = read_json(root / "summary.json")
        records = []
        for task_id in summary.get("taskIds") or []:
            selected = self.pipeline.pipeline_root / "teachers" / "gpt-5.5" / "cache" / task_id / "selected.json"
            if selected.is_file():
                result = read_json(selected)
                if result_success(result):
                    records.append(result)
        if not records:
            raise RuntimeError("no evaluator-verified supervision records for {}".format(selector))
        return records

    def training_diagnosis(self, parent, parent_results, supervision, phase, output_dir, memory=None):
        parent_manifest = read_json(parent / "manifest.json")
        system = (
            "Diagnose a five-component coding-agent harness for ALFWorld and propose generalizable "
            "interventions. Use only the supplied evaluator-visible traces. Return one JSON object with "
            "schemaVersion=1, parentHarnessId, summary, preserveBehaviors, and componentAttribution. "
            "componentAttribution must be an array containing P,S,T,W,L exactly; every item has component, "
            "supported, confidence, evidenceTaskIds, eventIds, cause, intervention. Never encode task IDs, "
            "object names, layouts, or oracle action sequences into the harness."
        )
        evidence = []
        for result in parent_results:
            evidence.append({
                "kind": "actor",
                "taskId": result["taskId"],
                "taskType": result.get("taskType"),
                "score": result.get("score"),
                "trace": self.pipeline.compact_trace(result),
            })
        for result in supervision:
            evidence.append({
                "kind": "verified_supervision",
                "taskId": result["taskId"],
                "taskType": result.get("taskType"),
                "score": result.get("score"),
                "trace": self.pipeline.compact_trace(result),
            })
        user = json.dumps({
            "phase": phase,
            "parentHarnessId": parent_manifest["harnessId"],
            "rewardContract": "maximize success rate, then minimize environment steps without regressions",
            "optimizerMemory": memory or {},
            "evidence": evidence,
            "components": self.pipeline.component_snapshot(parent),
        }, ensure_ascii=False)

        def validate(value):
            if not isinstance(value, dict) or value.get("schemaVersion") != 1:
                raise ValueError("invalid training diagnosis schema")
            if value.get("parentHarnessId") != parent_manifest["harnessId"]:
                raise ValueError("training diagnosis parent mismatch")
            attributions = value.get("componentAttribution")
            if not isinstance(attributions, list):
                raise ValueError("missing componentAttribution")
            if {item.get("component") for item in attributions} != set(COMPONENT_FILES):
                raise ValueError("training diagnosis must cover P/S/T/W/L")

        return call_json_model(
            self.config["models"]["modifier"],
            system,
            user,
            output_dir,
            validator=validate,
            normalizer=normalize_diagnosis,
        )

    def choose_components(self, state, phase, count, iteration):
        components = list(COMPONENT_FILES)
        if phase == "skillgrad":
            stats = state["skillgrad"]
            components.sort(key=lambda component: (
                stats[component]["attempts"] > 0,
                -(stats[component]["gain"] / max(1, stats[component]["attempts"])),
                stats[component]["attempts"],
                component,
            ))
        else:
            offset = (iteration - 1) % len(components)
            components = components[offset:] + components[:offset]
        return [components[index % len(components)] for index in range(count)]

    def phase_supervision(self, selector, parent_results):
        if selector:
            return self.supervision_records(selector)
        failures = [result for result in parent_results if not result_success(result)]
        return failures or parent_results

    def run_iteration(self, state, phase, selector, iteration):
        parent = self.candidate(state["currentCandidateId"])
        development_tasks = self.deterministic_tasks(
            "patch_development",
            int(self.policy.get("developmentBatchSize") or 6),
            "{}\0{}\0{}\0development".format(self.harness, self.method, iteration),
        )
        parent_development = self.evaluate(
            parent, "patch_development", development_tasks,
            "phase-{:02d}-{}-iter-{:02d}-parent-development".format(
                state["phaseIndex"] + 1, phase, iteration
            ),
        )
        parent_results = [
            read_json(Path(item["cachePath"]) / "result.json")
            for item in parent_development["results"]
        ]
        supervision = self.phase_supervision(selector, parent_results)
        evidence_limit = int(self.policy.get("diagnosisEvidenceCount") or 6)
        supervision = sorted(
            supervision,
            key=lambda result: stable_hash("{}\0{}".format(iteration, result["taskId"])),
        )[:evidence_limit]
        iteration_root = self.root / "iterations" / "phase-{:02d}-{}".format(
            state["phaseIndex"] + 1, phase
        ) / "iteration-{:02d}".format(iteration)
        diagnosis = self.training_diagnosis(
            parent,
            parent_results,
            supervision,
            phase,
            iteration_root / "diagnosis",
            state.get("skillgrad") if phase == "skillgrad" else state.get("autosaddlerDag"),
        )
        candidate_count = self.candidates_per_iteration(phase)
        components = self.choose_components(state, phase, candidate_count, iteration)
        evidence_task = self.task_by_id[(supervision or parent_results)[0]["taskId"]]
        children = []
        for index, component in enumerate(components, 1):
            child_id = "{}-p{:02d}-i{:02d}-c{:02d}-{}-{}".format(
                self.method,
                state["phaseIndex"] + 1,
                iteration,
                index,
                component.lower(),
                content_digest(parent)[:8],
            )
            child, patch = self.pipeline.patch_candidate(
                self.harness,
                evidence_task,
                parent,
                component,
                diagnosis,
                iteration_root / "candidates" / child_id,
                candidate_root=self.candidate_root,
                child_id=child_id,
                status="training_candidate",
                notes="ALFWorld Table 10 {} {} candidate.".format(self.method, phase),
            )
            children.append((child, component, patch))

        selection_tasks = self.deterministic_tasks(
            "online_selection",
            int(self.policy.get("selectionTaskCount") or 10),
            "{}\0{}\0{}\0selection".format(self.harness, self.method, iteration),
        )
        parent_selection = self.evaluate(
            parent, "online_selection", selection_tasks,
            "phase-{:02d}-{}-iter-{:02d}-parent-selection".format(
                state["phaseIndex"] + 1, phase, iteration
            ),
        )
        evaluated = []
        for child, component, patch in children:
            child_summary = self.evaluate(
                child,
                "online_selection",
                selection_tasks,
                "phase-{:02d}-{}-iter-{:02d}-{}".format(
                    state["phaseIndex"] + 1,
                    phase,
                    iteration,
                    read_json(child / "manifest.json")["harnessId"],
                ),
            )
            evaluated.append({
                "candidateId": read_json(child / "manifest.json")["harnessId"],
                "component": component,
                "patchDecision": patch["decision"],
                "summary": child_summary,
            })
        best = max(evaluated, key=lambda item: reward_key(item["summary"]))
        accepted = reward_key(best["summary"]) > reward_key(parent_selection)
        accepted_id = best["candidateId"] if accepted else state["currentCandidateId"]
        decision = {
            "phase": phase,
            "selector": selector,
            "iteration": iteration,
            "parentCandidateId": state["currentCandidateId"],
            "parentSummary": parent_selection,
            "candidates": evaluated,
            "accepted": accepted,
            "acceptedCandidateId": accepted_id,
            "completedAt": utc_now(),
        }
        write_json(iteration_root / "acceptance.json", decision)
        if phase == "skillgrad":
            parent_reward = reward_key(parent_selection)[0]
            for item in evaluated:
                stats = state["skillgrad"][item["component"]]
                stats["attempts"] += 1
                stats["gain"] += reward_key(item["summary"])[0] - parent_reward
                if accepted and item["candidateId"] == accepted_id:
                    stats["accepted"] += 1
        if phase == "autosaddler":
            dag = state["autosaddlerDag"]
            dag["nodes"].setdefault(state["currentCandidateId"], {"status": "parent"})
            for item in evaluated:
                dag["nodes"][item["candidateId"]] = {
                    "component": item["component"],
                    "status": "accepted" if accepted and item["candidateId"] == accepted_id else "rejected",
                    "summary": item["summary"],
                }
                dag["edges"].append({
                    "parent": state["currentCandidateId"],
                    "child": item["candidateId"],
                    "phase": state["phaseIndex"] + 1,
                    "iteration": iteration,
                })
            write_json(self.root / "artifacts" / "autosaddler-dag.json", dag)
        state["currentCandidateId"] = accepted_id
        state["phaseIteration"] = iteration
        state["history"].append(decision)
        state["updatedAt"] = utc_now()
        write_json(self.checkpoint_path, state)

    def final_evaluation(self, state):
        candidate = self.candidate(state["currentCandidateId"])
        summaries = {}
        for split in ("internal_holdout", "final_valid_seen", "final_valid_unseen"):
            summaries[split] = self.evaluate(candidate, split, self.tasks[split], "final-" + split)
        return summaries

    def run(self):
        self.root.mkdir(parents=True, exist_ok=True)
        state = self.load_state()
        if state.get("status") == "complete":
            print(json.dumps(read_json(self.status_path), ensure_ascii=False, indent=2))
            return
        phases = METHOD_PHASES[self.method]
        while int(state["phaseIndex"]) < len(phases):
            phase, selector = phases[int(state["phaseIndex"])]
            for iteration in range(int(state.get("phaseIteration") or 0) + 1, self.iterations(phase) + 1):
                self.run_iteration(state, phase, selector, iteration)
            state["phaseIndex"] += 1
            state["phaseIteration"] = 0
            state["updatedAt"] = utc_now()
            write_json(self.checkpoint_path, state)
            if self.method == "stht-all-failure" and phase == "sft":
                candidate = self.candidate(state["currentCandidateId"])
                write_json(self.root / "checkpoints" / "stht_sft" / "manifest.json", {
                    "schemaVersion": 1,
                    "method": self.method,
                    "phase": "stht_sft",
                    "candidateId": state["currentCandidateId"],
                    "candidatePath": str(candidate),
                    "candidateContentDigest": content_digest(candidate),
                    "completedAt": utc_now(),
                })
        final = self.final_evaluation(state)
        state["status"] = "complete"
        state["updatedAt"] = utc_now()
        write_json(self.checkpoint_path, state)
        status = {
            "schemaVersion": 1,
            "complete": True,
            "harness": self.harness,
            "method": self.method,
            "candidateId": state["currentCandidateId"],
            "candidateContentDigest": content_digest(self.candidate(state["currentCandidateId"])),
            "sourceCheckpoint": state.get("sourceCheckpoint"),
            "sourceCandidateContentDigest": state.get("sourceCandidateContentDigest"),
            "finalEvaluation": final,
            "completedAt": utc_now(),
        }
        write_json(self.status_path, status)
        print(json.dumps(status, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Checkpointed ALFWorld Table 10 optimizer")
    parser.add_argument("command", choices=("run", "status"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--harness", choices=tuple(base.HARNESSES), required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    args = parser.parse_args()
    optimizer = Optimizer(args.config, args.harness, args.method)
    if args.command == "run":
        optimizer.run()
    elif optimizer.status_path.is_file():
        print(json.dumps(read_json(optimizer.status_path), ensure_ascii=False, indent=2))
    elif optimizer.checkpoint_path.is_file():
        print(json.dumps(read_json(optimizer.checkpoint_path), ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"status": "not_started"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
