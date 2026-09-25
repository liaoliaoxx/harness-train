#!/usr/bin/env python3

import argparse
import fcntl
import shutil
import signal
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.spreadsheet_sft_rl.run_experiment import (  # noqa: E402
    Experiment as SpreadsheetExperimentV1,
    parse_events,
    read_json,
    sha256_file,
    utc_now,
    write_json,
)
from harness.semantic_actions import pi_trace_actions  # noqa: E402
from harness.semantic_actions import key_action_prf  # noqa: E402
from harness.training.docvqa_metrics import evaluate_docvqa_answer, extract_prediction  # noqa: E402
from harness.training.lifecycle import LaunchRecorder, reconcile_stale_launches  # noqa: E402
from harness.training.profile_matching import select_profile_match  # noqa: E402
from harness.training.runners.spreadsheetbench import (  # noqa: E402
    RL_REWARD_POLICIES,
    SFT_SUPERVISION_CONDITIONS,
    SpreadsheetExperiment,
    retained_candidate_timeline,
)
from harness.training.search import build_selection_folds  # noqa: E402
from harness.training.usage import recover_usage  # noqa: E402


DEFAULT_CONFIG = PROJECT_ROOT / "harness" / "training" / "configs" / "docvqa-v1.json"
OCR_HELPER = PROJECT_ROOT / "harness" / "runtime" / "docvqa_ocr_helper.py"


class DocVQAExperiment(SpreadsheetExperiment):
    def __init__(self, config_path):
        SpreadsheetExperimentV1.__init__(self, config_path)
        self.configure_runtime_harness()
        self.restore_existing_partition()
        self.teacher_policy = self.config.get("teacherPolicy", {
            "attempts": int(self.training["teacherAttempts"]),
            "requireEvaluatorVerifiedPositive": True,
            "failureAwareDiagnostics": False,
            "fallbackTeacher": None,
        })
        self.reward_policy = self.config.get("rewardPolicy", {
            "rl": "success_first_lexicographic",
            "sft": "mean_ned",
            "sftSuccessNonRegression": True,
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
                "unknown SFT supervision condition: {}".format(self.sft_supervision["condition"])
            )
        configured_node = self.config.get("runtime", {}).get("nodePath")
        if configured_node:
            self.node = Path(configured_node)
        protocol = self.config["splitProtocol"]
        if not protocol.get("useLockedSkillOptSplits", True):
            raise ValueError("DocVQA must use the locked SkillOpt/BHE-X 107/53/374 splits")
        expected = {
            "train": int(protocol["patchDevelopmentCount"]),
            "validation": int(protocol["onlineSelectionCount"]),
            "test": 374,
        }
        for split, count in expected.items():
            if len(self.tasks[split]) != count:
                raise ValueError("DocVQA {} has {} tasks, expected {}".format(split, len(self.tasks[split]), count))
        self.tasks["holdout"] = []
        self.unusedNonTestIds = []
        train_ids = {task["id"] for task in self.tasks["train"]}
        val_ids = {task["id"] for task in self.tasks["validation"]}
        test_ids = {task["id"] for task in self.tasks["test"]}
        if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
            raise ValueError("DocVQA locked splits overlap")
        self.selection_folds = build_selection_folds(
            self.tasks["validation"],
            protocol["selectionFoldCount"],
            protocol["selectionFoldSeed"],
        )

    def restore_existing_partition(self):
        partition_path = self.output_root / "configs" / "task-partition.json"
        if not partition_path.is_file():
            return
        partition = read_json(partition_path)
        tasks_by_id = {
            task["id"]: task
            for split in ("train", "validation", "holdout", "test")
            for task in self.tasks.get(split, [])
        }
        expected_ids = {
            task_id
            for key in ("patchDevelopment", "onlineSelection", "internalHoldout", "finalTest")
            for task_id in partition.get(key, [])
        }
        missing_ids = sorted(expected_ids - set(tasks_by_id))
        if missing_ids:
            raise RuntimeError(
                "existing DocVQA task partition references unavailable tasks: {}".format(
                    ", ".join(missing_ids[:10])
                )
            )
        self.tasks["train"] = [tasks_by_id[task_id] for task_id in partition["patchDevelopment"]]
        self.tasks["validation"] = [tasks_by_id[task_id] for task_id in partition["onlineSelection"]]
        self.tasks["holdout"] = [tasks_by_id[task_id] for task_id in partition["internalHoldout"]]
        self.tasks["test"] = [tasks_by_id[task_id] for task_id in partition["finalTest"]]

    def summarize_results(self, results, teacher_results=None):
        summary = super().summarize_results(results, teacher_results)
        if teacher_results is None:
            return summary
        policy = self.config.get("keyActionPolicy", {})
        key_actions = policy.get("actions") or [
            "INSPECT_DOCUMENT",
            "PREPROCESS_DOCUMENT",
            "OCR_DOCUMENT",
            "LOCATE_REGION",
            "READ_REGION",
            "VERIFY_ANSWER",
            "ANSWER",
        ]
        teacher_by_id = {item["taskId"]: item for item in teacher_results}
        task_metrics = []
        for result in sorted(results, key=lambda item: item["taskId"]):
            teacher = teacher_by_id.get(result["taskId"])
            if not teacher or not teacher.get("score", {}).get("hardSuccess"):
                continue
            metrics = key_action_prf(
                result.get("trace", {}).get("semanticActions") or [],
                teacher.get("trace", {}).get("semanticActions") or [],
                key_actions,
                include_target=bool(policy.get("includeTarget", True)),
            )
            if metrics["eligible"]:
                task_metrics.append({"taskId": result["taskId"], **metrics})
        summary.update({
            "keyActionVersion": "teacher-derived-multiset-f1-v1",
            "keyActions": key_actions,
            "keyActionTaskCount": len(task_metrics),
            "keyActionPrecision": (
                sum(item["precision"] for item in task_metrics) / len(task_metrics)
                if task_metrics else None
            ),
            "keyActionRecall": (
                sum(item["recall"] for item in task_metrics) / len(task_metrics)
                if task_metrics else None
            ),
            "keyActionF1": (
                sum(item["f1"] for item in task_metrics) / len(task_metrics)
                if task_metrics else None
            ),
            "taskKeyActionScores": task_metrics,
        })
        return summary

    def _external_state(self, source_root, source_method):
        source_root = Path(source_root)
        state_path = source_root / "checkpoints" / (source_method + ".json")
        if not state_path.is_file():
            raise RuntimeError("missing dependency checkpoint: {}".format(state_path))
        state = read_json(state_path)
        if state.get("status") != "trained":
            raise RuntimeError(
                "dependency is not trained: {} (status={})".format(
                    state_path, state.get("status")
                )
            )
        return source_root, state

    def _evaluate_external_candidate(self, label, source_root, source_method, candidate_id):
        candidate = source_root / "runs" / source_method / "candidates" / candidate_id
        if not candidate.is_dir():
            raise RuntimeError("missing dependency candidate: {}".format(candidate))
        output_root = self.output_root / "runs" / "profile-matching" / label / candidate_id
        results = self.run_evaluation_task_set(self.tasks["validation"], candidate, output_root)
        summary = self.summarize_results(results)
        summary["candidateId"] = candidate_id
        write_json(output_root / "summary.json", summary)
        return summary

    def evaluate_profile_matches(self):
        policy = self.config.get("profileMatching")
        if not policy:
            raise RuntimeError("profileMatching config is required")
        pool = policy["noSftPool"]
        pool_root, pool_state = self._external_state(pool["sourceRoot"], pool["sourceMethod"])
        pool_candidates = []
        seen = set()
        for point in retained_candidate_timeline(pool_state):
            candidate_id = point["candidateId"]
            if candidate_id in seen:
                continue
            seen.add(candidate_id)
            summary = self._evaluate_external_candidate(
                "no-sft-pool", pool_root, pool["sourceMethod"], candidate_id
            )
            pool_candidates.append({
                "sourceRoot": str(pool_root),
                "sourceMethod": pool["sourceMethod"],
                "candidateId": candidate_id,
                "iteration": point["iteration"],
                "summary": summary,
            })

        matches = {}
        for target in policy["targets"]:
            target_root, target_state = self._external_state(
                target["sourceRoot"], target["sourceMethod"]
            )
            target_id = target_state["currentCandidateId"]
            target_summary = self._evaluate_external_candidate(
                "target-{}".format(target["name"]),
                target_root,
                target["sourceMethod"],
                target_id,
            )
            selection = select_profile_match(
                target_summary,
                pool_candidates,
                policy.get("maxMeanAccuracyGap", 0.05),
                policy.get("maxProfileGap", 0.20),
            )
            matches[target["name"]] = {
                "target": {
                    "sourceRoot": str(target_root),
                    "sourceMethod": target["sourceMethod"],
                    "candidateId": target_id,
                    "summary": target_summary,
                },
                **selection,
            }
        report = {
            "schemaVersion": 1,
            "completedAt": utc_now(),
            "metric": "mean absolute per-task ANLS gap",
            "maxMeanAccuracyGap": float(policy.get("maxMeanAccuracyGap", 0.05)),
            "maxProfileGap": float(policy.get("maxProfileGap", 0.20)),
            "pool": {
                "sourceRoot": str(pool_root),
                "sourceMethod": pool["sourceMethod"],
                "candidateCount": len(pool_candidates),
            },
            "matches": matches,
        }
        write_json(self.output_root / "artifacts" / "profile-matches.json", report)
        self.event("profile_matching_completed", matches={
            name: value.get("selected") for name, value in matches.items()
        })
        return report

    def evaluate_rl_learning_curve(self, method=None):
        if method is None:
            configured = self.config.get("learningCurvePolicy", {}).get("method")
            methods = self.config.get("evaluationPolicy", {}).get("methods") or []
            method = configured or next(
                (value for value in methods if value.endswith("rl_full") or value == "rl_full"),
                "rl_full",
            )
        state_path = self.output_root / "checkpoints" / (method + ".json")
        if not state_path.is_file():
            raise RuntimeError("missing RL checkpoint: {}".format(state_path))
        state = read_json(state_path)
        if state.get("status") != "trained":
            raise RuntimeError(
                "cannot evaluate RL learning curve before training completes (status={})".format(
                    state.get("status")
                )
            )
        points = []
        summaries = {}
        cumulative_rollouts = 0
        previous_iteration = 0
        for point in retained_candidate_timeline(state):
            candidate_id = point["candidateId"]
            iteration = int(point["iteration"])
            for completed_iteration in range(previous_iteration + 1, iteration + 1):
                iteration_root = self.output_root / "runs" / method / "iterations" / "{:02d}".format(completed_iteration)
                cumulative_rollouts += sum(1 for _ in iteration_root.rglob("result.json"))
            previous_iteration = iteration
            if candidate_id not in summaries:
                candidate = self.candidate_root(method) / candidate_id
                output_root = self.output_root / "runs" / method / "validation-curve" / candidate_id
                results = self.run_evaluation_task_set(self.tasks["validation"], candidate, output_root)
                summaries[candidate_id] = self.summarize_results(results)
            points.append({
                **point,
                "rolloutsThroughIteration": cumulative_rollouts,
                "validation": summaries[candidate_id],
            })
        metric = self.config.get("learningCurvePolicy", {}).get("metric", "hardSuccessRate")
        threshold = float(self.config.get("learningCurvePolicy", {}).get("thresholdQ", 0.5))
        auc = 0.0
        threshold_rollouts = None
        for index, point in enumerate(points):
            reward = float(point["validation"][metric])
            if threshold_rollouts is None and reward >= threshold:
                threshold_rollouts = point["rolloutsThroughIteration"]
            if index:
                previous = points[index - 1]
                previous_reward = float(previous["validation"][metric])
                delta = point["rolloutsThroughIteration"] - previous["rolloutsThroughIteration"]
                auc += delta * (previous_reward + reward) / 2.0
        total_rollouts = points[-1]["rolloutsThroughIteration"] if points else 0
        summary = {
            "schemaVersion": 1,
            "method": method,
            "metric": metric,
            "thresholdQ": threshold,
            "rewardAuc": auc,
            "normalizedRewardAuc": auc / total_rollouts if total_rollouts else None,
            "thresholdRollouts": threshold_rollouts,
            "points": points,
        }
        write_json(self.output_root / "runs" / method / "reward-learning-curve-summary.json", summary)
        return summary

    def summarize_profile_matched(self):
        policy = self.config.get("profileMatching") or {}
        match_path = self.output_root / "artifacts" / "profile-matches.json"
        if not match_path.is_file():
            raise RuntimeError("run profile-match first: {}".format(match_path))
        matches = read_json(match_path)["matches"]
        rows = []
        for comparison in policy.get("comparisons") or []:
            match = matches[comparison["target"]]
            selected = match.get("selected")
            if not selected:
                raise RuntimeError(
                    "no eligible profile match for {}".format(comparison["target"])
                )
            for kind, root, method in (
                ("no_sft_match", self.output_root, comparison["matchedMethod"]),
                (
                    "sft",
                    Path(comparison["sftRlRoot"]),
                    comparison["sftRlMethod"],
                ),
            ):
                curve_path = root / "runs" / method / "reward-learning-curve-summary.json"
                if not curve_path.is_file():
                    raise RuntimeError("missing reward learning curve: {}".format(curve_path))
                curve = read_json(curve_path)
                rows.append({
                    "target": comparison["target"],
                    "kind": kind,
                    "method": method,
                    "sourceRoot": str(root),
                    "validationStart": curve["points"][0]["validation"][curve["metric"]],
                    "profileGap": selected["profileGap"] if kind == "no_sft_match" else 0.0,
                    "meanAccuracyGap": selected["meanAccuracyGap"] if kind == "no_sft_match" else 0.0,
                    "rewardAuc": curve["rewardAuc"],
                    "normalizedRewardAuc": curve["normalizedRewardAuc"],
                    "thresholdQ": curve["thresholdQ"],
                    "thresholdRollouts": curve["thresholdRollouts"],
                })
        report = {
            "schemaVersion": 1,
            "completedAt": utc_now(),
            "rows": rows,
            "reuse": {
                "selfSftRl": "Table 10 Self-SFT to Full-RL",
                "uniformSftRl": "Table 10 Uniform SFT to Full-RL",
                "noSftPool": "Table 10 Full-RL retained checkpoints",
            },
        }
        write_json(self.output_root / "artifacts" / "profile-matched-summary.json", report)
        return report

    def training_batches(self):
        iteration_count = int(self.training["iterations"])
        tasks = list(self.tasks["train"])
        expected = int(self.training["batchSize"]) * iteration_count
        if len(tasks) == expected:
            return super().training_batches()
        base, extra = divmod(len(tasks), iteration_count)
        if base < 1:
            raise ValueError(
                "DocVQA train size {} is smaller than iteration count {}".format(
                    len(tasks), iteration_count
                )
            )
        batches = []
        index = 0
        for iteration in range(iteration_count):
            size = base + (1 if iteration < extra else 0)
            batches.append(tasks[index:index + size])
            index += size
        return batches

    def partition_manifest(self):
        manifest = super().partition_manifest()
        manifest["unusedNonTestIds"] = list(self.unusedNonTestIds)
        manifest["benchmark"] = "DocVQA"
        manifest["notes"] = (
            "Locked SkillOpt/BHE-X DocVQA Classic splits: train 107, validation 53, test 374. "
            "No extra internal holdout. Official gold OCR is not staged into the workspace."
        )
        return manifest

    def task_case(self, task):
        case = self.evaluator_cases[task["evaluatorHandle"]]
        private = case["privatePayload"]
        return {
            "answers": list(private.get("answers") or []),
            "threshold": float(private.get("threshold", 0.5)),
            "nativeMetric": case.get("nativeMetric") or "anls",
        }

    def actor_prompt(self, task):
        return """Complete DocVQA task {task_id}.

Instruction:
{instruction}

Files in the current workspace:
- document.png: the document page image
- ocr_helper.py: optional OCR helper

Required deliverable:
- Write the final short answer to answer.txt in the current workspace.
- The answer should be the document text requested by the question, not a sentence explaining it.

Environment contract:
- The student model cannot see images natively.
- Do not use dataset gold OCR or evaluator-private text; only the page image is in the workspace.
- Inspect document.png with python and PIL; do not `read` the PNG as text.
- Run `python ocr_helper.py document.png` to OCR the page yourself, then extract the short answer from that text.
- If the helper prints ocr_engine unavailable, still inspect image size/mode and produce a best-effort answer.txt.
- Keep all reads and writes inside this task workspace.
- Do not access evaluator-private answers.
""".format(task_id=task["id"], instruction=task["instruction"])

    def stage_workspace(self, task, workspace):
        workspace.mkdir(parents=True, exist_ok=True)
        asset = (task.get("assets") or [None])[0]
        if not asset:
            raise ValueError("DocVQA task {} has no image asset".format(task["id"]))
        relative = str(asset["sourcePath"]).replace("../assets/", "")
        source = PROJECT_ROOT / self.dataset["assetRoot"] / relative
        if not source.is_file():
            raise FileNotFoundError("missing DocVQA image: {}".format(source))
        target_name = asset.get("targetPath") or "document.png"
        shutil.copy2(source, workspace / target_name)
        if OCR_HELPER.is_file():
            shutil.copy2(OCR_HELPER, workspace / "ocr_helper.py")
        return workspace / target_name

    def run_rollout(self, task, candidate, model_role, output_dir, attempt=1):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        lock_path = output_dir / ".rollout.lock"
        with lock_path.open("a", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            result_path = output_dir / "result.json"
            if result_path.is_file():
                return read_json(result_path)
            return self._run_rollout_unlocked(task, candidate, model_role, output_dir, attempt)

    def _run_rollout_unlocked(self, task, candidate, model_role, output_dir, attempt=1):
        runtime_error = self.candidate_runtime_error(candidate)
        output_dir = Path(output_dir)
        result_path = output_dir / "result.json"
        if runtime_error:
            if result_path.exists():
                return read_json(result_path)
            output_dir.mkdir(parents=True, exist_ok=True)
            result = {
                "schemaVersion": 1,
                "taskId": task["id"],
                "role": model_role,
                "candidateId": read_json(Path(candidate) / "manifest.json")["harnessId"],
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
                    "events": [],
                    "finalText": "",
                    "tokens": [],
                    "semanticActions": [],
                    "semanticActionVersion": "semantic-actions-v1",
                    "usage": {
                        "input": 0,
                        "output": 0,
                        "cost": 0.0,
                        "reported": False,
                        "estimated": False,
                        "costAvailable": False,
                        "source": "missing",
                    },
                },
            }
            write_json(result_path, result)
            return result

        if self.runtime_harness == "codex":
            return self.run_codex_docvqa_rollout(
                task, candidate, model_role, output_dir, attempt
            )

        if result_path.exists():
            return read_json(result_path)

        self.ensure_runtime()
        output_dir.mkdir(parents=True, exist_ok=True)
        workspace = output_dir / "workspace"
        if workspace.exists():
            shutil.rmtree(str(workspace))
        image_path = self.stage_workspace(task, workspace)
        prompt = self.actor_prompt(task)
        system_prompt = __import__(
            "experiments.spreadsheet_sft_rl.run_experiment",
            fromlist=["render_prompt"],
        ).render_prompt("common/actor-system.md", {
            "BENCHMARK_NAME": "DocVQA",
            "WORKSPACE_POLICY": "the current task workspace only",
        })
        runtime = self.candidate_runtime(candidate, output_dir, task, system_prompt, prompt)
        prompt = runtime["prompt"]
        system_prompt = runtime["appendSystemPrompt"]
        (output_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        (output_dir / "system-prompt.txt").write_text(system_prompt + "\n", encoding="utf-8")
        write_json(output_dir / "candidate-runtime.json", {
            key: value for key, value in runtime["configs"].items()
        })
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
            "argv": command[:command.index("--append-system-prompt")] + [
                "--append-system-prompt", "<stored in system-prompt.txt>", "<stored in prompt.txt>"
            ],
            "cwd": str(workspace),
            "modelRole": model_role,
            "attempt": attempt,
        })
        import os
        from urllib.parse import urlparse
        import subprocess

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
        trace["semanticActions"] = pi_trace_actions(events_path, "docvqa")
        trace["semanticActionVersion"] = "semantic-actions-v1"
        usage = recover_usage(events_path, output_dir / "system-prompt.txt")
        trace["usage"] = usage
        case = self.task_case(task)
        prediction = extract_prediction(workspace, trace.get("finalText") or "")
        score = evaluate_docvqa_answer(prediction, case["answers"], case["threshold"])
        answer_path = workspace / "answer.txt"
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
            "inputSha256": sha256_file(image_path) if image_path.is_file() else None,
            "outputSha256": sha256_file(answer_path) if answer_path.is_file() else None,
            "score": score,
            "trace": trace,
        }
        write_json(output_dir / "usage-recovery.json", usage)
        write_json(result_path, result)
        self.event(
            "rollout_completed",
            taskId=task["id"],
            role=model_role,
            path=str(output_dir),
            score=score["accuracy"],
        )
        return result


    def run_codex_docvqa_rollout(self, task, candidate, model_role, output_dir, attempt=1):
        from harness.runtime.codex_adapter import run_candidate as run_codex_candidate
        from harness.training.runners.spreadsheetbench import CODEX_CLI, responses_proxy

        result_path = output_dir / "result.json"
        if result_path.is_file():
            return read_json(result_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        workspace = output_dir / "workspace"
        if workspace.exists():
            shutil.rmtree(str(workspace))
        image_path = self.stage_workspace(task, workspace)
        prompt = self.actor_prompt(task)
        system_prompt = __import__(
            "experiments.spreadsheet_sft_rl.run_experiment",
            fromlist=["render_prompt"],
        ).render_prompt("common/actor-system.md", {
            "BENCHMARK_NAME": "DocVQA",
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
        answer_path = workspace / "answer.txt"
        prediction = extract_prediction(workspace)
        case = self.task_case(task)
        score = evaluate_docvqa_answer(prediction, case["answers"], case["threshold"])
        result = {
            "schemaVersion": 1, "taskId": task["id"], "role": model_role,
            "candidateId": read_json(candidate / "manifest.json")["harnessId"],
            "attempt": attempt, "startedAt": started, "completedAt": utc_now(),
            "elapsedSeconds": execution.get("elapsedSeconds"),
            "returnCode": execution.get("returnCode"),
            "error": None if execution.get("status") == "completed" else execution.get("status"),
            "inputSha256": sha256_file(image_path),
            "outputSha256": sha256_file(answer_path) if answer_path.is_file() else None,
            "score": score, "trace": self.codex_trace(output_dir, "docvqa"),
        }
        write_json(result_path, result)
        self.event("rollout_completed", taskId=task["id"], role=model_role, path=str(output_dir), score=score["accuracy"])
        return result
    def _ocr_preflight(self, task):
        import subprocess
        workspace = self.output_root / "runs" / "shared" / "engineering-smoke" / "ocr-preflight"
        if workspace.exists():
            shutil.rmtree(str(workspace))
        self.stage_workspace(task, workspace)
        helper = workspace / "ocr_helper.py"
        image = workspace / "document.png"
        completed = subprocess.run(
            [sys.executable, str(helper), str(image)],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=180,
        )
        stdout = completed.stdout or ""
        engine = "unavailable"
        for line in stdout.splitlines():
            if line.startswith("ocr_engine "):
                engine = line.split(" ", 1)[1].strip()
                break
        body_lines = []
        seen_engine = False
        for line in stdout.splitlines():
            if line.startswith("ocr_engine "):
                seen_engine = True
                continue
            if seen_engine:
                body_lines.append(line)
        text = "\n".join(body_lines).strip()
        case = self.task_case(task)
        golds = [str(item).lower() for item in case["answers"]]
        tokens = set()
        for gold in golds:
            tokens.update(part for part in gold.replace(".", " ").split() if len(part) >= 4)
        haystack = text.lower()
        matched_tokens = sorted(token for token in tokens if token in haystack)
        return {
            "returnCode": completed.returncode,
            "engine": engine,
            "charCount": len(text),
            "preview": text[:800],
            "goldTokenHits": matched_tokens,
            "stderrTail": (completed.stderr or "")[-400:],
        }

    def smoke(self):
        state = self.initialize_arm("sft_only")
        candidate = self.candidate_root("sft_only") / state["currentCandidateId"]
        smoke_count = int(self.config.get("diagnostics", {}).get("smokeTaskCount", 1))
        tasks = self.tasks["train"][:smoke_count]
        ocr_preflight = self._ocr_preflight(tasks[0]) if tasks else {}
        smoke_dir = self.output_root / "runs" / "shared" / "engineering-smoke" / "initial"
        results = self.run_task_set(
            tasks,
            candidate,
            "actor",
            smoke_dir,
        )
        summary = self.summarize_results(results)
        first = results[0] if results else {}
        first_accuracy = float((first.get("score") or {}).get("accuracy") or 0.0)
        gates = {
            "taskCountComplete": summary["count"] == len(tasks),
            "workspacePolicyErrorsZero": summary.get("workspacePolicyErrorCount", 0) == 0,
            "tokenAccountingComplete": summary.get("usageSources", {}).get("missing", 1) == 0,
            "tokenTotalsNonzero": (
                (summary.get("totalInputTokens") or 0) > 0
                and (summary.get("totalOutputTokens") or 0) > 0
            ),
            "documentCopied": bool(first.get("inputSha256")),
            "anlsScored": first.get("score", {}).get("metric") == "anls",
            "ocrEngineAvailable": ocr_preflight.get("engine") in ("easyocr", "rapidocr"),
            "ocrTextNonempty": int(ocr_preflight.get("charCount") or 0) >= 20,
            "ocrNotSystematicallyBlind": (
                first_accuracy > 0.0 or len(ocr_preflight.get("goldTokenHits") or []) >= 1
            ),
        }
        report = {
            "schemaVersion": 1,
            "completedAt": utc_now(),
            "benchmark": "DocVQA",
            "candidateId": state["currentCandidateId"],
            "taskIds": [task["id"] for task in tasks],
            "summary": summary,
            "firstScore": first.get("score"),
            "ocrPreflight": ocr_preflight,
            "gates": gates,
            "passed": all(gates.values()),
        }
        write_json(self.output_root / "artifacts" / "engineering-smoke.json", report)
        self.write_usage_ledger()
        self.event("engineering_smoke_completed", passed=report["passed"], gates=gates)
        if not report["passed"]:
            raise RuntimeError("DocVQA Initial smoke gates failed: {}".format(gates))
        print(json_dumps(report))

    def evaluate_internal_holdout(self):
        if not self.tasks.get("holdout"):
            report = {
                "schemaVersion": 1,
                "skipped": True,
                "reason": "DocVQA locked SkillOpt/BHE-X splits have no internal holdout",
            }
            write_json(self.output_root / "artifacts" / "internal-holdout-comparison.json", report)
            self.event("internal_holdout_skipped", reason=report["reason"])
            return
        super().evaluate_internal_holdout()


def json_dumps(value):
    import json
    return json.dumps(value, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "prepare",
            "collect-teachers",
            "collect-self-traces",
            "baseline",
            "train-sft",
            "train-rl",
            "train-rl-full",
            "train-skillgrad",
            "train-autosaddler",
            "evaluate-final",
            "evaluate-validation-ned",
            "evaluate-sft-learning-curve",
            "evaluate-rl-learning-curve",
            "evaluate-autosaddler-learning-curve",
            "profile-match",
            "train-profile-self-rl",
            "train-profile-uniform-rl",
            "evaluate-profile-self-rl-curve",
            "evaluate-profile-uniform-rl-curve",
            "summarize-profile-matched",
            "status",
            "smoke",
            "stht-probe",
            "stht-select",
            "train-stht-sft",
            "train-stht-rl",
            "run-stht",
            "run-stht-downstream",
        ],
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    experiment = DocVQAExperiment(args.config)
    commands = {
        "prepare": experiment.prepare,
        "collect-teachers": experiment.collect_teachers,
        "collect-self-traces": experiment.collect_self_traces,
        "baseline": experiment.baseline,
        "train-sft": experiment.train_sft,
        "train-rl": experiment.train_rl,
        "train-rl-full": experiment.train_rl_full,
        "train-skillgrad": experiment.train_skillgrad,
        "train-autosaddler": experiment.train_autosaddler,
        "evaluate-final": experiment.evaluate_final,
        "evaluate-validation-ned": experiment.evaluate_validation_ned,
        "evaluate-sft-learning-curve": experiment.evaluate_sft_learning_curve,
        "evaluate-rl-learning-curve": experiment.evaluate_rl_learning_curve,
        "evaluate-autosaddler-learning-curve": lambda: experiment.evaluate_rl_learning_curve(
            method="autosaddler"
        ),
        "profile-match": experiment.evaluate_profile_matches,
        "train-profile-self-rl": lambda: experiment.train_rl(
            method="profile_self_rl_full", mode="full"
        ),
        "train-profile-uniform-rl": lambda: experiment.train_rl(
            method="profile_uniform_rl_full", mode="full"
        ),
        "evaluate-profile-self-rl-curve": lambda: experiment.evaluate_rl_learning_curve(
            method="profile_self_rl_full"
        ),
        "evaluate-profile-uniform-rl-curve": lambda: experiment.evaluate_rl_learning_curve(
            method="profile_uniform_rl_full"
        ),
        "summarize-profile-matched": experiment.summarize_profile_matched,
        "status": experiment.status,
        "smoke": experiment.smoke,
        "stht-probe": experiment.run_stht_probe,
        "stht-select": experiment.select_stht_supervision,
        "train-stht-sft": experiment.train_stht_sft,
        "train-stht-rl": experiment.train_stht_rl,
        "run-stht": experiment.run_stht,
        "run-stht-downstream": experiment.run_stht_downstream,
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

    for signal_name in ("SIGTERM", "SIGINT", "SIGHUP"):
        if hasattr(signal, signal_name):
            signal_value = getattr(signal, signal_name)
            previous_handlers[signal_value] = signal.getsignal(signal_value)
            signal.signal(signal_value, terminate)
    try:
        commands[args.command]()
        recorder.finish()
    except Exception as error:
        recorder.finish(error)
        raise
    finally:
        for signal_value, handler in previous_handlers.items():
            signal.signal(signal_value, handler)


if __name__ == "__main__":
    main()
