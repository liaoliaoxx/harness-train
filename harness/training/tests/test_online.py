import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harness.semantic_actions import semantic_ned
from harness.training.online import OnlineTraining, partition, summarize_curve
from harness.training.online_runtime import (CONFIG, OnlineBackend, calls_from_events, dump, load,
                                            frozen_splits, models, pi_config)
from harness.training.stht import select_initial_tasks
from scripts.run_online import aggregate, describe

CFG = load(CONFIG / "online.json")


class MemoryBackend:
    initial = "h0"

    def __init__(self):
        self.events = []
        self.outputs = {}

    def save(self, name, data):
        self.outputs[name] = data

    def rollout(self, h, task, role, path):
        self.events.append((h, task, role, path))
        success = role == "teacher" or task == "pass" or h.startswith("rl-")
        calls = ["inspect", "write"] if role == "teacher" or h != "h0" else ["write"]
        return dict(success=int(success), calls=calls, cost={role+"Tokens": 1})

    def propose(self, parent, task, slot, scope, previous, target, history, seed):
        if slot.startswith("sft"):
            assert scope == "S" and target["success"]
        else:
            assert target is None and scope == "PSTWL"
            assert all(h["task"] in ("r1", "r2") for h in history)
        return slot, {"modifierTokens": 1}


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.ids = dict(d1=["fail", "pass"], d2=["r1", "r2"],
                        train=["fail", "pass", "r1", "r2"], validation=["val"], test=["test"])

    def test_frozen_splits(self):
        for bench in ("spreadsheetbench", "docvqa", "alfworld"):
            ids, _ = frozen_splits(CFG, bench)
            self.assertEqual(len(ids["d1"]), 54 if bench == "docvqa" else 30)
            self.assertFalse(set(ids["d1"]) & set(ids["d2"]))
        with self.assertRaises(ValueError):
            partition(dict(train=["x"], validation=["x"], test=["y"]), [1, 1, 1], 42)
        self.assertEqual(len(CFG["settings"]), 8)
        self.assertEqual(describe(CFG, "sheet-codex")["candidateRollouts"], 256)

    def test_selection(self):
        status = {"p": 1, "f": 0, "g": 0}
        self.assertEqual(select_initial_tasks(status, "stht", 3), ["f", "g"])
        self.assertEqual(len(select_initial_tasks(status, "uniform", 3)), 2)
        self.assertEqual(len(select_initial_tasks(status, "stht", 3, 1)), 1)
        self.assertEqual(select_initial_tasks(status, "self", 3), ["p"])
        with self.assertRaises(ValueError):
            select_initial_tasks(status, "success-targeted", 3)
        self.assertEqual(select_initial_tasks({"p": 1}, "stht", 3), [])

    def test_online_budget_selection_and_boundaries(self):
        backend = MemoryBackend()
        summary = OnlineTraining(backend, CFG, self.ids, "stht", 7, .5).run()
        self.assertEqual(summary["selection"]["taskIds"], ["fail"])
        self.assertEqual(summary["startCheckpoint"], "sft-001-01")  # zero reward, lower NED
        self.assertEqual(summary["checkpoint"], "rl-001-01")
        self.assertEqual(summary["bestRound"], 32)  # latest tie
        self.assertEqual(summary["tq"], 8)
        self.assertEqual(summary["acceptedRoundRate"], 1/32)
        self.assertEqual(summary["successfulRoundRate"], 1)
        self.assertEqual(summary["trainingUsage"]["actorRollouts"], 2+2+33+32*9)
        self.assertEqual([x for h, x, r, p in backend.events if r == "teacher"], ["fail"])
        self.assertEqual([x for h, x, r, p in backend.events if p.startswith("screen/")],
                         self.ids["d1"])
        self.assertEqual([x for h, x, r, p in backend.events if x == "test"], ["test"])
        self.assertEqual(backend.events[-1][1], "test")
        children = [x for h, x, r, p in backend.events if p.startswith("rl/") and "parent" not in p]
        self.assertEqual(len(children), 256)
        self.assertLessEqual(set(children), set(self.ids["d2"]))
        matched = MemoryBackend()
        OnlineTraining(matched, CFG, self.ids, "uniform", 7).run()
        self.assertEqual([row["task"] for row in matched.outputs["rl-history.json"]],
                         [row["task"] for row in backend.outputs["rl-history.json"]])

    def test_teacher_failure_is_not_replaced(self):
        backend = MemoryBackend()
        with patch.object(backend, "rollout", return_value={"success": 0, "calls": []}) as execute:
            with self.assertRaisesRegex(RuntimeError, "no verified"):
                OnlineTraining(backend, CFG, self.ids, "stht", 0).run()
            self.assertEqual(execute.call_count, 2+CFG["teacherAttempts"])

    def test_no_failures_still_runs_rl(self):
        backend = MemoryBackend()
        self.ids["d1"] = ["pass"]
        result = OnlineTraining(backend, CFG, self.ids, "stht", 0).run()
        self.assertEqual(result["supervisedSteps"], 0)
        self.assertEqual(result["candidateRollouts"], 256)
        self.assertNotIn("teacherRollouts", result["trainingUsage"])

    def test_standalone_sft_validation_and_final_test(self):
        backend = MemoryBackend()
        result = OnlineTraining(backend, CFG, self.ids, "teacher-sft", 1).run()
        self.assertEqual(result["supervisedSteps"], 4)
        self.assertEqual(result["checkpoint"], "sft-001-01")
        self.assertNotIn("tq", result)

    def test_auc_and_threshold(self):
        curve = [dict(rollouts=8*i, reward=r, tokens={}) for i, r in enumerate([.2, .6, .2])]
        self.assertAlmostEqual(summarize_curve(curve, .5)["auc"], .4)
        self.assertEqual(summarize_curve(curve, .2)["tq"], 0)
        self.assertIsNone(summarize_curve(curve, .7)["tq"])
        self.assertFalse(summarize_curve(curve, .7)["thresholdReached"])
        self.assertIsNone(summarize_curve(curve, None)["thresholdReached"])

    def test_distances_and_tool_call_metadata(self):
        self.assertEqual(semantic_ned([], []), 0)
        self.assertEqual(semantic_ned(["a", "a"], ["a"]), .5)
        self.assertEqual(semantic_ned([{"action": "read", "confidence": .8}],
                                      [{"action": "read", "confidence": .5}]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            path.write_text("\n".join(json.dumps(dict(type="tool_execution_start", toolName="read",
                                                      args={"path": tmp+"/a"}, id=i)) for i in range(2)))
            a, b = calls_from_events(path, tmp)
            self.assertEqual(a, b)
            self.assertNotIn(tmp, a)

    def test_standard_deviation_and_sem(self):
        with tempfile.TemporaryDirectory() as tmp:
            for seed in range(3):
                out = Path(tmp) / str(seed) / "stht"
                dump(out / "summary.json", dict(seed=seed, method="stht", testSuccess=seed/2,
                                                testCount=2, trainingUsage={}))
                dump(out / "test/final/scores.json", {str(i): {"success": int(i < seed)} for i in range(2)})
            result = aggregate(Path(tmp), [0, 1, 2], "stht")
            self.assertEqual(result["sampleSdPP"], 50)
            self.assertAlmostEqual(result["semPP"], 50/math.sqrt(3))

    def test_transfer_and_patch_materialization(self):
        providers = pi_config(models(CFG, "transfer"))["providers"]
        self.assertEqual(len(providers["qwen-local"]["models"]), 2)
        with tempfile.TemporaryDirectory() as tmp:
            ids, tasks = frozen_splits(CFG, "alfworld")
            backend = OnlineBackend(Path(tmp)/"stht", "alfworld", "pi",
                                   models(CFG, "primary"), ids, tasks, CFG)
            def issue(stage, system, user, directory, validate):
                event = json.loads(user)
                file = next(f for f in event["files"] if f["path"].endswith("SKILL.md"))
                proposal = dict(schemaVersion=1, parentHarnessId=event["parentHarnessId"],
                                decision="patch", targetComponent="S", operations=[
                                    dict(op="write", path=file["path"], expectedSha256=file["sha256"],
                                         content=file["content"]+"\nCheck before acting.\n")])
                validate(proposal)
                return proposal
            with patch.object(backend.editor, "call_modifier", side_effect=issue):
                child, _ = backend.propose(backend.initial, ids["d1"][0], "sft-001-01", "S",
                                           {}, {"success": 1}, [], 0)
                self.assertEqual(load(backend.candidates/child/"manifest.json")["parentId"], backend.initial)
                self.assertTrue((backend.candidates/child/"proposal.json").exists())

    def test_sheet_files_verifier_shared_screen_and_resume(self):
        from types import SimpleNamespace
        from openpyxl import Workbook
        from harness.training import online_runtime as runtime
        from harness.training.runners.spreadsheetbench import SpreadsheetExperiment
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            data = base/"data"
            data.mkdir()
            sheet = Workbook()
            sheet.active["A1"] = 1
            sheet.save(data/"source.xlsx")
            dump(data/"cases.json", {"fixture": {"privatePayload": {
                "goldenWorkbookPath": "source.xlsx", "answerPosition": "A1"}}})
            for split, names in {"train": ["a", "b"], "validation": ["v"], "test": ["t"]}.items():
                (data/(split+".jsonl")).write_text("\n".join(json.dumps(dict(
                    id=x, evaluatorHandle="fixture", instruction="Save the input",
                    assets=[{"sourcePath": "source.xlsx"}])) for x in names))
            actual = load(CONFIG/"spreadsheetbench-v3.json")
            actual.update(dataset=dict(publicRoot=str(data), assetRoot=str(data),
                                       evaluatorRoot=str(data), evaluatorCases=str(data/"cases.json")))
            actual["splitProtocol"].update(patchDevelopmentCount=2, onlineSelectionCount=1,
                                           internalHoldoutCount=0, selectionFoldCount=1)
            cfg = dict(CFG, rounds=1, groupSize=1)
            ids = dict(train=["a", "b"], validation=["v"], test=["t"], d1=["a"], d2=["b"])
            def mock_config(path):
                if path.name == "spreadsheetbench-v3.json":
                    return actual
                return load(path)
            def process(argv, cwd, stdout, **kwargs):
                wd = Path(cwd)
                correct = "gpt-5.5" in argv or "sft-001-01" in str(argv) or "rl-001-01" in str(argv)
                if correct:
                    shutil.copy2(wd/"workbook.xlsx", wd/"output.xlsx")
                event = dict(type="tool_execution_start", toolName="write" if correct else "read",
                             args={"path": "workbook.xlsx"})
                stdout.write(json.dumps(event)+"\n")
                return SimpleNamespace(returncode=0)
            def response(url, json, **kwargs):
                import json as codec
                payload = codec.loads(json["messages"][1]["content"])
                file = next(f for f in payload["files"] if f["path"].endswith("SKILL.md"))
                edit = dict(schemaVersion=1, parentHarnessId=payload["parentHarnessId"],
                            decision="patch", targetComponent="S", operations=[
                                dict(op="write", path=file["path"], expectedSha256=file["sha256"],
                                     content=file["content"]+"\nVerify the saved workbook.\n")])
                value = {"choices": [{"message": {"content": codec.dumps(edit)}}],
                         "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
                return SimpleNamespace(status_code=200, text=codec.dumps(value), json=lambda: value,
                                       raise_for_status=lambda: None)
            with patch.object(runtime, "load", side_effect=mock_config), \
                    patch.object(SpreadsheetExperiment, "ensure_runtime"), \
                    patch("subprocess.run", side_effect=process) as proc, \
                    patch("requests.post", side_effect=response) as api, \
                    patch.dict(os.environ, {"OPENAI_API_KEY": "fixture", "HARNESS_TEACHER_MODEL": "gpt-5.5"}):
                def train(method):
                    backend = OnlineBackend(base/method, "spreadsheetbench", "pi",
                                           models(cfg, "primary"), ids, {}, cfg)
                    return OnlineTraining(backend, cfg, ids, method, 0).run()
                first = train("stht")
                self.assertEqual(first["testSuccess"], 1)
                self.assertEqual(first["trainingUsage"]["modifierTokens"], 30)
                self.assertEqual(first["startCheckpoint"], "sft-001-01")
                n = proc.call_count
                self.assertEqual(train("stht"), first)
                self.assertEqual(proc.call_count, n)
                self.assertEqual(api.call_count, 2)
                train("uniform")
                self.assertEqual(proc.call_count, 2*n-1)


class DiagnosticTest(unittest.TestCase):
    def test_derangement_and_scale(self):
        from harness.training.diagnostics import pairing_configs
        ids = [str(i) for i in range(60)]
        strata = {x: dict(family=int(x)%2, difficulty=int(x)%3) for x in ids}
        configs = pairing_configs(CFG, ids, strata, 123)
        self.assertEqual(configs["paired-8"]["trainingPairs"], configs["paired-16"]["trainingPairs"][:8])
        for x, y in configs["shuffled"]["trainingPairs"]:
            self.assertNotEqual(x, y)
            self.assertEqual(strata[x], strata[y])

    def test_replay(self):
        from harness.training.diagnostics import replay
        a = dict(success=1, cost=.8, length=.8, calls=8, steps=8, verification=1)
        b = dict(success=1, cost=.2, length=.2, calls=2, steps=2, verification=0)
        result = replay([{"parent": dict(a, success=0), "candidates": [a, b]}], .5)
        self.assertEqual(result["cost"]["calls"], 2)
        self.assertEqual(result["verify"]["calls"], 8)

    def test_crossfit_and_scan(self):
        from harness.training.diagnostics import crossfit, scan
        def curve(end):
            return [{"rollouts": t, "scores": dict.fromkeys("abcd", score)}
                    for t, score in [(0, .5), (256, end)]]
        result = crossfit(curve(1), {"a": curve(.5), "b": curve(1)}, 42)
        for row in result["folds"]:
            self.assertFalse(set(row["fitIds"]) & set(row["evalIds"]))
            self.assertEqual(row["matched"], "a")
        self.assertAlmostEqual(result["meanAucDelta"], .25)
        result = scan([dict(parentReward=1, rewards=[1, 0], accepted=False),
                       dict(parentReward=0, rewards=[0, 0], accepted=False)])
        self.assertEqual(result["availability"], .5)
        self.assertEqual(result["repairRate"], 0)
