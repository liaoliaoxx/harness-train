import random
from collections import Counter
from statistics import mean

from harness.semantic_actions import semantic_ned
from harness.training.stht import select_initial_tasks

METHODS = ("initial", "rl-only", "teacher-sft", "self", "uniform", "all-task",
           "stht", "success-targeted", "high-ned", "stage1", "skill-rl")


def partition(splits, expected, seed):
    ids = {name: list(map(str, splits[name])) for name in ("train", "validation", "test")}
    if list(map(len, ids.values())) != list(expected):
        raise ValueError(f"split sizes must equal train/validation/test {expected}")
    if len(set().union(*ids.values())) != sum(expected):
        raise ValueError("duplicate task ID within or across splits")
    ordered = sorted(ids["train"])
    random.Random(seed).shuffle(ordered)
    mid = (len(ordered) + 1) // 2
    return dict(ids, d1=ordered[:mid], d2=ordered[mid:])


def summarize_curve(curve, q):
    end = curve[-1]["rollouts"]
    area = sum((b["rollouts"]-a["rollouts"])*(a["reward"]+b["reward"])/2
               for a, b in zip(curve, curve[1:]))
    hit = next((p for p in curve if q is not None and p["reward"] >= q), None)
    return {"auc": area/end if end else None, "threshold": q,
            "thresholdReached": None if q is None else hit is not None,
            "tq": hit["rollouts"] if hit else None,
            "tokensThroughTq": hit["tokens"] if hit else None}


class OnlineTraining:
    def __init__(self, backend, protocol, splits, method, seed, threshold=None):
        if method not in METHODS:
            raise ValueError(f"unknown method {method}")
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0,1]")
        if min(protocol[k] for k in ("groupSize", "rounds", "sftCandidates", "teacherAttempts")) < 1:
            raise ValueError("positive training budgets required")
        self.backend, self.cfg, self.ids = backend, protocol, splits
        self.method, self.seed, self.q = method, seed, threshold
        self.h0 = backend.initial
        self.cost = Counter()
        self.selection = {}
        self.sft_log, self.rl_log = [], []

    def execute(self, h, x, path, role="actor"):
        result = self.backend.rollout(h, x, role, path)
        if result["success"] not in (0, 1) or not isinstance(result["calls"], list):
            raise ValueError(f"invalid rollout {path}")
        self.cost[role + "Rollouts"] += 1
        self.cost.update(result.get("cost", {}))
        return result

    def reference(self, x, path):
        for attempt in range(1, self.cfg["teacherAttempts"] + 1):
            trace = self.execute(self.h0, x, f"{path}/attempt-{attempt}", "teacher")
            if trace["success"]:
                return trace
        raise RuntimeError(f"no verified teacher trajectory for {x}, refusing to substitute another task")

    def evaluate(self, h, split, label, targets=None):
        rows = {}
        for i, x in enumerate(self.ids[split]):
            trace = self.execute(h, x, f"{split}/{label}/{i}")
            rows[x] = {"success": trace["success"]}
            if "accuracy" in trace:
                rows[x]["accuracy"] = trace["accuracy"]
            if targets is not None:
                rows[x]["ned"] = semantic_ned(trace["calls"], targets[x]["calls"])
        self.backend.save(f"{split}/{label}/scores.json", rows)
        return {"reward": mean(r["success"] for r in rows.values()),
                "ned": mean(r["ned"] for r in rows.values()) if targets is not None else None}

    def targets(self):
        if self.method == "teacher-sft":
            tasks = self.ids["train"]
            pairs = self.cfg.get("trainingPairs", [(x, x) for x in tasks])
            sources = dict(pairs)
            if (len(sources) != len(pairs) or set(sources) != set(sources.values())
                    or not set(sources).issubset(tasks)):
                raise ValueError("Pairing requires a permutation of unique training IDs")
            self.selection = {"taskIds": list(sources), "sourceIds": sources,
                              "selector": "paired" if "trainingPairs" in self.cfg else "full-train"}
            self.backend.save("selection.json", self.selection)
            refs = {x: self.reference(x, f"supervision/{i}") for i, x in enumerate(sources)}
            return {x: refs[source] for x, source in sources.items()}

        d1 = self.ids["d1"]
        initial = {x: self.execute(self.h0, x, f"screen/{i}") for i, x in enumerate(d1)}
        status = {x: r["success"] for x, r in initial.items()}
        selector = "stht" if self.method in ("stage1", "skill-rl") else self.method
        refs, distances = {}, None
        if selector == "high-ned":
            refs = {x: self.reference(x, f"supervision/{i}") for i, x in enumerate(d1)}
            distances = {x: semantic_ned(initial[x]["calls"], refs[x]["calls"]) for x in d1}
        tasks = select_initial_tasks(status, selector, self.seed, self.cfg["cap"], distances)
        self.selection = dict(selector=selector, parentSuccess=status,
                              failureCount=sum(not s for s in status.values()),
                              matchedBudget=min(self.cfg["cap"], sum(not s for s in status.values())),
                              taskIds=tasks, selectedCount=len(tasks))
        self.backend.save("selection.json", self.selection)
        if selector == "self":
            return {x: initial[x] for x in tasks}
        if refs:
            return {x: refs[x] for x in tasks}
        return {x: self.reference(x, f"supervision/{i}") for i, x in enumerate(tasks)}

    def candidates(self, stage, parent, task, round_id, count, previous, target, history):
        prefix = f"{stage}/{round_id:03d}"
        pending = []
        for j in range(count):
            slot = f"{stage}-{round_id:03d}-{j+1:02d}"
            scope = "S" if stage == "sft" or self.method == "skill-rl" else "PSTWL"
            child, cost = self.backend.propose(parent, task, slot, scope, previous,
                                               target, history, self.seed)
            self.cost.update(cost)
            pending.append((slot, child))
        for slot, child in pending:
            trace = self.execute(child, task, f"{prefix}/{slot}")
            yield child, trace

    def supervise(self):
        targets = self.targets()
        h = self.h0
        standalone = self.method == "teacher-sft"
        if standalone:
            val_refs = {x: self.reference(x, f"validation-references/{i}")
                        for i, x in enumerate(self.ids["validation"])}
            initial = self.evaluate(h, "validation", "sft-000", val_refs)
            best_key = (initial["ned"], -initial["reward"])
            best_h = h
        for i, (x, ref) in enumerate(targets.items(), 1):
            before = self.execute(h, x, f"sft/{i:03d}/parent")
            loss = semantic_ned(before["calls"], ref["calls"])
            trials = self.candidates("sft", h, x, i, self.cfg["sftCandidates"],
                                     before, ref, self.sft_log)
            scores = [(child, semantic_ned(trace["calls"], ref["calls"]))
                      for child, trace in trials]
            winner, value = min(scores, key=lambda pair: pair[1])
            item = dict(task=x, parent=h, parentNed=loss, candidates=scores)
            if value < loss:
                h = winner
            item["retained"] = h
            if standalone:
                val = self.evaluate(h, "validation", f"sft-{i:03d}", val_refs)
                key = (val["ned"], -val["reward"])
                if val["reward"] >= initial["reward"] and key < best_key:
                    best_h, best_key = h, key
                self.backend.save(f"validation/sft-{i:03d}/metrics.json", val)
            self.sft_log.append(item)
            self.backend.save("sft-history.json", self.sft_log)
        return best_h if standalone else h

    def optimize(self, h):
        tasks = self.ids["train"] if self.method == "rl-only" else self.ids["d2"]
        rng = random.Random(self.seed)
        group = self.cfg["groupSize"]
        curve = []
        history = []
        for i in range(self.cfg["rounds"] + 1):
            if i:
                x = rng.choice(tasks)
                before = self.execute(h, x, f"rl/{i:03d}/parent")
                trials = list(self.candidates("rl", h, x, i, group, before, None, history))
                rewards = [t["success"] for _, t in trials]
                index = max(range(group), key=rewards.__getitem__)
                accepted = rewards[index] > before["success"]
                parent = h
                if accepted:
                    h = trials[index][0]
                item = dict(round=i, task=x, parent=parent, parentReward=before["success"],
                            candidates=[child for child, _ in trials], rewards=rewards,
                            available=bool(max(rewards)), accepted=accepted, retained=h)
                self.rl_log.append(item)
                history.append(dict(item, executions=[dict(calls=t["calls"], success=t["success"])
                                                        for _, t in trials]))
                self.backend.save("rl-history.json", self.rl_log)
            val = self.evaluate(h, "validation", f"rl-{i:03d}")
            curve.append(dict(round=i, rollouts=i*group, checkpoint=h,
                              reward=val["reward"], tokens=dict(self.cost)))
            self.backend.save("curve.json", curve)
        best = max(curve, key=lambda p: (p["reward"], p["round"]))
        stats = summarize_curve(curve, self.q)
        stats.update(bestRound=best["round"], candidateRollouts=curve[-1]["rollouts"],
                     successfulRoundRate=mean(row["available"] for row in self.rl_log),
                     acceptedRoundRate=mean(row["accepted"] for row in self.rl_log),
                     firstUpdate=next((r["round"]*group for r in self.rl_log if r["accepted"]), None))
        return best["checkpoint"], stats

    def run(self):
        self.backend.save("splits.json", self.ids)
        h = self.h0
        if self.method not in ("initial", "rl-only"):
            h = self.supervise()
        summary = dict(method=self.method, seed=self.seed, selection=self.selection,
                       startCheckpoint=h, supervisedSteps=len(self.sft_log))
        if self.method not in ("initial", "teacher-sft", "stage1"):
            h, metrics = self.optimize(h)
            summary.update(metrics)
        summary.update(checkpoint=h, trainingUsage=dict(self.cost))
        self.backend.save("checkpoint.json", summary)
        test = self.evaluate(h, "test", "final")
        summary.update(testSuccess=test["reward"], testCount=len(self.ids["test"]))
        self.backend.save("summary.json", summary)
        return summary
