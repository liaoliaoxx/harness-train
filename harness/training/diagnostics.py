from collections import defaultdict
import random
from statistics import mean

from harness.training.online import summarize_curve


def pairing(train_ids, strata, seed):
    if set(strata) != set(train_ids):
        raise ValueError("provide exactly the training IDs and their strata")
    groups = defaultdict(list)
    for x in sorted(train_ids):
        groups[strata[x]["family"], strata[x]["difficulty"]].append(x)
    rng = random.Random(seed)
    result = {}
    for key, group in groups.items():
        if len(group) < 2:
            raise ValueError(f"cannot derange a singleton stratum {key}")
        rng.shuffle(group)
        result.update(zip(group, group[1:] + group[:1]))
    return result


def pairing_configs(cfg, train_ids, strata, seed):
    from copy import deepcopy
    base = deepcopy(cfg)
    base["models"]["primary"]["teacher"] = base["models"]["transfer"]["teacher"]
    order = sorted(train_ids)
    random.Random(seed).shuffle(order)
    sizes = sorted({n for n in (0, 8, 16, 32, 48, len(order)) if n <= len(order)})
    configs = {f"paired-{n}": dict(base, trainingPairs=[[x, x] for x in order[:n]]) for n in sizes}
    shuffled = pairing(train_ids, strata, seed)
    configs["shuffled"] = dict(base, trainingPairs=[[x, shuffled[x]] for x in order])
    return configs


def rewards(row, weight):
    s, c, length, v = (row[k] for k in ("success", "cost", "length", "verification"))
    if s not in (0, 1) or not all(0 <= x <= 1 for x in (weight, c, length, v)):
        raise ValueError("binary success and normalized metrics in [0,1] are required")
    return {"success": s, "cost": s*(1-weight*c), "step": s*(1-weight*length),
            "verify": s*((1-weight)+weight*v)}


def replay(pools, weight):
    if not pools:
        raise ValueError("empty pool list")
    selections = defaultdict(list)
    for pool in pools:
        parent, candidates = pool["parent"], pool["candidates"]
        if not candidates:
            raise ValueError("empty candidate group")
        rows = [parent] + candidates
        scores = [rewards(r, weight) for r in rows]
        for objective in scores[0]:
            index = max(range(len(rows)), key=lambda i: scores[i][objective])
            selections[objective].append(rows[index])
    return {objective: {k: mean(row[k] for row in winners)
                        for k in ("success", "calls", "steps", "verification")}
            for objective, winners in selections.items()}


def crossfit(teacher, warmups, seed, epsilon=.02):
    if not teacher or not warmups or not 0 <= epsilon <= 1:
        raise ValueError("missing validation curves or invalid matching tolerance")
    ids = sorted(teacher[0]["scores"])
    if len(ids) < 2 or len(ids) % 2:
        raise ValueError("use two equal validation folds")
    grid = [r["rollouts"] for r in teacher]
    if len(grid) < 2 or grid[0] != 0 or grid != sorted(set(grid)):
        raise ValueError("require an increasing rollout grid starting at zero")
    for trajectory in [teacher, *warmups.values()]:
        if [r["rollouts"] for r in trajectory] != grid:
            raise ValueError("different validation grids")
        for point in trajectory:
            if sorted(point["scores"]) != ids or not all(0 <= v <= 1 for v in point["scores"].values()):
                raise ValueError("inconsistent validation task IDs or rewards")
    random.Random(seed).shuffle(ids)
    folds = [ids[:len(ids)//2], ids[len(ids)//2:]]
    def average(point, keys):
        return mean(point["scores"][k] for k in keys)
    def area(trajectory, keys):
        return summarize_curve([dict(rollouts=p["rollouts"], reward=average(p, keys))
                                for p in trajectory], None)["auc"]
    rows = []
    for fit, held in (folds, folds[::-1]):
        possible = []
        for name, trajectory in warmups.items():
            start = trajectory[0]
            gap = abs(average(start, fit) - average(teacher[0], fit))
            if gap <= epsilon:
                profile = mean(abs(start["scores"][x]-teacher[0]["scores"][x]) for x in fit)
                possible.append((profile, gap, name))
        if not possible:
            raise ValueError("no eligible warm-up on one of the matching folds")
        profile, gap, name = min(possible)
        a, b = area(teacher, held), area(warmups[name], held)
        rows.append(dict(matched=name, fitIds=fit, evalIds=held, fitMeanGap=gap,
                         fitProfileGap=profile, teacherAuc=a, matchedAuc=b, delta=a-b))
    return {"folds": rows, "meanAucDelta": mean(row["delta"] for row in rows)}


def scan(history):
    if not history:
        raise ValueError("empty RL history")
    m = len(history[0]["rewards"])
    if not m or any(len(row["rewards"]) != m for row in history):
        raise ValueError("candidate group sizes differ")
    failed = [row for row in history if not row["parentReward"]]
    return dict(groupSize=m, rounds=len(history),
                passingRounds=sum(any(row["rewards"]) for row in history),
                availability=mean(bool(max(row["rewards"])) for row in history),
                failedParents=len(failed),
                repairRate=mean(bool(max(row["rewards"])) for row in failed) if failed else None,
                firstUpdateRollouts=next((i*m for i, r in enumerate(history, 1) if r["accepted"]), None))
