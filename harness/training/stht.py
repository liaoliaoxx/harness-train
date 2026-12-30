import random
from pathlib import Path


STHT_SELECTORS = {"uniform", "success_targeted", "high_ned", "all_failure"}

def resolve_probe_summary_path(output_root, probe_source_root=None):
    source_root = Path(probe_source_root) if probe_source_root else Path(output_root)
    return source_root / "artifacts" / "stht" / "probe" / "summary.json"


def classify_candidate_group(candidate_scores):
    success_count = sum(int(bool(score.get("hardSuccess"))) for score in candidate_scores)
    candidate_count = len(candidate_scores)
    if candidate_count < 1:
        raise ValueError("STHT probe groups must contain at least one candidate")
    if success_count == 0:
        category = "all_failure"
    elif success_count == candidate_count:
        category = "all_success"
    else:
        category = "mixed_outcome"
    return {
        "candidateCount": candidate_count,
        "successCount": success_count,
        "marginalSuccessRate": success_count / float(candidate_count),
        "updateAvailable": success_count > 0,
        "category": category,
    }


def summarize_probe_records(records):
    category_counts = {
        "all_failure": 0,
        "mixed_outcome": 0,
        "all_success": 0,
    }
    total_candidates = 0
    total_successes = 0
    available_groups = 0
    for record in records:
        category_counts[record["category"]] += 1
        total_candidates += int(record["candidateCount"])
        total_successes += int(record["successCount"])
        available_groups += int(bool(record["updateAvailable"]))
    task_count = len(records)
    return {
        "taskCount": task_count,
        "candidateCount": total_candidates,
        "candidateSuccessCount": total_successes,
        "marginalCandidateSuccessRate": (
            total_successes / float(total_candidates) if total_candidates else None
        ),
        "updateAvailableTaskCount": available_groups,
        "updateAvailability": available_groups / float(task_count) if task_count else None,
        "categoryCounts": category_counts,
    }

def summarize_probe_candidate_budgets(records, budgets):
    summaries = {}
    for budget in sorted({int(value) for value in budgets}):
        budget_records = []
        for record in records:
            candidates = record.get("candidates", [])[:budget]
            if len(candidates) < budget:
                continue
            classification = classify_candidate_group(
                [candidate["score"] for candidate in candidates]
            )
            budget_records.append({
                "taskId": record["taskId"],
                **classification,
            })
        summaries[str(budget)] = {
            "requestedCandidateBudget": budget,
            **summarize_probe_records(budget_records),
        }
    return summaries


def select_teacher_tasks(probe_records, teacher_records, budget, selector, seed):
    if selector not in STHT_SELECTORS:
        raise ValueError("unknown STHT selector: {}".format(selector))
    budget = int(budget)
    if budget < 1:
        raise ValueError("teacher budget must be positive")

    probe_by_id = {record["taskId"]: record for record in probe_records}
    verified_ids = sorted(
        record["taskId"]
        for record in teacher_records
        if record.get("score", {}).get("hardSuccess") and record["taskId"] in probe_by_id
    )
    if not verified_ids:
        raise ValueError("STHT has no verifier-confirmed teacher trajectories")
    randomizer = random.Random(int(seed))

    if selector == "uniform":
        primary_ids = list(verified_ids)
        randomizer.shuffle(primary_ids)
    elif selector == "success_targeted":
        primary_ids = [
            task_id for task_id in verified_ids
            if probe_by_id[task_id].get("parentScore", {}).get("hardSuccess")
        ]
        randomizer.shuffle(primary_ids)
    elif selector == "high_ned":
        tie_breakers = {task_id: randomizer.random() for task_id in verified_ids}
        primary_ids = sorted(
            [task_id for task_id in verified_ids if probe_by_id[task_id].get("parentTeacherNed") is not None],
            key=lambda task_id: (
                -probe_by_id[task_id]["parentTeacherNed"],
                tie_breakers[task_id],
                task_id,
            ),
        )
    else:
        primary_ids = [
            task_id for task_id in verified_ids
            if probe_by_id[task_id]["category"] == "all_failure"
        ]
        randomizer.shuffle(primary_ids)

    selected_ids = primary_ids[:budget]
    fallback_ids = [task_id for task_id in verified_ids if task_id not in set(selected_ids)]
    randomizer.shuffle(fallback_ids)
    selected_ids.extend(fallback_ids[:max(0, min(budget, len(verified_ids)) - len(selected_ids))])

    primary_set = set(primary_ids)
    return {
        "selector": selector,
        "seed": int(seed),
        "requestedBudget": budget,
        "verifiedTeacherTaskCount": len(verified_ids),
        "primaryPoolCount": len(primary_ids),
        "selectedTaskCount": len(selected_ids),
        "fallbackCount": sum(task_id not in primary_set for task_id in selected_ids),
        "taskIds": selected_ids,
        "tasks": [
            {
                "taskId": task_id,
                "selectionSource": "primary" if task_id in primary_set else "fallback",
                "probeCategory": probe_by_id[task_id]["category"],
                "parentHardSuccess": probe_by_id[task_id].get("parentScore", {}).get("hardSuccess"),
                "parentTeacherNed": probe_by_id[task_id].get("parentTeacherNed"),
            }
            for task_id in selected_ids
        ],
    }


def select_initial_tasks(outcomes, selector, seed, cap=64, distances=None):
    if cap < 0 or any(s not in (0, 1) for s in outcomes.values()):
        raise ValueError("expected a nonnegative cap and binary H0 outcomes")
    failures = [x for x, s in outcomes.items() if not s]
    successes = [x for x, s in outcomes.items() if s]
    k = min(cap, len(failures))
    if selector == "self":
        return successes
    if selector == "all-task":
        return list(outcomes)
    if selector == "high-ned":
        if distances is None or set(distances) != set(outcomes):
            raise ValueError("High-NED requires a reference for every D1 task")
        chosen = set(sorted(outcomes, key=distances.get, reverse=True)[:k])
    else:
        pool = {"stht": failures, "uniform": list(outcomes),
                "success-targeted": successes}[selector]
        if len(pool) < k:
            raise ValueError("insufficient successes for count-matched selector")
        chosen = set(random.Random(seed).sample(pool, k))
    return [x for x in outcomes if x in chosen]
