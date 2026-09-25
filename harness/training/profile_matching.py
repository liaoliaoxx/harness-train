import math


def task_score_map(summary):
    return {
        str(item["taskId"]): float(item["accuracy"])
        for item in summary.get("taskScores") or []
    }


def profile_distance(target_summary, candidate_summary):
    target = task_score_map(target_summary)
    candidate = task_score_map(candidate_summary)
    if set(target) != set(candidate):
        missing = sorted(set(target) - set(candidate))
        extra = sorted(set(candidate) - set(target))
        raise ValueError(
            "profile task IDs differ (missing={}, extra={})".format(missing, extra)
        )
    task_ids = sorted(target)
    gaps = [abs(candidate[task_id] - target[task_id]) for task_id in task_ids]
    squared = [(candidate[task_id] - target[task_id]) ** 2 for task_id in task_ids]
    hard_disagreements = sum(
        int((candidate[task_id] >= 0.5) != (target[task_id] >= 0.5))
        for task_id in task_ids
    )
    return {
        "taskCount": len(task_ids),
        "targetMeanAccuracy": float(target_summary["meanAccuracy"]),
        "candidateMeanAccuracy": float(candidate_summary["meanAccuracy"]),
        "meanAccuracyGap": abs(
            float(candidate_summary["meanAccuracy"])
            - float(target_summary["meanAccuracy"])
        ),
        "profileGap": sum(gaps) / float(len(gaps)) if gaps else 0.0,
        "profileRmse": math.sqrt(sum(squared) / float(len(squared))) if squared else 0.0,
        "hardSuccessDisagreementRate": (
            hard_disagreements / float(len(task_ids)) if task_ids else 0.0
        ),
    }


def select_profile_match(target_summary, candidates, max_mean_gap, max_profile_gap):
    ranked = []
    for candidate in candidates:
        distance = profile_distance(target_summary, candidate["summary"])
        eligible = (
            distance["meanAccuracyGap"] <= float(max_mean_gap)
            and distance["profileGap"] <= float(max_profile_gap)
        )
        ranked.append({**candidate, **distance, "eligible": eligible})
    ranked.sort(key=lambda item: (
        not item["eligible"],
        item["meanAccuracyGap"],
        item["profileGap"],
        item["profileRmse"],
        int(item.get("iteration", 0)),
    ))
    return {
        "selected": ranked[0] if ranked and ranked[0]["eligible"] else None,
        "rankedCandidates": ranked,
    }
