import random


def deterministic_partition(tasks, development_count, selection_count, holdout_count, seed):
    expected = int(development_count) + int(selection_count) + int(holdout_count)
    if len(tasks) != expected:
        raise ValueError("partition counts require {} tasks, got {}".format(expected, len(tasks)))
    task_ids = [str(task["id"]) for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("task ids must be unique")

    ordered = sorted(tasks, key=lambda task: str(task["id"]))
    random.Random(int(seed)).shuffle(ordered)
    development_end = int(development_count)
    selection_end = development_end + int(selection_count)
    return {
        "development": ordered[:development_end],
        "selection": ordered[development_end:selection_end],
        "holdout": ordered[selection_end:],
    }


def build_selection_folds(tasks, fold_count, seed):
    count = int(fold_count)
    if count < 1:
        raise ValueError("fold_count must be positive")
    if len(tasks) < count or len(tasks) % count:
        raise ValueError("selection task count must be divisible by fold_count")

    ordered = sorted(tasks, key=lambda task: str(task["id"]))
    random.Random(int(seed)).shuffle(ordered)
    fold_size = len(ordered) // count
    return [ordered[index * fold_size:(index + 1) * fold_size] for index in range(count)]


def fold_for_iteration(folds, iteration):
    if not folds:
        raise ValueError("selection folds are required")
    index = (int(iteration) - 1) % len(folds)
    return "fold-{:02d}".format(index + 1), folds[index]


def shortlist_candidates(candidates, objective, direction, limit):
    eligible = [
        candidate
        for candidate in candidates
        if candidate.get("decision") == "patch"
        and candidate.get("developmentSummary", {}).get(objective) is not None
    ]
    if direction == "maximize":
        eligible.sort(key=lambda item: (-item["developmentSummary"][objective], item["candidateId"]))
    elif direction == "minimize":
        eligible.sort(key=lambda item: (item["developmentSummary"][objective], item["candidateId"]))
    else:
        raise ValueError("unknown ranking direction: {}".format(direction))
    return eligible[:int(limit)]
