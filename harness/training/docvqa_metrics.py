import re


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for index, left_item in enumerate(left, 1):
        current = [index]
        for right_index, right_item in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[right_index] + 1,
                previous[right_index - 1] + (0 if left_item == right_item else 1),
            ))
        previous = current
    return previous[-1]


def normalize_answer(value):
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def anls_score(prediction, gold_answers, threshold=0.5):
    pred = normalize_answer(prediction)
    golds = [normalize_answer(item) for item in (gold_answers or []) if str(item or "").strip()]
    if not golds:
        return 0.0
    scores = []
    for gold in golds:
        denominator = max(len(pred), len(gold), 1)
        similarity = 1.0 - (edit_distance(pred, gold) / float(denominator))
        scores.append(similarity if similarity >= float(threshold) else 0.0)
    return max(scores)


def extract_prediction(workspace, final_text=""):
    workspace = workspace
    for name in ("answer.txt", "answer.json"):
        path = workspace / name
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8", errors="replace").strip()
            except FileNotFoundError:
                continue
            if name.endswith(".json"):
                import json
                try:
                    payload = json.loads(text)
                except ValueError:
                    return text
                if isinstance(payload, dict):
                    for key in ("answer", "prediction", "text"):
                        if payload.get(key):
                            return str(payload[key]).strip()
                if isinstance(payload, str):
                    return payload.strip()
            if text:
                return text
    return str(final_text or "").strip()


def evaluate_docvqa_answer(prediction, gold_answers, threshold=0.5):
    accuracy = anls_score(prediction, gold_answers, threshold=threshold)
    return {
        "hardSuccess": int(accuracy > 0.0),
        "accuracy": accuracy,
        "matchCount": int(accuracy > 0.0),
        "totalCount": 1,
        "prediction": prediction,
        "metric": "anls",
        "threshold": float(threshold),
        "mismatches": [] if accuracy > 0.0 else [{
            "expected": gold_answers,
            "actual": prediction or "",
        }],
    }
