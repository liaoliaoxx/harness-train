"""Trace metrics. Keep repeated actions and ignore extraction provenance."""
from collections import Counter
import json


def make_action(family, action, target, arguments, source, confidence):
    return dict(family=family, action=action, target=target, arguments=arguments,
                source=source, confidence=confidence)


def _symbol(event):
    if not isinstance(event, dict):
        return event
    return json.dumps([event.get(k) for k in ("family", "action", "target", "arguments")],
                      sort_keys=True, ensure_ascii=False)


def semantic_distance_report(student, teacher):
    a, b = [list(map(_symbol, seq)) for seq in (student, teacher)]
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j-1] + (x != y)))
        previous = current
    distance = previous[-1]
    return dict(editDistance=distance, ned=distance / max(1, len(a)),
                studentLength=len(student), teacherLength=len(teacher))


def semantic_ned(student, teacher):
    return semantic_distance_report(student, teacher)["ned"]


def key_action_prf(student, teacher, key_actions, include_target=True):
    def counts(actions):
        return Counter((x["action"], json.dumps(x.get("target"), sort_keys=True)
                        if include_target else None)
                       for x in actions if x["action"] in key_actions)
    actual, target = counts(student), counts(teacher)
    hits = sum((actual & target).values())
    p, r = hits / max(1, sum(actual.values())), hits / max(1, sum(target.values()))
    return dict(eligible=bool(target), precision=p, recall=r,
                f1=2*p*r/(p+r) if hits else 0.0)
