import json
import math
from pathlib import Path


def estimate_text_tokens(text):
    return int(math.ceil(len(str(text or "")) / 4.0))


def estimate_message_tokens(message):
    content = message.get("content") or []
    if isinstance(content, str):
        return estimate_text_tokens(content)
    characters = 0
    for block in content:
        if not isinstance(block, dict):
            characters += len(str(block))
        elif block.get("type") == "text":
            characters += len(block.get("text") or "")
        elif block.get("type") == "thinking":
            characters += len(block.get("thinking") or "")
        elif block.get("type") == "toolCall":
            characters += len(block.get("name") or "")
            characters += len(json.dumps(block.get("arguments") or {}, ensure_ascii=False, sort_keys=True))
        else:
            characters += len(json.dumps(block, ensure_ascii=False, sort_keys=True))
    return int(math.ceil(characters / 4.0))


def recover_usage(events_path, system_prompt_path=None):
    events_path = Path(events_path)
    system_tokens = 0
    if system_prompt_path and Path(system_prompt_path).exists():
        system_tokens = estimate_text_tokens(Path(system_prompt_path).read_text(encoding="utf-8", errors="replace"))

    messages = []
    totals = {
        "input": 0,
        "output": 0,
        "cacheRead": 0,
        "cacheWrite": 0,
        "cost": 0.0,
        "reported": False,
        "estimated": False,
        "reportedCalls": 0,
        "estimatedCalls": 0,
        "costAvailable": False,
        "method": "provider_reported_or_observable_chars_div_4",
    }
    if not events_path.exists():
        return totals

    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except Exception:
            continue
        if event.get("type") != "message_end":
            continue
        message = event.get("message") or {}
        if message.get("role") == "assistant":
            usage = message.get("usage") or {}
            has_reported_tokens = any(usage.get(key) for key in ("input", "output", "cacheRead", "cacheWrite"))
            if has_reported_tokens:
                for key in ("input", "output", "cacheRead", "cacheWrite"):
                    totals[key] += int(usage.get(key) or 0)
                totals["reported"] = True
                totals["reportedCalls"] += 1
                cost = usage.get("cost") or {}
                if isinstance(cost, dict) and float(cost.get("total") or 0.0) > 0:
                    totals["cost"] += float(cost["total"])
                    totals["costAvailable"] = True
            else:
                totals["input"] += system_tokens + sum(estimate_message_tokens(item) for item in messages)
                totals["output"] += estimate_message_tokens(message)
                totals["estimated"] = True
                totals["estimatedCalls"] += 1
        messages.append(message)
    return totals
