import json
import re
from pathlib import Path

from .core import make_action



def _event_lines(path):
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def _final_text(event):
    message = event.get("message") or {}
    if message.get("role") != "assistant":
        return ""
    return "\n".join(
        item.get("text", "")
        for item in message.get("content") or []
        if item.get("type") == "text"
    ).strip()


def _append_unique(actions, action):
    signature = (action["family"], action["action"], action.get("target"), json.dumps(action.get("arguments"), sort_keys=True))
    if actions:
        previous = actions[-1]
        previous_signature = (
            previous["family"], previous["action"], previous.get("target"),
            json.dumps(previous.get("arguments"), sort_keys=True),
        )
        if signature == previous_signature:
            return
    actions.append(action)


def _spreadsheet_bash_actions(command):
    patterns = [
        (r"load_workbook\s*\([^)]*(?:output\.xlsx)[^)]*\)", "VERIFY", "VERIFY_WORKBOOK", "output_workbook", 0.95),
        (r"load_workbook\s*\((?![^)]*output\.xlsx)", "OBSERVE", "LOAD_WORKBOOK", "input_workbook", 0.95),
        (r"iter_rows|max_row|max_column|calculate_dimension|sheetnames|\.dimensions", "OBSERVE", "INSPECT_WORKBOOK", "workbook_structure", 0.85),
        (r"\.value\s*=|\[[^\]]+\]\s*=|\.cell\s*\([^)]*\bvalue\s*=|\.append\s*\(|insert_rows|delete_rows|insert_cols|delete_cols", "ACT", "WRITE_CELLS", "workbook_cells", 0.85),
        (r"\.value\s*=\s*['\"]?=|\.cell\s*\([^)]*\bvalue\s*=\s*['\"]?=", "ACT", "SET_FORMULA", "workbook_formula", 0.90),
        (r"number_format|Font\s*\(|Alignment\s*\(|PatternFill\s*\(|Border\s*\(", "ACT", "FORMAT_CELLS", "workbook_style", 0.90),
        (r"\.save\s*\(", "SAVE", "SAVE_WORKBOOK", "output_workbook", 1.0),
        (r"\bassert\b|Verification passed|verify", "VERIFY", "VERIFY_WORKBOOK", "output_workbook", 0.80),
    ]
    matches = []
    for pattern, family, action, target, confidence in patterns:
        for match in re.finditer(pattern, command, flags=re.IGNORECASE | re.DOTALL):
            matches.append((match.start(), make_action(family, action, target, {"via": "bash"}, "bash", confidence)))
    matches.sort(key=lambda item: item[0])
    return [item[1] for item in matches]


def _docvqa_bash_actions(command):
    actions = []
    lowered = command.lower()
    if re.search(r"\bfile\b|image\.open|identify", lowered):
        actions.append(make_action("OBSERVE", "INSPECT_DOCUMENT", "document_image", {"via": "bash"}, "bash", 0.8))
    if "tesseract" in lowered or "pytesseract" in lowered or "ocr" in lowered:
        actions.append(make_action("RETRIEVE", "OCR_DOCUMENT", "document_image", {"via": "bash"}, "bash", 0.95))
    if any(term in lowered for term in ("crop(", "resize(", "threshold", "grayscale", "opencv", "cv2.")):
        actions.append(make_action("TRANSFORM", "PREPROCESS_DOCUMENT", "document_image", {"via": "bash"}, "bash", 0.85))
    return actions


def _evoagent_bash_actions(command, domain):
    lowered = command.lower()
    actions = []
    if re.search(r"rg\b|grep\b|find\b|sed\b|cat\b|ls\b", lowered):
        actions.append(make_action("OBSERVE", "INSPECT_WORKSPACE", domain, {"via": "bash"}, "bash", 0.7))
    if re.search(r"pytest|unittest|cargo test|npm test|go test|test\.py", lowered):
        actions.append(make_action("VERIFY", "RUN_TESTS", domain, {"via": "bash"}, "bash", 0.9))
    if domain == "code_implementation" and re.search(r"python|g\+\+|clang\+\+", lowered):
        actions.append(make_action("VERIFY", "RUN_SOLUTION", "candidate_solution", {"via": "bash"}, "bash", 0.8))
    return actions


def pi_trace_actions(path, benchmark, domain=None):
    benchmark = benchmark.lower()
    actions = []
    final_text = ""
    for event in _event_lines(path):
        if event.get("type") == "tool_execution_start":
            tool = str(event.get("toolName") or "unknown")
            args = event.get("args") or {}
            if benchmark == "spreadsheetbench" and tool == "bash":
                for action in _spreadsheet_bash_actions(str(args.get("command") or "")):
                    _append_unique(actions, action)
            elif benchmark == "spreadsheetbench" and tool == "read":
                path_value = str(args.get("path") or "").lower()
                if path_value.endswith((".xlsx", ".xlsm", ".csv")):
                    _append_unique(actions, make_action("OBSERVE", "INSPECT_WORKBOOK", "input_workbook", {}, tool, 0.8))
            elif benchmark == "docvqa":
                if tool == "read" and str(args.get("path") or "").lower().endswith((".png", ".jpg", ".jpeg", ".pdf")):
                    _append_unique(actions, make_action("OBSERVE", "INSPECT_DOCUMENT", "document_image", {}, tool, 1.0))
                elif tool == "bash":
                    for action in _docvqa_bash_actions(str(args.get("command") or "")):
                        _append_unique(actions, action)
            elif benchmark == "evoagentbench":
                if tool in ("search", "bcp-search.search"):
                    _append_unique(actions, make_action("RETRIEVE", "SEARCH", "local_corpus", args, tool, 1.0))
                elif tool in ("get_document", "bcp-search.get_document"):
                    _append_unique(actions, make_action("RETRIEVE", "GET_DOCUMENT", "local_corpus", args, tool, 1.0))
                elif tool == "bash":
                    for action in _evoagent_bash_actions(str(args.get("command") or ""), domain or "unknown"):
                        _append_unique(actions, action)
            else:
                _append_unique(actions, make_action("TOOL", tool, None, args, tool, 0.5))
        elif event.get("type") == "message_end":
            text = _final_text(event)
            if text:
                final_text = text
    if final_text:
        _append_unique(actions, make_action("ANSWER", "ANSWER", "user", {}, "assistant", 1.0))
    return actions

def codex_trace_actions(path, benchmark, domain=None):
    benchmark = benchmark.lower()
    actions = []
    final_text = ""
    for event in _event_lines(path):
        if event.get("type") != "item.completed":
            continue
        item = event.get("item") or {}
        item_type = item.get("type")
        if item_type == "command_execution":
            command = str(item.get("command") or "")
            if benchmark == "spreadsheetbench":
                for action in _spreadsheet_bash_actions(command):
                    _append_unique(actions, action)
            elif benchmark == "docvqa":
                for action in _docvqa_bash_actions(command):
                    _append_unique(actions, action)
            elif benchmark == "evoagentbench":
                for action in _evoagent_bash_actions(command, domain or "unknown"):
                    _append_unique(actions, action)
            else:
                _append_unique(
                    actions,
                    make_action("TOOL", "BASH", None, {"command": command}, "bash", 0.5),
                )
        elif item_type == "agent_message" and item.get("text"):
            final_text = str(item["text"])
    if final_text:
        _append_unique(actions, make_action("ANSWER", "ANSWER", "user", {}, "assistant", 1.0))
    return actions


def alfworld_plan_actions(trajectory):
    if isinstance(trajectory, (str, Path)):
        trajectory = json.loads(Path(trajectory).read_text(encoding="utf-8"))
    mapping = {
        "GotoLocation": ("NAVIGATE", "NAVIGATE"),
        "PickupObject": ("ACT", "PICKUP"),
        "PutObject": ("ACT", "PUT"),
        "OpenObject": ("ACT", "OPEN"),
        "CloseObject": ("ACT", "CLOSE"),
        "ToggleObject": ("ACT", "TOGGLE"),
        "HeatObject": ("ACT", "HEAT"),
        "CoolObject": ("ACT", "COOL"),
        "CleanObject": ("ACT", "CLEAN"),
        "SliceObject": ("ACT", "SLICE"),
        "NoOp": ("ANSWER", "FINISH"),
    }
    actions = []
    for item in trajectory.get("plan", {}).get("high_pddl", []):
        discrete = item.get("discrete_action") or {}
        raw_action = str(discrete.get("action") or "UNKNOWN")
        family, action = mapping.get(raw_action, ("ACT", raw_action.upper()))
        arguments = discrete.get("args") or []
        target = arguments[-1] if arguments else None
        actions.append(make_action(family, action, target, {"args": arguments}, "alfworld_high_pddl", 1.0))
    return actions
