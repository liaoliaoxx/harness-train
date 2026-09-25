#!/usr/bin/env python3

import argparse
import json
import os
import re
import threading
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        "{}.{}.{}.tmp".format(path.name, os.getpid(), threading.get_ident())
    )
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalize_roles(value):
    if isinstance(value, list):
        return [normalize_roles(item) for item in value]
    if isinstance(value, dict):
        normalized = {key: normalize_roles(item) for key, item in value.items()}
        if normalized.get("role") == "developer":
            normalized["role"] = "system"
        return normalized
    return value


def normalize_responses_request(value):
    normalized = normalize_roles(value)
    items = normalized.get("input") if isinstance(normalized, dict) else None
    if not isinstance(items, list):
        return normalized
    system_content = []
    instructions = normalized.pop("instructions", None)
    if instructions:
        system_content.append({"type": "input_text", "text": str(instructions)})
    remaining = []
    for item in items:
        if isinstance(item, dict) and item.get("role") == "system":
            content = item.get("content")
            if isinstance(content, list):
                system_content.extend(content)
            elif content:
                system_content.append({"type": "input_text", "text": str(content)})
        else:
            remaining.append(item)
    if system_content:
        normalized["input"] = [{"role": "system", "content": system_content}] + remaining
    return normalized

def forward_headers(headers):
    allowed = {"authorization", "content-type", "accept", "openai-beta"}
    forwarded = {key: value for key, value in headers.items() if key.lower() in allowed}
    forwarded["User-Agent"] = "python-urllib/3.12"
    return forwarded

def scrub_client_identity(value):
    if isinstance(value, str):
        def scrub_text(text):
            text = re.sub(r"codex_cli_rs", "agent", text, flags=re.IGNORECASE)
            text = text.replace("CODEX", "AGENT")
            text = text.replace("Codex", "Agent")
            return text.replace("codex", "agent")

        parts = []
        position = 0
        for match in re.finditer(r"(?:file://)?/[^\s<>\"'`,;]+", value):
            parts.append(scrub_text(value[position:match.start()]))
            parts.append(match.group(0))
            position = match.end()
        parts.append(scrub_text(value[position:]))
        return "".join(parts)
    if isinstance(value, list):
        return [scrub_client_identity(item) for item in value]
    if isinstance(value, dict):
        return {key: scrub_client_identity(item) for key, item in value.items()}
    return value

def content_text(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    parts = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            text = item.get("text")
            if text is not None:
                parts.append(str(text))
    return "\n".join(parts)

def responses_to_chat(value):
    value = scrub_client_identity(normalize_responses_request(value))
    value.pop("originator", None)
    value.pop("client_metadata", None)
    metadata = value.get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("originator", None)
        metadata.pop("user_agent", None)

    messages = []
    instructions = value.get("instructions")
    if instructions:
        messages.append({"role": "system", "content": content_text(instructions)})

    input_value = value.get("input")
    if isinstance(input_value, str):
        messages.append({"role": "user", "content": input_value})
    elif isinstance(input_value, list):
        pending_tool_calls = []
        pending_assistant_content = None

        def flush_tool_calls():
            if not pending_tool_calls:
                return
            messages.append({
                "role": "assistant",
                "content": pending_assistant_content,
                "tool_calls": list(pending_tool_calls),
            })
            pending_tool_calls[:] = []

        for item in input_value:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "function_call":
                if messages and messages[-1].get("role") == "assistant" and not messages[-1].get("tool_calls"):
                    pending_assistant_content = messages.pop().get("content")
                pending_tool_calls.append({
                    "id": item.get("call_id") or item.get("id") or "call_unknown",
                    "type": "function",
                    "function": {
                        "name": item.get("name", "exec_command"),
                        "arguments": item.get("arguments") or "{}",
                    },
                })
            elif item_type == "function_call_output":
                flush_tool_calls()
                messages.append({
                    "role": "tool",
                    "tool_call_id": item.get("call_id") or item.get("id") or "call_unknown",
                    "content": content_text(item.get("output")),
                })
            elif item_type == "message" or item.get("role"):
                role = item.get("role", "user")
                if role == "developer":
                    role = "system"
                content = content_text(item.get("content"))
                if role == "assistant" and pending_tool_calls:
                    pending_assistant_content = content or pending_assistant_content
                else:
                    flush_tool_calls()
                    messages.append({"role": role, "content": content})
        flush_tool_calls()

    allowed_tools = {"bash", "shell", "local_shell", "exec_command", "exec"}
    tools = []
    for tool in value.get("tools") or []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        name = tool.get("name") or (tool.get("function") or {}).get("name")
        if name not in allowed_tools:
            continue
        function = tool.get("function") or {
            key: tool[key] for key in ("name", "description", "parameters", "strict") if key in tool
        }
        tools.append({"type": "function", "function": function})

    result = {
        "model": value.get("model"),
        "stream": False,
        "messages": messages,
    }
    if tools:
        result["tools"] = tools
        result["tool_choice"] = "auto"
    return result

def chat_to_responses_sse(value):
    response_id = value.get("id") or "resp-{}".format(uuid.uuid4().hex)
    choices = value.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    events = [{"type": "response.created", "response": {"id": response_id}}]
    for tool_call in message.get("tool_calls") or []:
        function = tool_call.get("function") or {}
        events.append({
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "call_id": tool_call.get("id") or "call_unknown",
                "name": function.get("name", "exec_command"),
                "arguments": function.get("arguments") or "{}",
            },
        })
    content = message.get("content")
    if content:
        events.append({
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": content_text(content)}],
            },
        })
    usage = value.get("usage") or {}
    events.append({
        "type": "response.completed",
        "response": {
            "id": response_id,
            "usage": {
                "input_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
                "output_tokens": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
            },
        },
    })
    return "".join(
        "event: {0}\ndata: {1}\n\n".format(event["type"], json.dumps(event, ensure_ascii=False))
        for event in events
    ).encode("utf-8")


class ProxyHandler(BaseHTTPRequestHandler):
    server_version = "OpenAIResponsesRoleProxy/1"

    def log_message(self, format_string, *args):
        return

    def do_GET(self):
        if self.path == "/health":
            self._reply(200, b'{"ok":true}', "application/json")
            return
        self._forward(None)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b""
        response_bridge = False
        original_body = body
        if self.path.endswith("/responses") and body:
            body = json.dumps(responses_to_chat(json.loads(body.decode("utf-8")))).encode("utf-8")
            response_bridge = True
        if self.server.request_log:
            with self.server.request_log_lock:
                with self.server.request_log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "path": self.path,
                        "request": json.loads(original_body.decode("utf-8")) if original_body else None,
                        "forwarded": json.loads(body.decode("utf-8")) if body else None,
                    }, ensure_ascii=False) + "\n")
        self._forward(body, response_bridge=response_bridge)

    def _forward(self, body, response_bridge=False):
        suffix = self.path[3:] if self.path.startswith("/v1/") else self.path
        if response_bridge:
            suffix = "chat/completions"
        url = self.server.upstream.rstrip("/") + "/" + suffix.lstrip("/")
        headers = forward_headers(self.headers)
        request_value = urllib.request.Request(url, data=body, method=self.command, headers=headers)
        try:
            with self.server.opener.open(request_value, timeout=self.server.timeout_seconds) as response:
                response_body = response.read()
                content_type = response.headers.get("Content-Type")
                if response_bridge:
                    response_body = chat_to_responses_sse(json.loads(response_body.decode("utf-8")))
                    content_type = "text/event-stream"
                self._reply(response.status, response_body, content_type)
        except urllib.error.HTTPError as error:
            self._reply(error.code, error.read(), error.headers.get("Content-Type"))

    def _reply(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type or "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--ready-file")
    parser.add_argument("--request-log")
    parser.add_argument("--timeout-seconds", type=int, default=900)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), ProxyHandler)
    server.upstream = args.upstream
    server.timeout_seconds = args.timeout_seconds
    server.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    server.request_log = Path(args.request_log) if args.request_log else None
    server.request_log_lock = threading.Lock()
    ready = {"baseUrl": "http://{}:{}/v1".format(args.host, server.server_address[1])}
    if args.ready_file:
        write_json(args.ready_file, ready)
    print(json.dumps(ready), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
