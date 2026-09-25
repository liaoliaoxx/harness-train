import json

from harness.runtime.openai_responses_proxy import chat_to_responses_sse
from harness.runtime.openai_responses_proxy import forward_headers
from harness.runtime.openai_responses_proxy import responses_to_chat


def test_forward_headers_replaces_local_tool_identity():
    headers = {
        "Authorization": "Bearer secret",
        "Content-Type": "application/json",
        "X-Codex-Thread-Id": "thread-secret",
        "User-Agent": "codex_cli_rs/1.0",
        "Originator": "codex_cli_rs",
        "Host": "127.0.0.1:1234",
    }

    forwarded = forward_headers(headers)

    assert forwarded == {
        "Authorization": "Bearer secret",
        "Content-Type": "application/json",
        "User-Agent": "python-urllib/3.12",
    }

def test_scrubbing_preserves_paths_containing_codex():
    value = {
        "instructions": "Codex must inspect /tmp/table10-codex/workspace.",
        "input": [{
            "type": "function_call",
            "call_id": "call-1",
            "name": "exec_command",
            "arguments": json.dumps({"workdir": "/tmp/table10-codex/workspace"}),
        }],
    }

    result = responses_to_chat(value)

    assert result["messages"][0]["content"] == "Agent must inspect /tmp/table10-codex/workspace."
    arguments = result["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert "/tmp/table10-codex/workspace" in arguments


def test_responses_to_chat_converts_tools_and_history():
    value = {
        "model": "GPT-5.5-joybuilder",
        "instructions": "You are Codex.",
        "client_metadata": {"originator": "codex_cli_rs"},
        "input": [
            {"role": "developer", "content": [{"type": "input_text", "text": "Use Codex tools"}]},
            {"role": "user", "content": [{"type": "input_text", "text": "Run it"}]},
            {"type": "function_call", "call_id": "call-1", "name": "exec_command", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call-1", "output": "done"},
        ],
        "tools": [
            {"type": "function", "name": "exec_command", "description": "run", "parameters": {}},
            {"type": "web_search"},
        ],
        "stream": True,
    }

    result = responses_to_chat(value)

    assert result["stream"] is False
    assert [message["role"] for message in result["messages"]] == [
        "system", "user", "assistant", "tool"
    ]
    assert result["messages"][0]["content"] == "You are Agent.\nUse Agent tools"
    assert result["tools"][0]["function"]["name"] == "exec_command"
    assert len(result["tools"]) == 1

def test_responses_to_chat_skips_reasoning_and_groups_parallel_tool_calls():
    value = {
        "model": "GPT-5.5-joybuilder",
        "input": [
            {"type": "message", "role": "user", "content": "inspect"},
            {"type": "function_call", "call_id": "call-1", "name": "exec_command", "arguments": "{}"},
            {"type": "message", "role": "assistant", "content": "Checking."},
            {"type": "reasoning", "summary": []},
            {"type": "function_call", "call_id": "call-2", "name": "exec_command", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call-1", "output": "one"},
            {"type": "function_call_output", "call_id": "call-2", "output": "two"},
        ],
        "tools": [{"type": "function", "name": "exec_command", "parameters": {}}],
    }

    result = responses_to_chat(value)

    assert [message["role"] for message in result["messages"]] == [
        "user", "assistant", "tool", "tool"
    ]
    assert result["messages"][1]["content"] == "Checking."
    assert [call["id"] for call in result["messages"][1]["tool_calls"]] == [
        "call-1", "call-2"
    ]


def test_chat_to_responses_sse_emits_output_items():
    body = chat_to_responses_sse({
        "id": "chat-1",
        "choices": [{"message": {
            "content": "finished",
            "tool_calls": [{
                "id": "call-1",
                "function": {"name": "exec_command", "arguments": json.dumps({"cmd": "pwd"})},
            }],
        }}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
    }).decode("utf-8")

    assert "response.output_item.done" in body
    assert '"type": "function_call"' in body
    assert '"type": "message"' in body
    assert '"input_tokens": 10' in body
