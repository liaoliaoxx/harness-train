# Harness Runtime Adapters

`codex_adapter.py` executes a frozen Codex harness candidate without modifying
the upstream `codex/` checkout or installing candidate state globally.

## Component Mapping

| Component | Executable mapping |
|---|---|
| `P` | `model_instructions_file`, `developer_instructions`, and `project_doc_max_bytes` CLI overrides |
| `S` | Candidate skill directories copied into an isolated `CODEX_HOME/skills` plus Codex skill settings |
| `T` | `T.configOverrides`, MCP server configuration, and supported Codex tool feature flags |
| `W` | Approval policy, sandbox mode, lifecycle hooks, routing validation, and `W.configOverrides` |
| `L` | Agent enablement/concurrency, multi-agent version, compaction prompt/token limit, and `L.configOverrides` |

Arbitrary built-in tool allow-lists and native custom tools are rejected because
Codex does not expose stable generic configuration for them. Custom tools must
be supplied as MCP servers. Unsupported retry or multi-model routing policies
are also rejected rather than silently ignored.

## Reproducibility

Every invocation records:

- `runtime-plan.json`: materialized candidate;
- `runtime-manifest.json`: source config digest, copied skills, and effective overrides;
- `command.json`: exact arguments with the prompt separated from the displayed argv;
- `prompt.txt`: exact prompt supplied through stdin rather than process arguments;
- `events.jsonl`: complete Codex event stream;
- `stderr.log`: CLI diagnostics;
- `last-message.txt`: final model response;
- `execution.json`: status, timing, return code, event counts, and reported usage.

The adapter uses the project-local Codex CLI at
`.runtime/codex-cli/node_modules/.bin/codex` by default and never falls back to
the interactive user's global Codex executable. Override it only through
`HARNESS_CODEX_BINARY` or `--codex-binary`.

Each invocation creates a separate `HOME` and `CODEX_HOME` below
`.runtime/codex-workers/`. It never reads `~/.codex` unless
`HARNESS_CODEX_SOURCE_HOME` or `--source-codex-home` is explicitly provided,
and it never copies `state_5.sqlite`. Provider credentials remain supplied
through environment variables.

## OpenCode

`opencode_adapter.py` maps the same five components through OpenCode's native
configuration surface:

- `P`: instruction files and primary-agent prompt;
- `S`: isolated `skills.paths` roots;
- `T`: built-in tool toggles, custom tool files, plugins, and MCP servers;
- `W`: permissions, policy plugins, routing, and validated overrides;
- `L`: default agent, agent definitions, step limit, subagent depth, and compaction.

It injects the effective configuration through `OPENCODE_CONFIG_CONTENT`, uses
isolated XDG config/data/cache/state directories, and records the same runtime
plan, prompt, command, JSONL events, final message, status, token, and cost
artifacts as the Codex adapter.

For OpenAI-compatible gateways, pass `--provider-base-url` and
`--provider-api-key-env`. The adapter registers the selected `provider/model`
in OpenCode's provider catalog and stores an environment reference such as
`{env:OPENAI_API_KEY}` rather than the credential value. If the gateway-facing
model ID differs from the selected name, pass `--provider-model-id`.

The frozen OpenCode source is `1.18.31`, while an older installed binary may
not recognize newer fields. `subagentDepth: 1` is omitted because it equals the
legacy default; non-default depth values remain explicit and therefore require
an OpenCode binary that supports `subagent_depth`.
