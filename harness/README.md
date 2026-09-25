# Trainable Harnesses

This directory represents Pi, Codex, and OpenCode harnesses as:

$$
H=(P,S,T,W,L).
$$

The upstream implementations under `pi/`, `codex/`, and `opencode/` remain read-only.
Training creates immutable candidate overlays under `harness/candidates/`.
Each overlay owns five explicit components while a base-specific runtime
adapter applies the materialized plan through the upstream harness interfaces.

| Component | Pi | Codex | OpenCode |
|---|---|---|---|
| `P` | system prompt and `before_agent_start` | instruction context and `AGENTS.md` | provider prompt, instruction files, reminders |
| `S` | explicit skill paths | Codex skill discovery | `skills.paths`, `SKILL.md`, skill tool |
| `T` | built-ins and `registerTool` | registry, router, handlers, MCP | tool registry, custom tool modules, MCP |
| `W` | hooks and retry policy | approvals, sandbox, hooks, guardian | permissions, plugin hooks, retry, routing |
| `L` | agent loop options | thread/turn lifecycle and agents | session processor, compaction, subagents |

The canonical source mappings are `component_map.json` for Pi,
`codex_component_map.json` for Codex, and `opencode_component_map.json` for
OpenCode. Each base harness has its own frozen `*-initial-v1` root.

Validate a candidate with:

```bash
python3 scripts/validate_harness.py harness/candidates/pi-initial-v1
python3 scripts/validate_harness.py harness/candidates/codex-initial-v1
python3 scripts/validate_harness.py harness/candidates/opencode-initial-v1
```

Create a child candidate without modifying its parent:

```bash
python3 scripts/create_harness_candidate.py \
  harness/candidates/pi-initial-v1 \
  my-sft-candidate \
  --allow S
```

The child starts in `draft` state. After editing only the allowed component,
run the validator with `--refresh-hashes`, evaluate it, and record the outcome
in the experiment event log. Test-set feedback must never be used to create a
new candidate.

The validator compares a child with its parent and rejects changes outside
`allowedMutations`. Materialize a validated candidate into a runner-facing
configuration with:

```bash
python3 scripts/materialize_harness.py \
  harness/candidates/pi-skill-sft-v1 \
  --output runs/pi-skill-sft-v1/runtime-plan.json
```

Initial experiment presets are frozen by mutation scope:

| Candidate | Allowed components | Intended use |
|---|---|---|
| `pi-skill-sft-v1` | `S` | Teacher-trace Skill-SFT |
| `pi-skill-rl-v1` | `S` | Skill-only RL |
| `pi-prompt-skill-rl-v1` | `P,S` | Prompt+Skill RL ablation |
| `pi-full-harness-rl-v1` | `P,S,T,W,L` | Full-Harness RL |
| `codex-skill-sft-v1` | `S` | Codex teacher-trace Skill-SFT |
| `codex-skill-rl-v1` | `S` | Codex Skill-only RL |
| `codex-prompt-skill-rl-v1` | `P,S` | Codex Prompt+Skill RL ablation |
| `codex-full-harness-rl-v1` | `P,S,T,W,L` | Codex Full-Harness RL |
| `opencode-skill-sft-v1` | `S` | OpenCode teacher-trace Skill-SFT |
| `opencode-skill-rl-v1` | `S` | OpenCode Skill-only RL |
| `opencode-prompt-skill-rl-v1` | `P,S` | OpenCode Prompt+Skill RL ablation |
| `opencode-full-harness-rl-v1` | `P,S,T,W,L` | OpenCode Full-Harness RL |

The materializer currently emits a complete, base-specific runtime plan. The
Pi experiment runner already consumes its Pi section. The Codex section is the
contract consumed by `harness/runtime/codex_adapter.py`. Run a Codex candidate
without modifying the upstream checkout or task workspace configuration with:

```bash
python3 scripts/run_codex_harness.py \
  harness/candidates/codex-initial-v1 \
  --workspace /path/to/task-workspace \
  --output-dir /path/to/run-artifacts \
  --prompt-file /path/to/task-prompt.txt
```

The adapter creates an isolated `HOME` and `CODEX_HOME`, snapshots the source
config, installs only candidate skills, converts supported `P/T/W/L` fields to
strict Codex CLI overrides, and records the command, runtime manifest, JSONL
events, stderr, final message, status, and usage. Use `--dry-run` to materialize
and validate a candidate without issuing a model request.

Run an OpenCode candidate with:

```bash
python3 scripts/run_opencode_harness.py \
  harness/candidates/opencode-initial-v1 \
  --workspace /path/to/task-workspace \
  --output-dir /path/to/run-artifacts \
  --prompt-file /path/to/task-prompt.txt \
  --model openai/GPT-5.5-joybuilder \
  --provider-base-url https://api.openai.com/v1 \
  --provider-api-key-env OPENAI_API_KEY
```

The OpenCode adapter uses `OPENCODE_CONFIG_CONTENT` plus isolated XDG state to
apply the overlay without modifying the upstream checkout or user config.
