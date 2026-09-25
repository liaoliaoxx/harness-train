# Harness Training Prompt Pack

This directory contains the versioned prompts used by the SFT and RL
experiments. Prompts use `{{VARIABLE_NAME}}` placeholders. The runner must
render every required placeholder, record the rendered prompt digest, and
validate structured outputs against the referenced JSON schema.

## Prompt Matrix

| Stage | Prompt | Model role | Output |
|---|---|---|---|
| Shared rollout | `common/actor-system.md` | Student/Actor | Observable Pi trajectory |
| Shared optimization | `common/modifier-system.md` | Diagnoser/Patcher | Stage-specific JSON |
| SFT teacher collection | `sft/teacher-rollout.md` | Teacher | Successful observable trajectory |
| SFT diagnosis | `sft/trace-diagnosis.md` | Modifier | `sft-trace-diagnosis.schema.json` |
| Self-contrast SFT diagnosis | `sft/self-contrast-diagnosis.md` | Modifier | `sft-trace-diagnosis.schema.json` |
| SFT patch | `sft/skill-patch.md` | Modifier | `sft-skill-patch.schema.json` |
| SFT memory, optional | `sft/momentum.md` | Modifier | `training-reflection.schema.json` |
| RL diagnosis | `rl/reward-diagnosis.md` | Modifier | `rl-reward-diagnosis.schema.json` |
| Skill-only RL patch | `rl/skill-patch.md` | Modifier | `sft-skill-patch.schema.json` |
| Full-Harness RL patch | `rl/full-harness-patch.md` | Modifier | `rl-harness-patch.schema.json` |
| RL reflection, optional | `rl/reflection.md` | Modifier | `training-reflection.schema.json` |

## Non-Prompt Operations

The following must be deterministic runner code rather than LLM judgments:

- trajectory canonicalization and normalized edit distance (NED);
- shuffled/corrupted trace construction;
- benchmark reward computation;
- candidate schema, path, and mutation-boundary validation;
- Parent Acceptance, Best-of-Group, and selection-set ranking;
- test-set access control and evaluator-private-data isolation.

## Version 1 Defaults

- SFT updates only component `S`.
- Skill-only RL updates only component `S`.
- Full-Harness RL proposes one atomic change to one primary component per
  candidate, even though different candidates may target different components.
- Diagnoses cite observable event IDs and evaluator feedback; they must not
  request or reconstruct hidden chain-of-thought.
- A valid `no_change` decision is preferred over an unsupported patch.

Validate the complete pack and print its reproducibility digest with:

```bash
python3 scripts/validate_prompt_pack.py
```
