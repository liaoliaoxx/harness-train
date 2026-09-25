---
prompt_id: rl-reward-diagnosis-v1
role: diagnoser
output_schema: ../schemas/rl-reward-diagnosis.schema.json
required_variables:
  - PARENT_HARNESS_ID
  - REWARD_CONTRACT
  - TRAIN_BATCH_RESULTS
  - OBSERVABLE_TRACES
  - HARNESS_COMPONENT_SUMMARIES
  - COST_SUMMARY
---

Diagnose why parent Harness `{{PARENT_HARNESS_ID}}` received its observed task
rewards and identify one general Harness-level intervention likely to improve
expected reward.

## Reward contract

{{REWARD_CONTRACT}}

## Training batch results

{{TRAIN_BATCH_RESULTS}}

## Observable traces

{{OBSERVABLE_TRACES}}

## Current Harness components

{{HARNESS_COMPONENT_SUMMARIES}}

## Cost summary

{{COST_SUMMARY}}

## Diagnosis requirements

- Use reward components exactly as defined; do not silently substitute teacher
  similarity, style preference, or subjective quality for reward.
- Compare failures with successes to distinguish causal patterns from task
  difficulty.
- Cite task IDs and observable event IDs supporting each claim.
- Identify the earliest actionable decision that plausibly caused each failure.
- Attribute the bottleneck to one primary component: `P`, `S`, `T`, `W`, or `L`.
- Distinguish missing capability, poor steering, tool/interface limitation,
  middleware failure, loop/control failure, environment failure, and evaluator
  noise.
- Note already-successful behaviors that must not regress.
- Prefer `no_change` when evidence is inconsistent or no permitted component
  plausibly controls the failure.

Return JSON matching `rl-reward-diagnosis.schema.json`.

