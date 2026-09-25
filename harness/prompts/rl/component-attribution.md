---
prompt_id: rl-component-attribution-v2
role: diagnoser
output_schema: ../schemas/rl-component-attribution.schema.json
required_variables:
  - PARENT_HARNESS_ID
  - REWARD_CONTRACT
  - TRAIN_BATCH_RESULTS
  - OBSERVABLE_TRACES
  - HARNESS_COMPONENT_SUMMARIES
  - COST_SUMMARY
---

Diagnose the reward failures of parent Harness `{{PARENT_HARNESS_ID}}` and
attribute the observable causes across all five Harness components.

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

For each of `P`, `S`, `T`, `W`, and `L`, state whether that component can
plausibly address an observed failure. Cite task IDs and observable event IDs.
Do not redirect every failure to `S`: distinguish missing instructions,
procedural knowledge, tool capability, middleware policy, and loop control.
Preserve successful behavior and return only observable evidence.

Return JSON matching `rl-component-attribution.schema.json`.

