---
prompt_id: rl-full-harness-patch-v1
role: patcher
output_schema: ../schemas/rl-harness-patch.schema.json
required_variables:
  - PARENT_HARNESS_ID
  - ALLOWED_COMPONENTS
  - REWARD_CONTRACT
  - COMPONENT_FILES
  - REWARD_DIAGNOSIS
  - PATCH_HISTORY
  - COMPONENT_ROOTS
---

Propose one atomic Harness intervention for parent
`{{PARENT_HARNESS_ID}}` to improve expected reward.

## Allowed components

{{ALLOWED_COMPONENTS}}

## Reward contract

{{REWARD_CONTRACT}}

## Component roots

{{COMPONENT_ROOTS}}

## Current component files

{{COMPONENT_FILES}}

## Reward diagnosis

{{REWARD_DIAGNOSIS}}

## Previous patch outcomes

{{PATCH_HISTORY}}

## Component ownership

- `P`: always-visible prompts and context templates.
- `S`: reusable task procedures and referenced resources.
- `T`: tool availability, descriptions, schemas, and implementations.
- `W`: validation, interception, retry, routing, and context transformation.
- `L`: turn ordering, stopping, queueing, compaction, concurrency, and
  multi-agent control.

## Patch requirements

- Select exactly one primary component from the allowed set.
- All file operations must stay under that component's declared root.
- Make one coherent change testing one causal hypothesis.
- Do not solve a `W` or `L` failure by hiding imperative policy text in `P`.
- Do not implement a tool in `S`, or embed benchmark answers anywhere.
- Preserve unrelated component behavior and previously successful tasks.
- Every replace/delete operation must include the expected current SHA-256.
- State measurable expected reward effects and explicit regression risks.
- Return `no_change` if no safe, attributable intervention is supported.
- Modify only runtime-supported fields: P prompt text/guidelines/context templates;
  S skill configuration/files; T `activeTools`; W `extensions` or `retry`; L
  `maxTurns`, `steeringMode`, `followUpMode`, or `compaction`.
- Do not modify T custom tools/overrides, W hooks/routing/validation, or L
  implementation/toolExecution/multiAgent fields in this experiment.

Return JSON matching `rl-harness-patch.schema.json`.
