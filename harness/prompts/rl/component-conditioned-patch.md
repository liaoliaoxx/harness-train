---
prompt_id: rl-component-conditioned-patch-v2
role: patcher
output_schema: ../schemas/rl-harness-patch.schema.json
required_variables:
  - PARENT_HARNESS_ID
  - TARGET_COMPONENT
  - CANDIDATE_SLOT
  - REWARD_CONTRACT
  - COMPONENT_FILES
  - COMPONENT_DIAGNOSIS
  - PATCH_HISTORY
  - COMPONENT_ROOT
---

Propose one atomic component-`{{TARGET_COMPONENT}}` intervention for parent
Harness `{{PARENT_HARNESS_ID}}`. This is candidate slot
`{{CANDIDATE_SLOT}}`; its purpose is to ensure that Full-Harness search
actually explores this component rather than defaulting every proposal to a
Skill edit.

## Reward contract

{{REWARD_CONTRACT}}

## Fixed target component

`{{TARGET_COMPONENT}}`. A patch decision must use exactly this
`targetComponent`, and every operation must remain under `{{COMPONENT_ROOT}}`.
Each operation `path` is relative to that component root, so do not repeat the
`components/{{TARGET_COMPONENT}}/` prefix in the path.
Return `no_change` with target `none` if the evidence does not support a safe
intervention through this component.

## Current Harness files

{{COMPONENT_FILES}}

## Component-aware diagnosis

{{COMPONENT_DIAGNOSIS}}

## Previous patch outcomes

{{PATCH_HISTORY}}

## Runtime-supported changes

- `P`: prompt text, appended guidance, prompt guidelines, and context templates.
- `S`: reusable Skill instructions and referenced Skill resources.
- `T`: enabled built-in tools and their runtime-supported configuration. The
  only supported `activeTools` values are `read`, `bash`, `edit`, `write`,
  `grep`, `find`, and `ls`; do not invent tools such as `python` (Python code
  must run through `bash`).
- `W`: retry configuration and registered extension files used for validation,
  interception, path normalization, or context transformation.
- `L`: max turns, steering/follow-up modes, compaction, and other supported loop
  configuration.

Do not solve a component-`{{TARGET_COMPONENT}}` candidate by editing another
component. Make the smallest general change supported by observable evidence.
Do not include benchmark answers, private evaluator information, or test data.
Every replace/delete operation must include the expected current SHA-256.

For component `W`, Pi loads extensions as JavaScript or TypeScript modules.
Python middleware is unsupported. The `extensions` field in
`components/W/middleware.json` must be an array of relative string paths, for
example `["extensions/output-gate.ts"]`; do not use descriptor objects such as
`{"path": ..., "runtime": ...}`. Hooks must be registered inside the exported
Pi extension module rather than declared as Python callback metadata.

Return JSON matching `rl-harness-patch.schema.json`.
