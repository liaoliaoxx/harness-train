---
prompt_id: rl-skill-patch-v1
role: patcher
output_schema: ../schemas/sft-skill-patch.schema.json
required_variables:
  - PARENT_HARNESS_ID
  - REWARD_CONTRACT
  - CURRENT_SKILL_FILES
  - REWARD_DIAGNOSIS
  - PATCH_HISTORY
  - ALLOWED_SKILL_ROOT
---

Propose one atomic component-`S` update to parent Harness
`{{PARENT_HARNESS_ID}}` that is expected to improve the supplied task reward.

## Reward contract

{{REWARD_CONTRACT}}

## Editable Skill root

{{ALLOWED_SKILL_ROOT}}

## Current Skill files

{{CURRENT_SKILL_FILES}}

## Reward diagnosis

{{REWARD_DIAGNOSIS}}

## Previous patch outcomes

{{PATCH_HISTORY}}

Optimize the explicit reward, not resemblance to a teacher. The patch must be
general across the training distribution, preserve known successes, and avoid
task IDs, exact answers, evaluator details, and private paths. Prefer a short
trigger-action-verification rule. Do not repeat a rejected remedy unless new
evidence explains why the revised intervention should behave differently.

Each replace/delete operation must contain the expected current SHA-256. Return
`no_change` when no defensible Skill edit exists.

Return JSON matching `sft-skill-patch.schema.json`.

