---
prompt_id: sft-momentum-v1
role: reflection
output_schema: ../schemas/training-reflection.schema.json
required_variables:
  - ITERATION
  - PREVIOUS_MEMORY
  - CURRENT_DIAGNOSES
  - ACCEPTED_PATCH_HISTORY
  - REJECTED_PATCH_HISTORY
---

Update the evidence memory used by the Skill-SFT patcher at iteration
`{{ITERATION}}`.

## Previous memory

{{PREVIOUS_MEMORY}}

## Current diagnoses

{{CURRENT_DIAGNOSES}}

## Accepted patch history

{{ACCEPTED_PATCH_HISTORY}}

## Rejected patch history

{{REJECTED_PATCH_HISTORY}}

Keep only cross-task, evidence-backed patterns. Record recurrence, affected
tasks, whether current Skill text already covers the behavior, attempted
remedies, and observed outcomes. Do not turn a single failure into a general
rule. Do not preserve rejected remedies as recommendations. Never include test
evidence or hidden reasoning.

Return JSON matching `training-reflection.schema.json`.

