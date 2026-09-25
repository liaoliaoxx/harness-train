---
prompt_id: sft-self-contrast-diagnosis-v1
role: diagnoser
output_schema: ../schemas/sft-trace-diagnosis.schema.json
required_variables:
  - TASK_ID
  - TASK_TEXT
  - CURRENT_SKILL
  - STUDENT_TRACE
  - SUCCESS_TRACE
  - FAILURE_TRACE
  - CONTRAST_ALIGNMENT
  - STUDENT_EVALUATOR_RESULT
  - SUCCESS_EVALUATOR_RESULT
  - FAILURE_EVALUATOR_RESULT
---

Diagnose task `{{TASK_ID}}` by contrasting two executions from the same student
Harness: one evaluator-verified success and one failure. Derive reusable Skill
changes that make the successful decisions more likely and the failed decisions
less likely.

## Task

{{TASK_TEXT}}

## Current Skill

{{CURRENT_SKILL}}

## Current rollout under the parent Harness

{{STUDENT_TRACE}}

## Verified successful self-trace

{{SUCCESS_TRACE}}

## Failed self-trace

{{FAILURE_TRACE}}

## Deterministic semantic-action contrast

{{CONTRAST_ALIGNMENT}}

## Evaluator results

Current rollout:
{{STUDENT_EVALUATOR_RESULT}}

Successful self-trace:
{{SUCCESS_EVALUATOR_RESULT}}

Failed self-trace:
{{FAILURE_EVALUATOR_RESULT}}

## Analysis requirements

- Set `supervisionCondition` to `self_contrast`.
- Cite only supplied event IDs and distinguish the three traces explicitly.
- Identify decisions present in the success but absent, mistimed, or malformed in
  the failure: tool choice, arguments, ordering, verification, stopping, and
  output construction.
- Treat the successful trace as positive evidence and the failed trace only as
  negative contrast; never imitate failed actions.
- Preserve behavior shared by the successful trace and a successful current
  rollout.
- Propose reusable procedures only. Do not include task IDs, benchmark answers,
  exact instance values, or evaluator internals in Skill changes.
- Prefer gaps causally supported by both the trace contrast and evaluator scores.

Return JSON matching `sft-trace-diagnosis.schema.json`.
