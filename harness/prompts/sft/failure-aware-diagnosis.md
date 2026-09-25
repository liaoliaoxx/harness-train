---
prompt_id: sft-failure-aware-diagnosis-v1
role: trajectory_critic
output_schema: ../schemas/sft-trace-diagnosis.schema.json
required_variables:
  - TASK_ID
  - TASK_TEXT
  - CURRENT_SKILL
  - STUDENT_TRACE
  - FAILED_TEACHER_TRACE
  - STUDENT_EVALUATOR_RESULT
  - TEACHER_EVALUATOR_RESULT
---

Analyze a training task for which neither the student nor the available teacher
produced an evaluator-verified successful trajectory.

Task ID: `{{TASK_ID}}`

## Task

{{TASK_TEXT}}

## Current Skill

{{CURRENT_SKILL}}

## Student trace

{{STUDENT_TRACE}}

## Best failed teacher trace

{{FAILED_TEACHER_TRACE}}

## Evaluator results

Student:

{{STUDENT_EVALUATOR_RESULT}}

Teacher:

{{TEACHER_EVALUATOR_RESULT}}

## Requirements

- Set `supervisionCondition` to `teacher_failure`.
- Do not describe the failed teacher trajectory as a positive demonstration.
- Extract only verifier-supported failure patterns, unsafe assumptions, missing
  checks, premature stopping, or tool misuse.
- Use empty `teacherEventIds` unless an event is cited specifically as negative
  evidence.
- Proposed Skill changes must be general procedures or negative constraints.
- Do not include task-specific answers, exact cell values, or evaluator-private
  information.
- Lower confidence when the failed traces do not establish a general pattern.

Return JSON matching `sft-trace-diagnosis.schema.json`.
