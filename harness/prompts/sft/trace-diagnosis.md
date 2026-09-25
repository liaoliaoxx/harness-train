---
prompt_id: sft-trace-diagnosis-v1
role: diagnoser
output_schema: ../schemas/sft-trace-diagnosis.schema.json
required_variables:
  - TASK_ID
  - SUPERVISION_CONDITION
  - TASK_TEXT
  - CURRENT_SKILL
  - STUDENT_TRACE
  - TEACHER_TRACE
  - TRAJECTORY_ALIGNMENT
  - PUBLIC_EVALUATOR_RESULT
---

Compare the student and teacher executions for task `{{TASK_ID}}`. Identify
generalizable Skill deficiencies that explain their observable behavioral
difference.

## Supervision condition

`{{SUPERVISION_CONDITION}}` is one of `correct`, `shuffled`, `corrupted`, or
`no_trace`. Analyze the supplied evidence as-is. Do not try to repair or infer
the experimental condition.

## Task

{{TASK_TEXT}}

## Current Skill

{{CURRENT_SKILL}}

## Student trace

{{STUDENT_TRACE}}

## Teacher trace

{{TEACHER_TRACE}}

## Deterministic alignment

{{TRAJECTORY_ALIGNMENT}}

## Public evaluator result

{{PUBLIC_EVALUATOR_RESULT}}

## Analysis requirements

- Cite event IDs from the supplied traces; do not invent omitted reasoning.
- Separate outcome mistakes from harmless stylistic differences.
- Focus on decision events: tool choice, tool arguments, ordering, validation,
  stopping, and final-answer construction.
- Explain whether the current Skill failed to state a needed procedure, stated
  an ambiguous procedure, or stated a procedure the student did not follow.
- Identify successful student behavior that a patch must preserve.
- Propose only reusable lessons; never copy exact answers or task-specific
  constants into the Skill.
- When no teacher trace is present, diagnose only from the task, student trace,
  and public evaluator result, and lower confidence accordingly.

Return JSON matching `sft-trace-diagnosis.schema.json`.

