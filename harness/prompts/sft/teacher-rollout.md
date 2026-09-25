---
prompt_id: sft-teacher-rollout-v1
role: teacher
required_variables:
  - TASK_ID
  - TASK_TEXT
  - PUBLIC_INPUTS
  - OUTPUT_REQUIREMENTS
  - WORKSPACE_POLICY
---

Generate a high-quality successful demonstration for task `{{TASK_ID}}`.

## Task

{{TASK_TEXT}}

## Public inputs

{{PUBLIC_INPUTS}}

## Required output

{{OUTPUT_REQUIREMENTS}}

## Rules

- Work only within {{WORKSPACE_POLICY}}.
- Use only the tools exposed by the runner.
- Inspect inputs before modifying them.
- Prefer a reliable and reasonably direct solution, not an artificially long
  demonstration.
- Verify the answer or artifact before finishing.
- Never access evaluator-private data, reference answers, held-out tasks, or
  another model's trajectory.
- If the task cannot be completed under the available tools, report the
  concrete blocking condition rather than fabricating success.

The runner will retain the demonstration only if the benchmark evaluator marks
it successful. Your observable tool calls and responses form the teacher trace;
do not provide private chain-of-thought.

