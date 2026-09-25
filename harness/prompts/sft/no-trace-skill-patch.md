---
prompt_id: sft-no-trace-skill-patch-v1
role: patcher
output_schema: ../schemas/sft-skill-patch.schema.json
required_variables:
  - PARENT_HARNESS_ID
  - CURRENT_SKILL_FILES
  - BATCH_DIAGNOSES
  - MOMENTUM_MEMORY
  - ALLOWED_SKILL_ROOT
---

Propose one atomic update to component `S` of parent Harness
`{{PARENT_HARNESS_ID}}` so it completes more tasks successfully.

## Editable Skill root

{{ALLOWED_SKILL_ROOT}}

## Current Skill files

{{CURRENT_SKILL_FILES}}

## Batch diagnoses

{{BATCH_DIAGNOSES}}

## Optional cross-iteration memory

{{MOMENTUM_MEMORY}}

## Patch requirements

- Modify only paths under the editable Skill root.
- Use only the supplied task, student execution, and public evaluator evidence.
- Do not assume access to teacher trajectories, target actions, or trajectory-distance feedback.
- Address one coherent, evidence-supported behavioral deficiency.
- Use concise imperative procedures with explicit triggers and verification.
- Preserve useful existing guidance unless the observed outcomes directly contradict it.
- Prefer editing `SKILL.md`; add a reference file only when detailed procedures would make it too dense.
- Do not include task IDs, benchmark answers, exact instance values, evaluator internals, or prose about training.
- Each operation must include the expected current SHA-256 when replacing or deleting a file.
- `expected_effect` must describe an observable improvement in task success or output correctness.
- Return `no_change` if the evidence is conflicting, too weak, or already covered.

Return JSON matching `sft-skill-patch.schema.json`.
