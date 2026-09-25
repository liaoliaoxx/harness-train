---
prompt_id: sft-skill-patch-v1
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
`{{PARENT_HARNESS_ID}}` so future student trajectories better match successful
teacher behavior on the training distribution.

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
- Address one coherent, evidence-supported behavioral deficiency.
- Use concise imperative procedures with explicit triggers and verification.
- Preserve useful existing guidance unless evidence directly contradicts it.
- Prefer editing `SKILL.md`; add a reference file only when detailed examples
  or branching procedures would make `SKILL.md` too dense.
- Do not include task IDs, benchmark answers, exact instance values, evaluator
  internals, or prose about training.
- Each operation must include the expected current SHA-256 when replacing or
  deleting a file. The runner applies operations only if the precondition holds.
- `expected_effect` must describe an observable trajectory change measurable by
  NED or key-action agreement.
- Return `no_change` if diagnoses conflict, are too weak, or are already covered.

Return JSON matching `sft-skill-patch.schema.json`.

