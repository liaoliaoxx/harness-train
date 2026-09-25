---
prompt_id: skillgrad-momentum-v1
role: reflection
output_schema: ../schemas/training-reflection.schema.json
required_variables:
  - ITERATION
  - REWARD_CONTRACT
  - PREVIOUS_MEMORY
  - CANDIDATE_OUTCOMES
  - FIX_REGRESSION_TABLE
---

Act as the momentum stage of SkillGrad after iteration `{{ITERATION}}`.

## Reward contract

{{REWARD_CONTRACT}}

## Previous momentum

{{PREVIOUS_MEMORY}}

## Skill candidate outcomes

{{CANDIDATE_OUTCOMES}}

## Fixed and regressed tasks

{{FIX_REGRESSION_TABLE}}

Accumulate recurring, task-grounded update directions for the Skill component.
Keep successful directions only when supported by selection evidence, record
regressions and discarded hypotheses, and prioritize the next layer-aware Skill
edits. Do not expose hidden reasoning or use final-test information.

Return JSON matching `training-reflection.schema.json`.
