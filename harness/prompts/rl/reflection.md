---
prompt_id: rl-reflection-v1
role: reflection
output_schema: ../schemas/training-reflection.schema.json
required_variables:
  - ITERATION
  - REWARD_CONTRACT
  - PREVIOUS_MEMORY
  - CANDIDATE_OUTCOMES
  - FIX_REGRESSION_TABLE
---

Update the RL training memory after iteration `{{ITERATION}}`.

## Reward contract

{{REWARD_CONTRACT}}

## Previous memory

{{PREVIOUS_MEMORY}}

## Candidate outcomes

{{CANDIDATE_OUTCOMES}}

## Fix/regression table

{{FIX_REGRESSION_TABLE}}

Record only evidence useful for future candidate generation: recurring failure
causes, successful interventions, rejected interventions, regressions, affected
components, and unresolved hypotheses. Separate correlation from demonstrated
effects. A candidate rejected by Parent Acceptance must not be described as an
improvement. Never include selection labels beyond those supplied here, final
test evidence, benchmark answers, or hidden reasoning.

Return JSON matching `training-reflection.schema.json`.

