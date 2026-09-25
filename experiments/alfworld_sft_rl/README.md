# ALFWorld TextWorld Experiments

This directory stores the ALFWorld TextWorld smoke artifacts and, later, the
shared outputs used by Table 4, Figure 4, and Table 12.

## Runtime

The runtime is intentionally non-containerized. Each episode is an independent
TextWorld PDDL environment and is reset before use.

```bash
scripts/bootstrap_alfworld_textworld.sh
```

The environment lives at `.envs/alfworld`. The bootstrap script disables the
host-level pip prefix so dependencies are installed into that environment.
Jericho is present only to satisfy TextWorld's package import; the runner masks
the unused Z-machine backend because this experiment exclusively uses
`.tw-pddl` games.

## Validation

```bash
PYTHONNOUSERSITE=1 .envs/alfworld/bin/python \
  harness/training/runners/alfworld.py validate-runtime

PYTHONNOUSERSITE=1 .envs/alfworld/bin/python \
  harness/training/runners/alfworld.py smoke
```

The smoke command selects one frozen patch-development game from each of the
six executable task types, runs the PDDL oracle, checks deterministic reset,
and writes per-task traces plus `smoke/summary.json`.

## Initial baselines

Pi, Codex, and OpenCode use the same Qwen actor and the same task-local
`./alfworld` helper. The helper exposes observations and admissible commands,
but never the TextWorld oracle plan. Completed episodes are keyed by
`candidate content digest + seed + task id`, so interrupted or repeated jobs
reuse finished results.

```bash
PYTHONNOUSERSITE=1 .envs/alfworld/bin/python \
  harness/training/runners/alfworld.py actor-smoke --harness all

PYTHONNOUSERSITE=1 .envs/alfworld/bin/python \
  harness/training/runners/alfworld.py initial --harness all --concurrency 18

PYTHONNOUSERSITE=1 .envs/alfworld/bin/python \
  harness/training/runners/alfworld.py status
```

The formal command uses the single run identifier `20260922` on the frozen
development, selection, internal-holdout, `valid_seen`, and `valid_unseen`
splits. Earlier partial artifacts for `20260923` and `20260924` are excluded
from all summaries and downstream training. Artifacts are stored under
`outputs/harness-sft-rl-v3-alfworld/initial`.

## GPT teacher and shared probe

The active teacher and probe modifier are both `GPT-5.5-joybuilder`. Uniform
teacher collection uses one frozen stratified set of 10 tasks and caches each
trajectory by `teacher model + task + attempt + environment revision`.

The Qwen Teacher branch is disabled. Its intended model remains
`Qwen3.5-122B-A10B`, but it is not called, and `OxygenLLM-122B-A10B` must not be
used as a substitute. Pi, Codex, and OpenCode still use the shared
`Qwen3.6-35B-A3B` student actor for Initial and Probe evaluation; this is
separate from teacher-trajectory generation.

Three `probe-and-stht` jobs wait for the corresponding 60-task Initial
development run, then generate the shared P/S/T/W/L probe with GPT-5.5 and
automatically collect only missing GPT-5.5 STHT trajectories. Diagnosis and
patch responses normalize string schema versions before validation, and the
diagnosis path accepts either an object keyed by P/S/T/W/L or the canonical
array representation. Existing Initial, teacher, and episode caches are reused.
