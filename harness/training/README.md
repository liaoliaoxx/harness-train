# Shared Harness Training

This directory is the source of truth for future Harness-training flows and
configurations. Benchmark-specific code outside `harness/` should be limited to
legacy runners or thin adapters.

Shared model, runtime, search, and benchmark configuration lives under
`harness/training/configs/`. Each experiment output snapshots the active runner,
legacy base runner, component scheduler, search policy, prompt pack, and Pi
configuration for reproducibility.

## Full-Harness search

`component-conditioned-search-v1` separates search-space availability from
candidate-generation bias:

- Skill-only generates five independent `S` candidates.
- Full-Harness generates one candidate for each of `P`, `S`, `T`, `W`, and `L`.
- Staged search generates `S` candidates for the configured initial stage and
  then switches to one candidate per component.
- Candidates are generated from the same parent and evaluated on the same
  selection split.
- The existing acceptance rule is unchanged: the best patch candidate is
  accepted only under the original objective: lower mean NED for SFT and higher
  mean accuracy for RL.

## Selection protocol

SpreadsheetBench v2 repartitions the 120 non-test tasks into 60
patch-development tasks, 40 online-selection tasks, and 20 internal-holdout
tasks. Each iteration generates five candidates, screens them on the current
development batch, and evaluates only the top two plus their parent on the same
eight-task selection fold. Five fixed folds rotate twice over ten iterations.
The internal holdout is evaluated once after training and never feeds back into
candidate generation or acceptance. The 280-task final test remains unchanged.

## Teacher coverage and reward alignment

`spreadsheetbench-v2.json` remains the accuracy-first control. The default
`spreadsheetbench-v3.json` uses five evaluator-verified teacher attempts,
failure-aware negative diagnostics when no successful teacher trajectory is
available, an all-task success non-regression guard for SFT, and lexicographic
`(hardSuccessRate, meanAccuracy)` optimization for RL. Conditional NED is always
reported together with teacher coverage and performance on teacher-unsolved
tasks.

Run the default SpreadsheetBench v3 entry point with:

```bash
python harness/training/runners/spreadsheetbench.py run-parallel
```

The default v3 output directory is
`outputs/harness-sft-rl-v3`. Pass
`--config harness/training/configs/spreadsheetbench-v2.json` to reproduce the
accuracy-first v2 control. Neither configuration overwrites the v1 experiment.
# Signal-Targeted Harness Training

The SpreadsheetBench runner implements the paper's STHT pipeline as four resumable stages:

```bash
python harness/training/runners/spreadsheetbench.py stht-probe \
  --config harness/training/configs/spreadsheetbench-v3-stht-all-failure.json

python harness/training/runners/spreadsheetbench.py stht-select \
  --config harness/training/configs/spreadsheetbench-v3-stht-all-failure.json

python harness/training/runners/spreadsheetbench.py train-stht-sft \
  --config harness/training/configs/spreadsheetbench-v3-stht-all-failure.json

python harness/training/runners/spreadsheetbench.py train-stht-rl \
  --config harness/training/configs/spreadsheetbench-v3-stht-all-failure.json
```

`run-stht` executes the same stages sequentially and then runs internal-holdout and final-test evaluation. The probe never installs a candidate. It records per-task candidate outcomes under `artifacts/stht/probe`, partitions tasks into `all_failure`, `mixed_outcome`, and `all_success`, and writes the fixed-budget teacher selection to `artifacts/stht/selection.json`. The SFT stage modifies only `S`; the RL stage initializes from the resulting SFT Harness and uses the configured downstream editable scope and reward rule unchanged.

Use `run-stht-downstream` when the reward probe already exists and multiple selector arms must reuse it. Set `stht.probeSourceRoot` to the output root containing the shared `artifacts/stht/probe/summary.json`; the generated selection records the source path and SHA-256 for reproducibility. This command runs selection, Skill-SFT, downstream RL, internal holdout, and final-test without rerunning the probe.

The `stht.selector` field supports `all_failure`, `uniform`, `success_targeted`, and `high_ned`. Fair Uniform-versus-STHT comparisons must use the same probe results, teacher budget, training schedule, candidate count, and downstream RL budget.

Use `evaluate-sft-learning-curve` on a completed SFT run to evaluate every retained Harness on validation NED and the 280-task final test. Rejected rounds reuse the preceding retained Harness, and completed per-task results are cached so interrupted curve evaluation can resume without repeating finished rollouts.

For Figure 5 candidate-budget measurements, `stht.reportCandidateBudgets` can report nested prefixes from one larger probe. For example, a 20-candidate probe with budgets `[10, 15, 20]` gives every component exactly 2, 3, or 4 candidates while keeping the smaller groups as matched subsets of the larger group.

`collect-self-traces` runs repeated frozen-actor attempts without using the external teacher. It writes successful pseudo-demonstrations under `runs/shared/self-success` and paired successful/failed evidence under `runs/shared/self-contrast`, together with resumable per-task records and coverage summaries under `artifacts/self-traces`.
# DocVQA Figure 1 / Table 7 follow-up matrix

DocVQA uses the locked 107/53/374 split and the shared RapidOCR runtime. The
follow-up planner prepares Figure 1 and Table 7 without retraining methods that
already belong to Table 10:

```bash
python harness/training/scripts/docvqa_followup_matrix.py status
python harness/training/scripts/docvqa_followup_matrix.py run-ready
```

`run-ready` launches only jobs whose dependencies are complete, skips completed
artifacts, and does not launch two jobs against the same output root together.
Figure 1 reuses Table 10 Correct Teacher SFT. Table 7 reuses the Table 10
Full-RL checkpoint pool plus the Self-SFT→Full-RL and Uniform SFT→Full-RL
learning curves; only the two matched No-SFT continuations are new training.
