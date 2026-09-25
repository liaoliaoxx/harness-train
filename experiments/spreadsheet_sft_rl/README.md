# SpreadsheetBench SFT-only vs RL-only

This experiment runs two independent training arms from the same frozen Pi
Harness:

- `sft_only`: Teacher-trace supervision, NED selection, component `S` only.
- `rl_only`: Spreadsheet reward optimization, Parent Acceptance, component `S`
  only.

The locked SpreadsheetBench split is 80 train / 40 selection / 280 final test.
All generated artifacts are written under:

`outputs/harness-sft-rl`

The runner is resumable. A completed task or phase is never rerun unless its
result file is removed explicitly.

## Runtime

The runner requires:

- `python` for `openpyxl` evaluation;
- Pi built under `pi/`;
- `OPENAI_API_KEY` for `GPT-5.5-joybuilder`;
- the Qwen endpoint at `http://127.0.0.1:8000/v1`.

Run:

```bash
python experiments/spreadsheet_sft_rl/run_experiment.py run-all
python experiments/spreadsheet_sft_rl/run_experiment.py run-parallel
```

`run-parallel` starts the SFT-only and RL-only arms concurrently while keeping
each arm's configured rollout concurrency unchanged. Final-test evaluation
starts only after both training arms have completed.

Use `status` to inspect progress without changing the run.
