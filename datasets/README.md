# Harness Training datasets

Raw benchmark downloads and source repositories remain in their original top-level directories.

- `prepared/`: actor-visible, normalized task splits and input assets.
- `evaluators/`: private answers, scoring parameters, and golden artifacts. Never mount this directory into an agent workspace.
- `splits/`: versioned SkillOpt task-ID selections and source provenance.
- `registry.json`: canonical paths, split sizes, checksums, and benchmark notes.
- `EvoAgentBench-data/`: official Code Implementation task split and payloads.
- `ALFWorld-data/`: official JSON, PDDL, and TextWorld game files. The visual detector is optional and is not currently installed.

Rebuild the imported BHEX datasets with:

```bash
python3 scripts/import_bhex_datasets.py --force
python3 scripts/register_downloaded_benchmarks.py
```

Public task asset paths are relative to each benchmark's `public/` directory. Evaluator artifact paths are relative to the corresponding benchmark directory under `evaluators/`.

Only SpreadsheetBench, DocVQA, ALFWorld, and EvoAgentBench Code Implementation
are supported. Evaluator-private files must never be mounted into an actor
workspace.
