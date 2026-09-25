# Harness Training

This repository is the public, reproducibility-oriented implementation of a
trainable agent Harness represented as

\[
H=(P,S,T,W,L),
\]

where `P` is prompting/context, `S` is skills, `T` is tools, `W` is
middleware, and `L` is the agent loop/control flow.

## Repository layout

- `harness/`: candidate definitions, runtime adapters, semantic actions,
  training/search code, experiment configurations, and unit tests.
- `scripts/`: validation, materialization, dataset registration, and setup
  utilities.
- `experiments/`: thin benchmark-specific entry points and documentation.
- `datasets/splits/`: frozen train/validation/test assignments used by the
  experiments. Raw benchmark data is intentionally not included.
- `pi/`: source snapshot of the Pi coding-agent runtime required by the Pi
  experiments. Its upstream license is preserved in `pi/LICENSE`.

Large datasets, model outputs, trajectories, checkpoints, local environments,
credentials, and generated runtime state are excluded.

## Supported benchmarks

This release contains code and frozen protocol metadata only for:

- SpreadsheetBench
- DocVQA
- ALFWorld
- EvoAgentBench (Code Implementation)

## Setup

Requirements: Python 3.10+, Node.js 22.19+, and npm. Individual benchmarks
may require their official datasets or environments.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
npm --prefix pi ci --ignore-scripts
npm --prefix pi run build
```

Load credentials without committing `.env`:

```bash
set -a
. ./.env
set +a
```

Benchmark datasets are downloaded separately. See `datasets/README.md` and
the scripts under `scripts/`. The committed split manifests should remain
unchanged when reproducing paper results.

## Core workflow

Validate and materialize a Harness candidate:

```bash
python scripts/validate_harness.py harness/candidates/pi-initial-v1
python scripts/materialize_harness.py \
  harness/candidates/pi-initial-v1 \
  --output runs/pi-initial-v1/runtime-plan.json
```

Run the SpreadsheetBench pipeline after preparing the dataset and editing a
local copy of the configuration:

```bash
cp harness/training/configs/spreadsheetbench-v3.json \
  harness/training/configs/spreadsheetbench-local.json
python harness/training/runners/spreadsheetbench.py prepare \
  --config harness/training/configs/spreadsheetbench-local.json
python harness/training/runners/spreadsheetbench.py run-all \
  --config harness/training/configs/spreadsheetbench-local.json
```

Other benchmark runners live in `harness/training/runners/`. Configuration
files preserve the paper's experiment structure but use public-safe local
paths and endpoints; change models, base URLs, and output roots for your
environment.

## Tests

```bash
python -m unittest discover -s harness/training/tests
python scripts/validate_harness.py harness/candidates/pi-initial-v1
python scripts/validate_harness.py harness/candidates/codex-initial-v1
python scripts/validate_harness.py harness/candidates/opencode-initial-v1
```

## Publication checklist

Before creating the GitHub repository, complete `OPEN_SOURCE_CHECKLIST.md`.
In particular, choose a license for the original Harness code and add the
paper's final citation metadata. Third-party code retains its own license.
