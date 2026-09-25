#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
VENV=${ALFWORLD_VENV:-"$ROOT/.envs/alfworld"}
PYTHON=${PYTHON:-python}
INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}

"$PYTHON" -m venv "$VENV"
PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null "$VENV/bin/python" -m ensurepip --upgrade
PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null "$VENV/bin/python" -m pip install \
  --index-url "$INDEX_URL" \
  'numpy<2' pyyaml tqdm networkx more_itertools 'tatsu==5.8.3' hashids \
  mementos termcolor prompt_toolkit fast-downward-textworld wheel
PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null "$VENV/bin/python" -m pip install \
  --index-url "$INDEX_URL" --no-deps 'textworld==1.7.0'
PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null "$VENV/bin/python" -m pip install \
  --no-build-isolation --no-deps -e "$ROOT/datasets/ALFWorld"
PYTHONNOUSERSITE=1 "$VENV/bin/python" "$ROOT/harness/training/runners/alfworld.py" validate-runtime
