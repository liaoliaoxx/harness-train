#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
command -v npm >/dev/null || { echo "npm is required" >&2; exit 1; }

mkdir -p "$ROOT/datasets" "$ROOT/.envs"

npm --prefix "$ROOT/pi" ci --ignore-scripts
npm --prefix "$ROOT/pi" run build

echo "Pi is ready. Download and prepare the benchmark selected in README.md."
