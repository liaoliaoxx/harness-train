# Harness Training

Python 3.10+ · Node.js 22.19+ · npm

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
npm --prefix pi ci --ignore-scripts
npm --prefix pi run build
```

[Datasets](datasets/README.md) · [Configuration](harness/training/configs/online.json) · [Third-party licenses](THIRD_PARTY.md)

## Run

Configure the endpoints and credentials in `.env`. Use an isolated runtime.

```bash
set -a
. ./.env
set +a
python scripts/run_online.py plan
python scripts/run_online.py run --setting sheet-pi --methods stht uniform
python scripts/run_online.py summarize --setting sheet-pi --methods stht uniform
python scripts/run_diagnostics.py --help
```

## Tests

```bash
python -m unittest discover -s harness/training/tests
python -m unittest discover -s experiments/spreadsheet_sft_rl
```
