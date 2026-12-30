# ALFWorld TextWorld

```bash
scripts/bootstrap_alfworld_textworld.sh

PYTHONNOUSERSITE=1 .envs/alfworld/bin/python \
  harness/training/runners/alfworld.py validate-runtime

PYTHONNOUSERSITE=1 .envs/alfworld/bin/python \
  harness/training/runners/alfworld.py smoke

PYTHONNOUSERSITE=1 .envs/alfworld/bin/python \
  harness/training/runners/alfworld.py actor-smoke --harness all

PYTHONNOUSERSITE=1 .envs/alfworld/bin/python \
  harness/training/runners/alfworld.py initial --harness all --concurrency 18

PYTHONNOUSERSITE=1 .envs/alfworld/bin/python \
  harness/training/runners/alfworld.py status
```
