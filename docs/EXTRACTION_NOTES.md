# Extraction notes

This directory was extracted from the research working tree on 2026-09-25.

## Included

- Core Harness representation, candidate overlays, prompts, schemas, runtime
  adapters, semantic-action code, training/search logic, and tests.
- Paper experiment runners and configurations.
- Benchmark support is limited to SpreadsheetBench, DocVQA, ALFWorld, and
  EvoAgentBench Code Implementation.
- Frozen split metadata needed to reproduce the evaluation protocol.
- Pi source required by the Pi-based runner, without installed dependencies or
  generated bundles.
- Setup, validation, dataset registration, and release-audit utilities.

## Excluded

- Core dumps, caches, bytecode, logs, databases, temporary files, and local
  virtual environments.
- Raw benchmark datasets, evaluator-private payloads, model outputs,
  trajectories, checkpoints, and smoke-run artifacts.
- Development-only copies of Codex, OpenCode, AutoSaddler, and SkillGrad.
  Their integrations remain represented by adapters or experiment methods;
  install their public implementations separately when needed.
- Working notes, intermediate paper drafts, and unpublished result tables.

## Sanitization

Private filesystem paths and internal service endpoints were replaced with
relative output paths or public/local placeholders. A hard-coded credential in
the private working tree was removed from this copy. The original credential
must be revoked independently because deleting it from a copy does not revoke
it or remove it from backups.
