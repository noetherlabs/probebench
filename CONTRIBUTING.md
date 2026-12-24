# Contributing

ProbeBench changes should preserve the optical model, information boundary and experiment
accounting documented in [the model specification](docs/optical-model.md).

## First change

Run `python3 scripts/compare_probes.py` on the bundled summary. Pick a [small task](README.md#contribute) or [open a proposal](https://github.com/noetherlabs/probebench/issues/new/choose) with the question you want to answer. Fork the project and make a branch. A documentation correction can go straight to a pull request.

For the comparison script, run `uv run --locked --extra dev pytest -q tests/test_compare_probes.py`. For a policy, include a development fixture, measurement budget and one case where a fixed policy is competitive. The controller may only see observations available at the time of each decision.

## Verify a change

Before submitting simulator changes, run the checks below. Include the commands and results in your pull request.

```sh
uv sync --locked --extra dev
uv run --locked python -m pytest -q
uv run --locked python -m probebench.run --verify results/development-20261014
uv run --locked python -m probebench.qualification --verify results/noise-qualification-20261014
uv run --locked python -m probebench.sequential --verify results/sequential-calibration-20261014
uv run --locked python -m probebench.sequential --verify results/measurement-schedule-20261014
python3 scripts/check_repository.py
gitleaks git . --redact --no-banner
```

Use focused technical commits describing the changed behavior. Changes to propagation,
camera statistics, likelihoods or budget semantics require independent numerical or
behavioral checks. Report limitations and retain failed or non-winning outcomes.

Enable the repository's local commit and push checks after installing Gitleaks:

```sh
git config --local core.hooksPath .githooks
```

The pre-commit hook checks the index for prohibited metadata and staged changes for
recognized credential patterns. The commit-message hook checks subjects and bodies for
personal paths, local hostnames, coordination terminology and recognized credential
patterns, without requiring a commit title format. The push hook checks the outgoing
snapshot and every commit's files and message after the destination's advertised tip,
including files removed in later commits. Message and patch credential scans are separate.
For a new remote branch, it checks the complete reachable history. Commits present on
another remote are still checked. Fetch the destination before pushing if its advertised
tip is not available locally. Local hooks must be enabled in each checkout; they are
not server-side enforcement and do not remove files from previously published history.
CI checks the current file snapshot only; it does not repeat the outgoing-history or
commit-message checks. The content guard rejects assistant instruction directories and
private coordination filenames across supported document formats. Content checks are
pattern-based and still require a publication review.

Completed result directories are immutable. Changes to a method require a new source
snapshot and run identity. Do not regenerate selected cases, alter seeds after inspecting
results, or present development fixtures as held-out evidence.

Repository documentation should describe the software, mathematics, experimental
protocols and reproducible results. Keep personal information, credentials, local machine
paths, assistant instructions and private coordination records outside version control.

See [SECURITY.md](SECURITY.md) for the execution trust model.
