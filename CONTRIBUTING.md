# Contributing

This is a portfolio/case-study repository built for an MSc Applied Artificial
Intelligence module. It is not looking for feature contributions, but issues,
corrections and reproducibility reports are welcome — particularly if you find a
result that does not reproduce.

This file doubles as the developer setup guide.

## Development setup

```bash
git clone https://github.com/rajyadawad/chest-xray-classification.git
cd chest-xray-classification

python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt
```

The dataset (~2.2 GB) is **not** in the repository. Most development does not
need it — the test suite runs without it. If you are changing training or
evaluation code, fetch it following [`docs/dataset.md`](docs/dataset.md).

## Running the checks

These are exactly what [CI](.github/workflows/ci.yml) runs, and none require the
dataset:

```bash
python -m compileall -q src tests    # syntax check
pytest -v                            # 18 tests, ~1 minute
```

Notebook schema validation:

```bash
python -c "import nbformat; nbformat.validate(nbformat.read('notebooks/AAI_N1428966.ipynb', as_version=4))"
```

## Ground rules for changes

**The published results are tied to the current implementation.** Every metric
in the README is traceable to the notebook run recorded in
`notebooks/AAI_N1428966.ipynb`. Changing preprocessing, architectures,
hyperparameters or the seed invalidates those numbers.

If you propose such a change, it must come with regenerated results —
`results/metrics/`, the affected figures and the README tables updated together
in the same PR. A change that silently desynchronises the code from the
documented numbers will not be merged.

Lower-risk contributions that are always welcome:

- Documentation fixes, clarifications and broken links
- Additional tests that do not require the dataset
- Reproducibility reports (please include OS, Python version, and the output of
  `pip freeze`)
- Bug reports with a minimal reproduction

## Conventions

- **Style.** Match the surrounding code. Modules carry a docstring explaining
  *why* the module exists, public functions are type-hinted, and comments
  explain reasoning rather than restating the code.
- **Determinism.** Anything stochastic must take its randomness from
  `utils.SEED` / `seed_everything()`, or an explicit `random_state`. No bare
  `np.random` calls or unseeded RNGs.
- **Paths.** Derive from the constants in `utils.py` (`REPO_ROOT`,
  `FIGURES_DIR`, `METRICS_DIR`, ...). Never hard-code an absolute path.
- **Class ordering.** `CLASSES` is alphabetical to match `LabelEncoder`. This is
  a contract enforced by a test — a different order silently transposes rows in
  every classification report.
- **Never commit** the dataset, `.keras` checkpoints, `__pycache__`,
  `.ipynb_checkpoints`, or `kaggle.json`. All are covered by
  [`.gitignore`](.gitignore); check `git status` before committing.

## Commits and pull requests

Write commit subjects in the imperative mood ("Add Clopper–Pearson interval",
not "Added..."), keep them under ~72 characters, and explain *why* in the body
when it is not obvious.

Before opening a PR: rebase onto `main`, confirm `pytest` passes, and fill in
the [pull request template](.github/PULL_REQUEST_TEMPLATE.md) — in particular
the checkbox confirming whether published results are affected.

## Scope and safety

This project classifies medical images. Please do not open issues or PRs that
frame it as a diagnostic tool, add claims of clinical validity, or propose
deployment for patient care. See [SECURITY.md](SECURITY.md) and the medical
disclaimer in the [README](README.md#medical-disclaimer).
