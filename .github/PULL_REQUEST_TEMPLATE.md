# Summary

<!-- What does this change and why? One or two sentences. -->

## Type of change

- [ ] Documentation only
- [ ] Test addition or improvement
- [ ] Bug fix (no change to published results)
- [ ] Change affecting model behaviour or published results
- [ ] Build, CI or tooling

## Does this change any published result?

The metrics and figures in the README are tied to the notebook run recorded in
`notebooks/AAI_N1428966.ipynb`. Preprocessing, architecture, hyperparameter and
seed changes invalidate them.

- [ ] **No** — results are untouched
- [ ] **Yes** — and this PR also updates, in the same commit series:
  - [ ] `results/metrics/` (`model_comparison.csv` and/or the affected report)
  - [ ] The affected figures in `results/figures/` and their `assets/` copies
  - [ ] The result tables in `README.md`
  - [ ] `docs/methodology.md`, if the method itself changed

## Checks

- [ ] `pytest -v` passes locally
- [ ] `python -m compileall -q src tests` passes
- [ ] New randomness (if any) is seeded via `utils.SEED` / an explicit `random_state`
- [ ] No absolute or machine-specific paths introduced
- [ ] No dataset files, `.keras` checkpoints, `__pycache__` or `kaggle.json` in the diff (`git status` is clean of them)
- [ ] Documentation updated if behaviour or usage changed

## Notes for the reviewer

<!-- Anything that needs explaining: trade-offs considered, what you tested
     manually, what you deliberately left out. Delete if not applicable. -->
