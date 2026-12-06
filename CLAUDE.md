# CLAUDE.md — building the Python package `mdhtest` (repository `mdhtest-py`)

You are building **mdhtest** for Python, the twin of the R package mdhtest: the tests of the
martingale difference hypothesis from Matteo Pelagatti's paper (draft in
`dev/paper/mdh_paper.pdf`) and the five competing tests it compares. The full specification is
**`dev/SPEC.md`**: read it completely before writing code. This folder is the repository root.
It must be named `mdhtest-py`, and it already contains this file and `dev/`.

## What is already done (do not redo it)

- **Numerical reference.** `dev/reference/python/` holds the code that produced the paper's
  numbers. `dev/golden/verify_golden.py` shows that it reproduces the 1046 golden values. Port
  it into the package; do not re-derive formulas.
- **Golden values**, shared with the R package: `dev/golden/golden_values.csv` plus
  `series_*.csv`, and the deterministic weights `dev/golden/lcg_weights.py`.
- **Decisions already taken by the author.**
  - Repository `mdhtest-py`, private until the paper is submitted.
  - Distribution and import name `mdhtest`.
  - The API of the R package (function names with the prefix `mdh_`, argument names, defaults).
  - All five competitors; GPL-3.0-or-later; numpy and scipy only (pandas optional).

## Ask the author before you start

1. The maintainer e-mail address and any co-authors, for `pyproject.toml`. Never guess an
   e-mail address.
2. Confirm the GitHub account or organisation: `gh api user --jq .login`.
3. **Where the R package is**: a local folder (for example `..\mdhtest`) or the GitHub
   repository `<owner>/mdhtest`. Its API is authoritative (phase 0).
4. Which editor the author uses for Python (VS Code, PyCharm, Positron, …), to add the matching
   project settings (for VS Code: `.vscode/settings.json` with the interpreter in `.venv` and
   pytest enabled).

## Environment (Windows)

- Python >= 3.10: `py --version` or `python --version`. If it is missing, ask the author to
  install it (`winget install Python.Python.3.12`).
- Work in a virtual environment: `python -m venv .venv`, then use `.venv\Scripts\python` (or
  activate it). Install with `python -m pip install -e ".[dev,pandas]"` once `pyproject.toml`
  exists; before that, `python -m pip install numpy scipy`.
- Check git with `git --version` and the GitHub CLI with `gh auth status`. If gh is missing or
  not logged in, ask the author to install it (`winget install GitHub.cli`) and run
  `gh auth login`. Do not handle credentials yourself.

## Plan (commit after each phase)

**0. Preflight.**
- Check the environment above.
- From `dev/golden`, run `python verify_golden.py`: it must print "OK".
- **Read the R package** (question 3). Compare its exported functions, arguments, defaults and
  result fields with SPEC §3 and §7. Write the differences in `dev/API_NOTES.md` and follow the
  R package. If it is not available yet, follow the SPEC and tell the author that the API will
  have to be re-checked when the R package is finished.

**1. Scaffold.**
- `pyproject.toml`, the src layout of SPEC §4, `LICENSE` (full GPL-3.0 text), `README.md`,
  `CHANGELOG.md`, `.gitignore` (Python template, `.venv/`, `dev/paper/`). The paper is
  unpublished and must not go into git.
- `git init`, default branch `main`, first commit.

**2. Core.**
- Port `dev/reference/python/{mdtest,seq_test,em_test,competitors}.py` into the private modules
  of SPEC §4. Keep the numerics identical; vectorise where the reference loops (see
  `dev/reference/R/ref_impl.R` for batched versions); GS always in double precision; DL with
  p = 1 by sorting.
- Refactor only behind passing golden tests.

**3. API.**
- The functions of SPEC §3 with the result objects of §3.1, `rng` handling as in SPEC §2, and
  the weight-matrix convention.
- `scripts/make_seq_null_laws.py` (1e6 draws, fixed seed) writes
  `src/mdhtest/data/seq_null_laws.npz`; ship `eustockmarkets.csv` as package data.

**4. Tests.** SPEC §5. The golden tests must call the public API.

**5. Documentation.**
- numpydoc docstrings for every public function, with formulas, defaults and references taken
  from `dev/paper/mdh_paper.bib`.
- `README.md` with a short example; `examples/illustration.py` with the stock index example of
  the paper (§7), B = 999, run time under a minute.
- `CHANGELOG.md`.

**6. Check.**
- `ruff check .`, `pytest`, `pytest -m slow`.
- `python -m build`, `twine check dist/*`; install the wheel in a fresh virtual environment and
  run `examples/illustration.py`.

**7. GitHub.**
- `gh repo create mdhtest-py --private --source . --remote origin --push --description "Tests of the martingale difference hypothesis (Python package)"`
- Add `.github/workflows/tests.yml` (SPEC §4), commit and push, and check with `gh run list`.

**8. Hand back.** Tell the author:
- what was built, and any difference from the R package's API;
- the test and check results, and timings against SPEC §6;
- the repository URL and how to install from it;
- anything left open.

## Rules

- **Golden values are the contract**, shared with the R package. Never edit `dev/golden/*`. If
  you believe a reference value is wrong, stop and explain why to the author.
- **Ask before you:**
  - change a numerical definition;
  - add a dependency other than numpy and scipy (pandas stays optional);
  - add compiled code (numba, Cython, C);
  - rename a public function or argument, or depart from the R package's API;
  - make the repository public;
  - publish anything to PyPI (never without an explicit request).
- **Functions never touch numpy's global random state.** Randomness comes from `rng` or from the
  `weights` argument.
- Keep examples under 5 s and the default test run under about 2 minutes.
- Write commit messages that say what changed and why.
- `dev/` stays in the repository, apart from `dev/paper/`, as a record of where the numbers come
  from. Exclude it from the wheel and the sdist.
