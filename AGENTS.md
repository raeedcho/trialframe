# trialframe agent instructions

trialframe is a pandas library for trial-based neural and behavioral time series. Analysis repos, such as cst-analysis, build on it. Read the code for structure. This file covers what the code can't tell you.

## The contract

- `docs/adr/001-three-table-contract.md` settles the data model. Read it before changing any verb. Each session has three tables:
  - `trials`: trial metadata, one row per trial;
  - `events`: one row per occurrence, with time from trial start;
  - `signals`: frames indexed by exactly `trial_id` and `time`, on a uniform grid per trial.
- Time is `pd.Timedelta` everywhere inside trialframe. Readers convert from seconds at the boundary.
- Align on events (`epochs`), never on state labels.
- The state-label verbs are frozen: `state_list_to_transitions`, `state_transitions_to_list`, `reindex_trial_from_event`, `reindex_trial_from_time`, `get_epoch_data`, and `remove_baseline`'s state path. Fix them only when an issue asks, and never extend them.
- Problems in the data raise, or warn with counts. Never drop trials, units, or events silently. Every policy that can drop data is an explicit argument.

## Commands

| Check | Command |
|---|---|
| Install | `pip install -e ".[dev]"`; add `nwb` to the extras for the NWB reader once it exists |
| Tests | `pytest tests/ -v`; while iterating, `pytest tests/test_x.py -q` |

CI runs Python 3.10–3.12 on Ubuntu. The environment is already set up:
- in CI;
- in Copilot's cloud, by `.github/workflows/copilot-setup-steps.yml`;
- in the Claude action, by `.github/workflows/claude.yml`.

Don't install anything unless your task is a dependency change. If something is missing, say so.

## Working rules

- **Pull requests:**
  - When your task comes from an issue, finish by opening a draft PR against main.
  - Start the description with `Closes #<n>`, then say what changed and list the verification commands you ran with their results.
  - If you can't finish, open the draft anyway and say what's left.
- **Scope:** do what the issue asks and nothing more. List suggested follow-ups in the PR description.
- **Titles:** the PR title becomes the squash-merge commit message. Make it imperative and prefix it with the issue's ID, e.g. `TF.2: Add epochs …`.
- **Fixes:** fix root causes. Don't skip or xfail tests, or broaden `except` clauses, to get to green.
- **Tests:**
  - Tests exercise trialframe code.
  - Build small frames by hand, in the test or in `tests/conftest.py`.
  - Use hypothesis for properties such as bounds on alignment error.
- **ADRs:** settled decisions live in `docs/adr/`. Don't deviate from them silently. ADRs aren't yours to edit unless an issue asks.

## pandas pitfalls this library exists to contain

- **Silent alignment:** arithmetic between frames aligns on index labels without warning. Join explicitly on `trial_id` and check shapes.
- **Changing index levels:** `groupby(...).apply` can add or drop index levels. Pass `group_keys=False`, assert the resulting index names, and prefer vectorized joins on `trial_id` to per-trial `apply`.
- **MultiIndex slicing:** slicing needs a sorted index (`sort_index()`), and `xs` drops levels unless `drop_level=False`.
- **`squeeze()`:** it turns a one-row frame into a scalar. Use `squeeze(axis=1)` or explicit selection.
- **NaT:** it propagates through Timedelta arithmetic without warning. Check for it wherever times come from lookups.

## Dependencies

- The base install stays light: numpy, pandas, scipy, scikit-learn, xarray, dpca, numexpr, and numba.
- NWB reading (pynapple, pynwb) lives in the `nwb` extra and is imported only inside `trialframe.io`.
- trialframe never imports hapticore, smile_extract, or an analysis repo.
