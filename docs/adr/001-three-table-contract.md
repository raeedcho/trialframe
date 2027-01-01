# ADR-001: Trials, events, and signals: the three-table contract

**Status:** Accepted
**Date:** 2026-12-31

## Context

trialframe holds trial-based time series as one pandas frame indexed by `trial_id`, `time`, and `state`, with trial metadata as more index levels and `(signal, channel)` columns. Producers assemble that frame from separately stored pieces (smile_extract's `compose_from_frames`). Analyses align trials by reconstructing event times from changes in the `state` labels (`state_list_to_transitions`, `reindex_trial_from_event`, `get_epoch_data`).

Storing events as labels causes three problems, all checked at eff2373 on a SMILE session (Prez 2022-07-22):

- **Events snap late.** State labels are resampled to the bin grid with forward fill, so an event lands on the next bin edge. At 10 ms bins, an event at 523 ms reads as 530 ms, and a state shorter than a bin can vanish.
- **Missing events drop trials silently.** `reindex_trial_from_event` builds a `Warning` object and never emits it, so trials without the event disappear from `get_epoch_data`. In cst-machinery's prep/move split, trials with no detected movement onset leave the move epoch but stay in the prep epoch.
- **Repeated events resolve silently.** 103 of 367 trials in that session enter some state more than once, and 100 re-enter the center hold, up to six times. `get_epoch_data` always takes the last entry. Hapticore's tasks re-enter states too (hapticore ADR-022 §13).

Meanwhile every source now provides events as timestamps:

- Hapticore exports NWB with EventsTables (hapticore ADR-025).
- SMILE records state transitions at 1 ms.
- Hapticore ADR-025 §3 leaves the NWB-to-trialframe adapter's conventions to trialframe.
- pynapple reads NWB intervals, time series, and units. As of 0.12 it doesn't read EventsTables.

Analysis code depends on trialframe's verbs and index conventions. cst-machinery's sklearn models select on `task` and group by `phase` and `time`, and its plots expect long-form frames.

## Decision

### Three tables per session

1. **trials:**
   - indexed by `trial_id` (int64, unique within a session);
   - columns `start_time` and `stop_time` (Timedelta from session start), plus any trial-level columns such as task, outcome, and conditions;
   - the only place trial metadata is stored.
2. **events:**
   - one row per occurrence, with columns `trial_id`, `event` (string), and `time` (Timedelta from trial start);
   - sorted by `trial_id`, then `time`;
   - other columns allowed, such as `role` (a cross-task name) or `source`;
   - derived events, such as movement onset, appended as rows.
3. **signals:** a dict of frames.
   - Each frame is indexed by exactly `trial_id` and `time`.
   - `time` is a Timedelta from trial start, on a uniform grid in each trial.
   - Columns are flat, numeric, and named `channel`.
4. **Optional parts:**
   - `units`: unit metadata, indexed by the spike signal's column labels, with columns such as array, channel, and sort code;
   - `extras`: long frames keyed by `trial_id`, for per-trial data with several rows, such as targets.
5. **Container and storage:**
   - `trialframe.Tables` holds the five parts, and `check_tables` enforces this section.
   - Readers return a `Tables`.
   - `write_tables` and `read_tables` store one as `trials.parquet`, `events.parquet`, `signals/<name>.parquet`, `units.parquet`, and `extras/<name>.parquet`.

### Time

6. trialframe works in pandas Timedelta. Readers convert from NWB's float seconds at the boundary.

### Stored minimal, composed rich

7. Stored frames carry only `trial_id` and `time`. Three verbs build analysis frames from them:
   - `compose` joins signals into `(signal, channel)` columns;
   - `with_trial_info` appends trial columns as index levels, on demand;
   - `with_state` appends the current state, for filtering and display.

   Stage outputs pass `check_signal_frame` before they're written.

### Alignment uses events

8. `epochs(df, events, spec, *, on="event", occurrence=None, missing="raise")` aligns on the `on` column of `events`.
   - **Snapping:** each event snaps to the nearest grid time in its trial, so the error is at most half a bin and unbiased.
   - **Repeats:** an event that occurs more than once in any trial raises, unless `occurrence` says which one to use (`"first"`, `"last"`, or an index).
   - **Missing:** a trial without the event raises, unless `missing="drop"`, which drops it and warns once per epoch with the count.
9. `expect` asserts index levels and trial counts in the middle of a chain.
10. New code never reconstructs events from state labels.

### Readers

11. `trialframe.io.read_nwb` reads NWB into `Tables`:
    - pynapple reads intervals, time series, and units; pynwb reads EventsTables;
    - a profile (Hapticore, SMILE) names the tables and series;
    - the units source is an argument, so an offline sort stored in its own file can be chosen.
12. **Dependencies:**
    - the reader ships as the `nwb` extra, so the base install stays light;
    - trialframe never imports hapticore or smile_extract.

### Existing verbs

13. **The state-label verbs are frozen.** These are:
    - `state_list_to_transitions` and `state_transitions_to_list`;
    - `reindex_trial_from_event` and `reindex_trial_from_time`;
    - `get_epoch_data`;
    - `remove_baseline`'s state path.

    They get fixes (TF.1) but no extensions, and TF.6 removes them. Repos that still need them pin v0.1.x.
14. **The other verbs carry over unchanged:**
    - `get_index_level`, `multivalue_xs`, `hierarchical_assign`, and `slice_by_time`;
    - the smoothing kernels, `SoftnormScaler`, and `DataFrameTransformer`;
    - the dPCA helpers and the kinematic derivatives.

## Rationale

**Events as timestamps.** Both data sources record event times exactly, so storing them as labels on a bin grid only loses information. Alignment from timestamps is exact up to the snap, and the snap is unbiased. Label reconstruction always rounds late.

**One place for trial metadata.** Metadata stored as index levels on every frame had to be stripped before writing, as cst-machinery's stages do, and re-added on load. That bookkeeping is the kind agents get wrong. The models still receive metadata as index levels, through `with_trial_info`.

**Raise by default.** When an agent writes the analysis, the failure that matters is code that runs and is quietly wrong. Missing and repeated events are common in this data, so the choice is made explicitly at each call site rather than inside the library.

**Nearest-grid snapping.** This keeps signals on their stored grid and costs at most half a bin. Exact alignment would re-bin raw data around each event. A reader can offer that later, without changing this contract.

**pynapple plus pynwb.** pynapple already does the interval and binning work that a reader would otherwise reimplement, and analyses can use it directly when they work in session time. pynwb fills the one gap, EventsTables.

**Freezing the old verbs.** cst-machinery stays runnable as the parity reference for migrated analyses, pinned to v0.1.0. Extending the old verbs would split effort across two alignment models.

## Consequences

- TF.1 fixes the old verbs (a warning with counts; a crash on single-state trials) as v0.1.1.
- TF.2 adds `epochs`, `expect`, and an events path for `remove_baseline`.
- TF.3 adds `Tables`, `check_tables`, parquet I/O, `compose`, `with_trial_info`, and `with_state`.
- IO.9 adds the reader with the Hapticore profile, and TF.4 adds units and the SMILE profile.
- TF.5 ships a Claude Code skill that teaches this contract.
- TF.6 removes the frozen verbs.
- hapticore#267's original reader API (`from_nwb` with a `state` index level) is replaced. IO.9 moved here with the new API.
- smile-extraction's converter (its ADR-001) and cst-analysis produce `Tables`. cst-machinery and reward_axis_bci pin v0.1.0.
- `compose_from_frames` in smile_extract is deprecated in favor of `compose` (SX.4).
