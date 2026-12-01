# Hokies Analysis

Personal analytics project: find Virginia Tech football's biggest issues in the
2026 season by benchmarking against FBS and the ACC (2022-2026). Final output is
a ranked list of issues measured in points per game or wins, a short README, and
4-6 charts.

**Current status and next steps live in README.md ("Where to pick up").** Read it
first when resuming, and update it at the end of each stage.

Run things via the Makefile (`make test`, `make all`, `make validate`).
validation/ holds one-off analyses that justify method choices; keep them runnable.

## Stages (stop for review after each; commit after each)
1. Pull: CFBD API data to data/raw/ (src/pull.py)
2. Clean: FBS-vs-FBS only, remove garbage time, drop kneels/spikes, add down,
   distance, field-zone, score-state and pass/run columns
3. Metrics: success rate, EPA/play (CFBD `ppa`), explosiveness by unit and
   run/pass, FBS and ACC ranks, opponent adjustment
4. Gaps: VT vs. league average by unit and situation, converted to points per game
5. Luck: turnover luck, fumble recovery rate, one-score games, Pythagorean wins
6. Win-driver model (scikit-learn + SHAP), charts, README

## Conventions
- Python 3.12 in ./.venv (a conda env: system python lacks venv). Run tools as
  `.venv/bin/python`, `.venv/bin/python -m pytest`. Pin deps in requirements.txt.
- Pandas 3.x: copy-on-write and the new string dtype are the defaults.
- Pipeline code lives in src/ as runnable scripts (`python -m src.pull`).
  Notebooks in notebooks/ are for exploration only; nothing in src/ imports them.
- Keep functions small and single-purpose.
- Every rule that changes results (garbage time, play filters, FBS filter,
  success definition, cache/completeness rules) gets a pytest test in tests/.
- Explain the reasoning behind analytical choices; this is a learning project.

## API and secrets
- CFBD API: https://api.collegefootballdata.com, plain `requests` with header
  `Authorization: Bearer $CFBD_API_KEY`. The key is loaded from .env via python-dotenv.
  All network access goes through src/cfbd_api.py.
- Never print, log, hardcode or commit the key. .env, data/ and .venv/ are git-ignored.
- Response fields are camelCase (homePoints, seasonType); nested objects are
  flattened with `_` (clock_minutes). Keep raw files as returned; rename to
  snake_case in clean.py.
- Check the live docs/OpenAPI spec before using a new endpoint; the API changes.
- `/plays` requires `week`; per-play EPA is the `ppa` field (no `epa` field).

## Data rules
- All raw pulls are cached to data/raw/ as Parquet. Never re-pull a file that exists.
- Weekly files (plays, drives) are written only once every game in that week is
  final (completed, or scheduled more than 7 days ago, which covers cancellations).
- A season's games file `games_{year}.parquet` is written only once the season is
  over (after Feb 1 of the next year). Before that, the provisional snapshot
  `games_{year}_partial.parquet` is re-pulled and overwritten on each run;
  it is the only file in data/raw/ that ever changes.
- data/raw/ is never modified by downstream code.
- Downstream stages read data/interim/plays_clean.parquet (analysis sample) or
  plays_scrimmage.parquet (same plays with garbage/OT/kneel kept as flags, for
  sensitivity checks). Columns are snake_case.
- data/processed/team_metrics.parquet (stage 3): long format, one row per
  (season, team, unit, family, metric) with raw and opponent-adjusted (`adj`)
  values and FBS/ACC ranks (1 = best; defense ranks low values first).
  Use `adj` for comparisons; it predicts held-out games 10-13% better than raw.
- Success rate never counts turnovers (their yards_gained includes returns).
- data/processed/gaps.parquet (stage 4): VT points lost per game vs. average FBS
  team in 12 non-overlapping cells (unit x early/late downs/red zone x rush/pass),
  plus `mix` and `total` rows; cells + mix = total. Opponent adjustment is at
  play level (opponent effect from a full-season ridge fit per family) with no
  per-cell shrinkage, so cells add up. Positive = costs VT points.
- data/processed/season_split.parquet (stage 4b): every team-season's early
  (before Nov 1) vs. late (Nov 1+, regular season) points lost per game, swing,
  exact permutation p_value, and base_rate_p (share of FBS team-seasons with a
  swing at least as large). Calendar split is fixed for all teams on purpose.
- data/processed/luck.parquet + conversion.json (stage 5): Pythagorean (k fit on
  final seasons), postgame WP, one-score, fumble-recovery luck for every FBS
  team-season; win% per point/game slope used for all points -> wins.
- data/processed/issues_{team}_{season}.csv: ranked list. Sections where (cells,
  additive), when (Nov declines; overlap the cells), luck. 'when' items are
  strong only if base_rate_p x 4 < 0.05; otherwise exploratory.
- Decision: the in-season split is part of the ranked list under those rules
  (rather than ad hoc "last N games" splits, which invite cherry-picking).
- Stage 6a (src/model.py): GradientBoostingClassifier on 12 team-game features,
  trained on final seasons, SHAP on the probability scale with a background of
  whole games (baseline ~0.5) so summed SHAP = wins vs. an average team. Do NOT
  switch to HistGradientBoosting: with sklearn 1.9 + shap 0.54 SHAP's additivity
  fails for it. model_vs_issues.csv checks agreement with the EPA issue list.
- Stage 6b (src/charts.py): load the dataviz skill before changing charts; run its
  palette validator for any new colors; always render and look at the PNGs; each
  chart writes a CSV of its data next to it.
- Scope decision (user): special teams and penalties are NOT part of the ranked
  issues. Analysis covers scrimmage plays only.

## CFBD data quirks (verified in stage 2; see src/clean.py)
- `offenseScore`/`defenseScore` are AFTER the play. Use `margin_pre` for game state.
- Order plays by driveNumber, playNumber (not play id).
- CFBD aggregate "plays" = every row with non-null `ppa`, including "End Period"
  markers; our numbers exclude those, so expect small gaps vs CFBD aggregates.
- Garbage time (validated against CFBD excludeGarbageTime, 92.5% exact match):
  pre-snap margin > 38 in Q2, > 28 in Q3, > 22 in Q4.
- Kneels: "kneel"/"takes a knee" text, or a TEAM run for a 0-5 yd loss (2022-24 format).
  Spikes are only identifiable from 2025 on.
- `ppa` is null for special teams and penalties: EPA metrics do not cover them.
- SP+ ratings (data/raw/ratings/) exist only for final seasons (2022-2025).
