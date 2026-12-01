# Hokies Analysis: Virginia Tech Football 2026

A personal sports-analytics project: find the biggest issues for Virginia Tech
football in the 2026 season by benchmarking against FBS and the ACC
(2022-2026 play-by-play from the [CollegeFootballData API](https://api.collegefootballdata.com)).
The final goal is a ranked list of issues measured in points per game or wins,
with 4-6 charts.

> **Status (Dec 1, 2026):** stages 1-5 are done, tested and committed, and a draft
> ranked issue list exists (`data/processed/issues_virginia_tech_2026.csv`).
> Next up: stage 6 (win-driver model, charts, final write-up).
> See [Where to pick up](#where-to-pick-up).

---

## Quick start

```bash
make setup                 # conda env in ./.venv (system python lacks venv), installs requirements
cp .env.example .env       # then paste your CFBD key into .env (never commit it)
make test                  # 58 tests, no network
make all                   # pull, then everything else (make analysis = no API calls)
make validate              # the validation analyses cited below
```

`data/` is git-ignored. A fresh clone re-pulls everything (~180 API calls; free
tier is 1,000/month, checked automatically via `/info` before each pull).

## Pipeline

| Stage | Command | Output | Status |
|---|---|---|---|
| 1. Pull | `make pull` (`src/pull.py`) | `data/raw/` Parquet cache | ✅ |
| 2. Clean | `make clean` (`src/clean.py`) | `data/interim/plays_clean.parquet` | ✅ |
| 3. Metrics | `make metrics` (`src/metrics.py`) | `data/processed/team_metrics.parquet` | ✅ |
| 4. Gaps | `make gaps` (`src/gaps.py`) | `data/processed/gaps.parquet`, `gaps_virginia_tech_2026.csv` | ✅ |
| 4b. Season split | `make split` (`src/split.py`) | `data/processed/season_split.parquet` | ✅ |
| 5. Luck check | `make luck` (`src/luck.py`) | `data/processed/luck.parquet`, `conversion.json` | ✅ |
| Ranked issues | `make issues` (`src/issues.py`) | `data/processed/issues_virginia_tech_2026.csv` | ✅ draft |
| 6. Model, charts, write-up | `src/model.py`, `src/charts.py` | SHAP win drivers, 4-6 charts, final README | ⏳ next |

```
src/            pipeline scripts (run as python -m src.<name>)
  config.py       paths, seasons, team
  cfbd_api.py     the only module that touches the network / API key
  completeness.py which weeks/seasons are final enough to cache
  raw.py          loaders for data/raw/
  checks.py       stage 1 sanity checks
tests/          pytest tests for every rule that affects results
validation/     one-off analyses that back up the method choices below
notebooks/      exploration only
data/           raw/ -> interim/ -> processed/ (git-ignored)
reports/figures charts (stage 6)
```

Conventions (for humans and Claude) are in [CLAUDE.md](CLAUDE.md).

---

## Stage notes and key decisions

### 1. Data pull
- Plain `requests` with a Bearer token rather than the `cfbd` client (the client lagged the API spec).
- `/plays` requires `week`, so plays and drives are cached one file per (season, season type, week).
- **Only final data is cached.** A week is saved once every game is completed
  (or scheduled more than 7 days ago, for cancellations). The in-progress 2026 games list is the
  single provisional file (`games_2026_partial.parquet`), refreshed on each run.
- Sanity checks: no FBS game missing plays, no duplicate play ids, 0% nulls in
  down/distance/score/clock. The VT spot check matches across games, plays and drives:
  **2026 week 13, Virginia 37, Virginia Tech 13** (confirm against hokiesports.com or ESPN).

| Season | FBS teams | FBS-vs-FBS games | Plays | Clean plays |
|---|---|---|---|---|
| 2022 | 131 | 776 | 158,543 | 95,949 |
| 2023 | 133 | 792 | 158,745 | 95,615 |
| 2024 | 134 | 798 | 162,406 | 95,801 |
| 2025 | 136 | 808 | 165,384 | 97,419 |
| 2026* | 138 | 764 | 158,355 | 91,760 |

\*2026 is the regular season only (weeks 1-13); conference title games and bowls are still to be played.

### 2. Cleaning
| Rule | Detail | Evidence |
|---|---|---|
| FBS vs. FBS only | both teams' classification is `fbs` | |
| Pre-snap score | CFBD scores are *after* the play; rebuilt from the previous play | post-play margin matched CFBD 86% vs. 92.5% |
| Garbage time | pre-snap margin > 38 (Q2), > 28 (Q3), > 22 (Q4) | matches CFBD `excludeGarbageTime` exactly in 92.5% of team-games, ±1 play in 98.8% (`validation/garbage_time_vs_cfbd.py`) |
| Kneels | "kneel"/"takes a knee" text, or a TEAM run for a 0-5 yd loss | the 2022-24 text format; 2022 kneels went from 307 to 680 detected |
| Spikes | "spike" in text | only identifiable from 2025 on (about 0.1% of plays) |
| Overtime | dropped | every overtime drive starts at the 25 |
| Run/pass | type mapping; fumbles/safeties classified from text; sacks = pass | scrambles are probably labeled as runs (CFBD limitation) |

New columns: `margin_pre`, `field_zone`, `distance_bucket`, `early_down`,
`passing_down`, `score_state`, `play_family`. Per-step row counts: `data/interim/clean_audit.csv`.

### 3. Metrics
- **Success rate:** ≥50% of distance on 1st down, ≥70% on 2nd, 100% on 3rd/4th. **Turnovers never succeed**
  (their `yards_gained` includes the return; 96% of pick-sixes would otherwise count as successes).
- **EPA/play:** CFBD `ppa`. **Explosiveness:** mean EPA on successful plays (IsoPPP).
- Matches CFBD: success rate r = 0.98, explosiveness r = 0.93, team EPA/play r = 0.99.
- **Opponent adjustment:** ridge regression, `EPA ~ offense + defense + home field`, per season.
  The penalty is chosen by game-grouped cross-validation. Adjusted ratings predict **held-out games 10-13% better**
  than raw averages in every season tested (`validation/opponent_adjustment_holdout.py`).

### 4. Gap table (points per game)
Every play is in exactly one of 12 cells: unit × {early downs, late downs (3rd/4th), red zone} × {run, pass}.
Each play is adjusted for its opponent (team effects from a full-season ridge fit), so
**cells + play-mix term = total gap exactly**. Each cell is decomposed exactly into points from
success rate, explosiveness and failure cost, and carries a game-bootstrap noise band.

**Scope:** scrimmage plays only. Special teams and penalties are excluded by decision.

**Validation:** the scrimmage EPA gap tracks VT's real scoring margin in FBS games:

| Season | EPA estimate (points/game) | Actual margin (points/game) |
|---|---|---|
| 2022 | −7.2 | −8.0 |
| 2023 | +4.3 | +5.6 |
| 2024 | +4.7 | +5.3 |
| 2025 | −9.9 | −12.5 |
| 2026 | −2.6 | −2.5 |

### 4b. Season split (early vs. late season)
The stage 4 numbers showed a late-season slump, but a split point chosen *after* seeing the results
finds a "collapse" for almost any team (the garden of forking paths). So the split is a fixed calendar rule for every team:
regular-season games **before Nov 1 = early, from Nov 1 = late**. A late-season decline counts as **strong** only if:
1. an **exact permutation test** over all C(n, k) ways to label k of the team's games "late" gives p < 0.05, **and**
2. it is rare across FBS: the share of all 668 FBS team-seasons (2022-26) with a decline at least as large,
   × 4 tests (offense/defense × run/pass), is < 0.05. This is a Bonferroni correction. It's needed because the November idea
   came from looking at this data.

Declines that pass only test 1 are reported as *exploratory*. These items overlap the season-long cells, because
they are the same points sliced by time.

### 5. Luck and points → wins
All measures are computed for every FBS team-season (FBS-vs-FBS games), so VT's luck has a rank.
- **Pythagorean wins:** exponent fitted at **k = 2.40** (2022-25), close to the 2.37 usually cited for college football.
- **Postgame expected wins:** the sum of CFBD postgame win probabilities.
- **One-score games:** wins − 0.5 × games decided by 8 points or fewer.
- **Fumble recovery luck:** actual − expected recoveries. Expected uses the **season's league rate at which
  offenses recover their own fumbles (about 57%, not 50%)**; one recovery ≈ **4.1 points**.
  Out-of-bounds fumbles (no loose-ball scramble) are excluded.
- **Not measured: interception luck.** The usual method needs pass breakups, and CFBD records them
  inconsistently (1-2% of incompletions before 2025, 16-29% after).
- **Points → wins:** +1 point/game of margin = **+0.0195 win% per game** (OLS on 2022-25, which agrees
  with the Pythagorean slope), so **1 point/game over a 12-game season ≈ 0.23 wins**.

---

## Findings so far (2026, preliminary)

VT went 6-6 (5-6 vs. FBS, −2.5 points/game). By opponent-adjusted EPA, both units ranked about 80th of 138
(offense 1.3, defense 1.35 points/game worse than an average FBS team).

**Largest gaps (points lost per game; positive = costs VT; noise = 1 standard error):**

| Rank | Unit / situation | Points/game | Noise | Main cause |
|---|---|---|---|---|
| 1 | Defense, red-zone runs | 1.73 | 0.69 | all three parts about equally |
| 2 | Offense, 3rd/4th-down runs | 1.46 | 1.11 | costly failures, small wins |
| 3 | Defense, early-down passes | 1.11 | 2.06 | too many completions allowed |
| 4 | Offense, early-down runs | 1.03 | 1.49 | costly failures |
| Best | Defense, early-down runs | −1.86 | 1.33 | a strength |

Only red-zone run defense clearly exceeds its noise. The full table is in `data/processed/gaps_virginia_tech_2026.csv`.

**The bigger story: the passing offense collapsed in November** (`src/split.py`; cell detail in `validation/vt_2026_split.py`):

| Stretch | Record vs. FBS | Offense vs. average | Defense vs. average |
|---|---|---|---|
| First 7 FBS games | 5-2 | 5.2 points/game better | 2.4 worse |
| Last 4 FBS games | 0-4 | 12.7 points/game worse | 0.6 better |

The swing is almost entirely in the passing game and is already opponent-adjusted. The passing decline
(+16.6 points/game) is the **2nd-largest of 668 FBS team-seasons since 2022** (permutation p = 0.018).
It wasn't a quarterback change (E. Grunkemeyer threw every game). The data can't yet say why.

**Luck: VT's 2026 record is not a luck story.** VT went 5 wins against 4.9 Pythagorean and 4.9 postgame expected wins
(about 62nd of 138 in luck). It was 2-3 in one-score games (−0.5 wins) and +0.9 fumble recoveries. Compare 2024: 2.1 wins
*below* Pythagorean (133rd of 134), 0-5 in one-score games.

### Draft ranked issue list (2026; wins over the games affected)

| Rank | Issue | Points/game | Wins | Evidence |
|---|---|---|---|---|
| 1 | **Offense passing, November decline** (4 games) | 9.9 | 0.77 (1.3 vs. its own Sep-Oct level) | strong |
| 2 | Defense, red-zone runs | 1.73 | 0.37 | strong (2.5× noise) |
| 3 | Offense, 3rd/4th-down runs | 1.46 | 0.31 | moderate |
| 4 | Defense against the run, November decline (4 games) | 3.6 | 0.28 | exploratory |
| 5 | Defense, early-down passes | 1.11 | 0.24 | weak |
| 6 | Offense, early-down runs | 1.03 | 0.22 | weak |
| — | Luck (Pythagorean / postgame expected wins) | | −0.1 (VT was slightly *lucky*) | not a cause |

Rank 1 overlaps ranks 3, 5 and 6 (it is time-sliced, they are situation-sliced). The full list with
decompositions is in `data/processed/issues_virginia_tech_2026.csv`.

Style notes from stage 3: the offense is boom-or-bust (18th in explosiveness, about 80th in success rate, 98th in run EPA).
The defense allows completions but few big passing plays (3rd in FBS); it allows big runs (122nd).

---

## Where to pick up

1. **Stage 6, the win-driver model:** team-game features (adjusted success rate, explosiveness,
   failure cost by unit and situation, turnovers) → win/margin; scikit-learn plus SHAP (add `shap` to
   requirements). Its main use is to check whether the issues ranked by EPA are also what drives
   wins in FBS generally.
2. **Charts (4-6) in `reports/figures/`** (load the dataviz guidance first). Candidates:
   - the ranked issue list in wins with evidence shading
   - VT's game-by-game passing EPA showing the November drop
   - VT's swing against the FBS distribution
   - EPA vs. scoreboard validation by season
   - actual vs. Pythagorean wins 2022-26
3. **Rewrite this README** as the final write-up around the ranked list.
4. **Refresh 2026 when the season ends:** `make all` picks up conference championships and any
   VT bowl game (6-6, so bowl-eligible). Postseason games are excluded from the season split.
   After Feb 1, 2027, the 2026 games file becomes final and SP+ is pulled.
5. Open question the data can't answer: *why* the November passing collapse happened (injuries to receivers or
   the offensive line? scheme?). That needs outside sources.

### Known limitations
- EPA does not cover special teams or penalties (out of scope by decision).
- Spikes are not identifiable before 2025; scrambles are probably counted as runs.
- 2026 cells rest on 11 games; most single-cell gaps are within noise.
- The play-mix term (about 0.3 points/game) is small but not attributed to any cell.
- Interception luck is not measured (pass breakups are recorded inconsistently).
- The November-split p-values are approximate: the idea came from looking at this data. The base-rate
  Bonferroni rule is the guard, and "exploratory" items should not be quoted as findings.
- Points → wins uses one league-wide slope; real win value per point depends on how close games are.
- No git remote is configured yet; commits are local only.
