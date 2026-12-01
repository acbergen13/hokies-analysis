# What went wrong for Virginia Tech football in 2026?

A personal sports-analytics project. It benchmarks Virginia Tech's 2026 season against every FBS team
(2022-2026 play-by-play from the [CollegeFootballData API](https://api.collegefootballdata.com)),
then ranks VT's biggest issues in **points per game and wins**.

> **Status (Dec 1, 2026):** all six stages are done, tested and committed. The 2026 data covers the
> regular season only (weeks 1-13); see [Where to pick up](#where-to-pick-up) to refresh after the bowls.

## The answer in short

VT went **6-6 (5-6 against FBS teams)**, 2.5 points per game worse than an average FBS team.
**This wasn't bad luck:** VT won as many games as its scoring margin predicted.
**It also wasn't a full-season problem:** through October the offense was well above average and VT was 5-2 against FBS teams.
The season turned on **a November collapse of the passing offense**: four straight losses, and the
second-largest late-season passing decline of any FBS team since 2022. Beneath that, two season-long
weaknesses held up under every test: **red-zone run defense** and **running on 3rd/4th down**.

![Ranked issues](reports/figures/1_ranked_issues.png)

| Rank | Issue | Points/game | Wins lost | Evidence | Win model agrees? |
|---|---|---|---|---|---|
| 1 | **Passing offense, November collapse** (4 games) | 9.9 | **0.77** (1.3 vs. its own Sep-Oct level) | strong: 2nd-largest drop of 668 FBS team-seasons | yes: early-down passing +0.39 wins Sep-Oct, −0.50 Nov |
| 2 | **Defense: red-zone runs** | 1.73 | **0.37** | strong: 2.5× noise | yes: red-zone defense −0.58 wins |
| 3 | **Offense: 3rd/4th-down runs** | 1.46 | **0.31** | moderate: 1.3× noise | yes: −0.33 wins |
| 4 | Run defense, November decline | 3.6 | 0.28 | exploratory (fails multiple-testing check) | weakly (−0.02 to −0.12 in Nov) |
| 5 | Defense: early-down passes | 1.11 | 0.24 | weak (within noise) | **no** (+0.03) |
| 6 | Offense: early-down runs | 1.03 | 0.22 | weak (within noise) | partly (−0.11) |

**Points/game** is versus an average FBS team (opponent-adjusted). **Wins lost** applies over the games affected.
Rank 1 overlaps ranks 3, 5 and 6: it slices the same points by time of season instead of by situation.
**Strengths:** early-down run defense (−1.86 points/game, i.e. better than average; +0.43 wins in the model) and red-zone offense (+0.35 wins in the model).

**Out of scope by decision:** special teams and penalties. Every number here is scrimmage plays only.

---

## The evidence

### 1. The passing offense broke in November
Through October, VT's passing offense was **6.7 points/game better** than average. In November it was
**9.9 points/game worse**. The same quarterback (E. Grunkemeyer) started every game, and the numbers are adjusted for
opponent strength, so a tougher schedule doesn't explain it.

![Passing by game](reports/figures/2_passing_by_game.png)

**Is it real or noise?** A split point chosen after seeing the bad games would find a "collapse" for almost any
team. So the split is a fixed calendar rule applied to every team (before vs. after Nov 1), with two tests:
- **Exact permutation test:** only 1.8% of ways to pick 4 of VT's 11 games look this bad (p = 0.018).
- **FBS base rate:** only 2 of 668 team-seasons declined this much (p = 0.003). Corrected for running 4 such
  tests, that is 0.012, still well under 0.05.

![Swing distribution](reports/figures/3_swing_distribution.png)

*Why* it happened (injuries to receivers or the offensive line? defensive adjustments?) is beyond what play-by-play data can show.

### 2. An independent win model points at the same places
A gradient-boosting model learned from **6,342 FBS team-games (2022-25)** which game stats separate wins from losses.
It predicts unseen 2026 games with **AUC 0.94**, better than a logistic-regression baseline (0.93).
SHAP splits each VT game's win probability across those stats. Summed over the season, that gives wins gained or lost per stat.
**The model's view of VT matches the EPA-based issue list at r = 0.89** (rank r = 0.87) across the 10 comparable areas.
It disagrees only on early-down pass defense, which the issue list had already labeled weak.

![Win model](reports/figures/5_model_shap.png)

Across FBS, the model's biggest win drivers are **passing efficiency on both sides of the ball** (early and late
downs), then **red-zone efficiency**, then early-down rushing. Turnovers matter, but mostly through the EPA they
already carry. The model also flags something the EPA list doesn't isolate: **VT's defense forced few turnovers**
(−0.19 wins). That is partly luck and partly skill, so it isn't ranked as an issue.

### 3. It wasn't luck
VT won 5 FBS games against **4.9 expected** from points scored and allowed (Pythagorean, exponent fitted at 2.40)
and 4.9 from CFBD's postgame win probabilities. It went 2-3 in one-score games and recovered about one fumble more than expected.
Compare **2024**: 2.1 wins *below* expectation (133rd of 134 FBS teams) and 0-5 in one-score games.

![Luck](reports/figures/6_luck.png)

### 4. Why the points-per-game numbers can be trusted
The pipeline's scrimmage-play EPA margin tracks the real scoreboard for **every FBS team-season (r = 0.94)**,
not just for VT, even though special teams and penalties are excluded.

![EPA vs scoreboard](reports/figures/4_epa_vs_scoreboard.png)

---

## Method

| Stage | What it does | Key decisions (and the evidence for them) |
|---|---|---|
| 1. Pull (`src/pull.py`) | CFBD API → `data/raw/` Parquet; plays and drives per week; games, FBS teams, SP+ | Only final data is cached (completed weeks; seasons after Feb 1). Quota checked via `/info`. A VT spot check matched across games, plays and drives. |
| 2. Clean (`src/clean.py`) | FBS vs. FBS only; drop garbage time, kneels, spikes, overtime; add situation columns | Garbage time = pre-snap margin > 38 (Q2) / 28 (Q3) / 22 (Q4): **matches CFBD's own filter exactly in 92.5% of team-games**. CFBD scores are *post*-play, so the pre-snap score is rebuilt. The kneel rule covers older text formats. |
| 3. Metrics (`src/metrics.py`) | Success rate, EPA/play, explosiveness, by unit × run/pass; FBS/ACC ranks | Turnovers never count as successes (96% of pick-sixes would otherwise). Matches CFBD: r = 0.98 / 0.93 / 0.99. **Ridge opponent adjustment predicts held-out games 10-13% better** than raw numbers. |
| 4. Gaps (`src/gaps.py`) | VT vs. average in 12 non-overlapping cells → points/game | Play-level opponent adjustment so the **cells add up exactly** (a first per-cell version over-shrank them: 0.7 vs. 2.1). An exact decomposition shows *why* each gap exists (success rate, explosiveness or failure cost). Game-bootstrap noise bands. |
| 4b. Split (`src/split.py`) | Sep-Oct vs. Nov for every team-season | Fixed calendar split, exact permutation test, FBS base rate with Bonferroni correction (see above). |
| 5. Luck (`src/luck.py`) | Pythagorean, postgame expected wins, one-score games, fumble recovery; points → wins | The fumble baseline is the **league own-recovery rate (about 57%), not 50%**. Interception luck isn't measured (pass breakups are recorded inconsistently across seasons). +1 point/game ≈ **0.23 wins** over 12 games. |
| Issues (`src/issues.py`) | The ranked list above, in points and wins, with evidence labels | Evidence: strong ≥ 2× noise; moderate ≥ 1×. November items need the corrected base-rate test. |
| 6a. Model (`src/model.py`) | Gradient boosting + SHAP on 12 game-level features | Game-grouped CV (AUC 0.94). SHAP on the probability scale, with a background of whole games (baseline ≈ 0.5). **HistGradientBoosting was dropped:** SHAP 0.54 misreads its trees in scikit-learn 1.9 (additivity off by up to 0.07); classic GBM is exact. |
| 6b. Charts (`src/charts.py`) | The six figures above, each with a CSV of its data | Colors are validated for colorblind safety; text never uses series colors. |

One-off analyses that justify these choices live in `validation/` (`make validate`).

### Limitations
- **2026 is 11 FBS games.** Most single-cell gaps are within noise; only the items labeled strong should be quoted as findings.
- **The November split was suggested by the data.** The base-rate Bonferroni test is the guard against that. The "exploratory" item should not be cited.
- **Scope:** no special teams, penalties or interception luck. Scrambles are probably counted as runs (a CFBD limitation). Spikes can only be identified from 2025 on.
- **Points → wins** uses one league-wide slope. The real value of a point depends on how close a game is.
- **The win model is descriptive:** it explains results from in-game stats; it doesn't forecast games before they're played.

---

## Reproduce

```bash
make setup                 # conda env in ./.venv (system python lacks venv), installs requirements
cp .env.example .env       # paste your CFBD key into .env (never commit it)
make test                  # 64 tests, no network
make all                   # pull (~180 API calls on a fresh clone), then everything else
make analysis              # everything after the pull: no API calls, ~40 s
make validate              # the validation analyses cited above
```

```
src/            pipeline (python -m src.<name>): pull, clean, metrics, gaps, split, luck, issues, model, charts
  config.py       paths, seasons, team        cfbd_api.py   the only module that touches the network / API key
  completeness.py what is final enough to cache   raw.py   loaders   checks.py   stage 1 sanity checks
tests/          pytest tests for every rule that affects results
validation/     one-off analyses that justify method choices
notebooks/      exploration only
data/           raw/ -> interim/ -> processed/ (git-ignored)
reports/figures the charts (+ a CSV of each chart's data)
```

Key outputs: `data/processed/issues_virginia_tech_2026.csv` (the ranked list),
`gaps.parquet`, `season_split.parquet`, `luck.parquet`, `team_metrics.parquet`, `model_metrics.json`.
Conventions for humans and Claude: [CLAUDE.md](CLAUDE.md).

## Where to pick up

1. **Refresh when the season ends.** `make all` picks up conference championships and any VT bowl game
   (6-6, so bowl-eligible). Postseason games are excluded from the season split. After Feb 1, 2027, the 2026
   games file becomes final, SP+ is pulled, and 2026 can join the model's training seasons.
2. **Explain the November collapse.** This needs outside sources (injury reports, depth charts). A useful next
   step is splitting VT's November passing gap into sacks, completions and target depth using play text.
3. **Ideas not yet done:**
   - an ACC-only version of the ranked list (all ACC benchmarks are already computed)
   - a year-over-year view of 2025 → 2026 (the defense recovered from 122nd to 82nd)
   - an HTML version of the charts with hover and a table view
4. No git remote is configured yet; commits are local only.
