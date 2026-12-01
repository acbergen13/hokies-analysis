"""Stage 4: where does Virginia Tech lose points relative to an average FBS team?

Usage:
    python -m src.gaps

Cells. Every clean play falls in exactly one cell: unit (offense/defense) x
situation (early downs, late downs, red zone) x family (rush/pass).

Opponent adjustment (play level). For each season and family, a ridge model
(stage 3) estimates every team's offense and defense effect and home field from
the full season. Each play is then adjusted for the *opponent*:
    offense view: ppa - opponent defense effect - home-field effect
    defense view: ppa - opponent offense effect - home-field effect
Cell values are plain averages of adjusted plays, with no further shrinkage, so
cells add up exactly:
    total gap = sum of cells + mix
where `mix` is the part due to VT's play distribution (e.g. facing more late
downs) rather than per-play quality.

Points. pts_lost_per_game = sign * (VT mean - FBS mean) * VT plays per game in
the cell; sign = -1 offense, +1 defense, so positive always costs VT points.
The gap splits exactly (midpoint decomposition of
EPA/play = SR * EPA_success + (1 - SR) * EPA_fail) into points from
success_rate (winning fewer plays), explosiveness (smaller wins) and
failure_cost (costlier losses: sacks, turnovers, negative plays).

Scope: scrimmage plays only. Special teams and penalties are excluded by design.

Outputs: data/processed/gaps.parquet (cells, mix and totals for all seasons)
         data/processed/gaps_{team}_{season}.csv (ranked cells, for the README)
"""
import numpy as np
import pandas as pd

from src import config
from src.metrics import PROCESSED, fit_components, load_plays, metric_target

ALPHA = 200  # EPA/play ridge penalty chosen by CV in stage 3
SITUATIONS = ["early_downs", "late_downs", "red_zone"]
FAMILIES = ["rush", "pass"]
UNITS = ["offense", "defense"]
OPPONENT = {"offense": "defense", "defense": "offense"}
SIGN = {"offense": -1, "defense": 1}
N_BOOT = 2000


def situation(down: pd.Series, yards_to_goal: pd.Series) -> pd.Series:
    """Mutually exclusive situations; red zone takes precedence over down."""
    return pd.Series(np.select([yards_to_goal <= 20, down.isin([1, 2])],
                               ["red_zone", "early_downs"], default="late_downs"),
                     index=down.index)


def pts_lost(unit: str, team_value: float, benchmark: float, plays_per_game: float) -> float:
    return SIGN[unit] * (team_value - benchmark) * plays_per_game


def adjust_for_opponent(plays: pd.DataFrame, fit: dict) -> pd.DataFrame:
    """Add adj_offense / adj_defense: each play's EPA net of the opponent unit's
    strength and home field. Expects columns y, offense, defense, hfa."""
    venue = fit["hfa"] * plays["hfa"]
    return plays.assign(
        adj_offense=plays["y"] - plays["defense"].map(fit["defense"]).fillna(0) - venue,
        adj_defense=plays["y"] - plays["offense"].map(fit["offense"]).fillna(0) - venue,
    )


def decompose(team: pd.DataFrame, league: pd.DataFrame, value: str = "ppa") -> dict[str, float]:
    """Exact split of the per-play gap (team - league) in `value` into three
    parts. Inputs are play rows with `success` and `value`."""
    def parts(df):
        sr = df["success"].mean()
        s = df.loc[df["success"], value].mean()
        f = df.loc[~df["success"], value].mean()
        return sr, (0.0 if np.isnan(s) else s), (0.0 if np.isnan(f) else f)
    (sr_t, s_t, f_t), (sr_l, s_l, f_l) = parts(team), parts(league)
    sr_m, s_m, f_m = (sr_t + sr_l) / 2, (s_t + s_l) / 2, (f_t + f_l) / 2
    return {"success_rate": (sr_t - sr_l) * (s_m - f_m),
            "explosiveness": sr_m * (s_t - s_l),
            "failure_cost": (1 - sr_m) * (f_t - f_l)}


def bootstrap_se(team_plays: pd.DataFrame, value: str = "ppa",
                 n_boot: int = N_BOOT, seed: int = 0) -> float:
    """Std. error of the team's mean `value`, resampling whole games (plays
    within a game are correlated, so resampling plays understates noise)."""
    per_game = team_plays.groupby("game_id")[value].agg(["sum", "size"])
    if len(per_game) < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_game), size=(n_boot, len(per_game)))
    sums, sizes = per_game["sum"].to_numpy()[idx].sum(1), per_game["size"].to_numpy()[idx].sum(1)
    return float(np.std(sums / sizes, ddof=1))


def cell_row(cell: pd.DataFrame, unit: str, team: str, n_games: int, acc_mask: pd.Series) -> dict:
    """Gap for one unit in one cell (or in all plays, when `cell` is everything)."""
    col = f"adj_{unit}"
    mine = cell[cell[unit] == team]
    ppg = len(mine) / n_games
    fbs_avg, acc_avg = cell[col].mean(), cell.loc[acc_mask.loc[cell.index], col].mean()
    team_val = mine[col].mean()
    parts = decompose(mine, cell, value=col)
    return {"unit": unit, "plays": len(mine), "plays_per_game": ppg,
            "team_value": team_val, "fbs_avg": fbs_avg, "acc_avg": acc_avg,
            "pts_lost_per_game": pts_lost(unit, team_val, fbs_avg, ppg),
            "pts_lost_vs_acc": pts_lost(unit, team_val, acc_avg, ppg),
            "noise_pts": bootstrap_se(mine, value=col) * ppg,
            **{f"from_{k}": SIGN[unit] * v * ppg for k, v in parts.items()}}


def prepare(plays: pd.DataFrame) -> pd.DataFrame:
    """EPA plays with situation and opponent-adjusted columns, fit per family."""
    data = metric_target(plays, "epa_per_play")
    data = data.assign(situation=situation(data["down"], data["yards_to_goal"]))
    return pd.concat([adjust_for_opponent(data[data["play_family"] == fam],
                                          fit_components(data[data["play_family"] == fam], ALPHA))
                      for fam in FAMILIES])


def season_gaps(plays: pd.DataFrame, team: str = config.TEAM) -> pd.DataFrame:
    season = int(plays["season"].iloc[0])
    data = prepare(plays)
    rows = []
    for unit in UNITS:
        n_games = data.loc[data[unit] == team, "game_id"].nunique()
        acc = data[f"{unit}_conference"] == config.CONFERENCE
        for sit in SITUATIONS:
            for fam in FAMILIES:
                cell = data[(data["situation"] == sit) & (data["play_family"] == fam)]
                rows.append({"row_type": "cell", "situation": sit, "family": fam}
                            | cell_row(cell, unit, team, n_games, acc))
        total = {"row_type": "total", "situation": "all", "family": "all"} | \
            cell_row(data, unit, team, n_games, acc)
        cells_sum = sum(r["pts_lost_per_game"] for r in rows if r["unit"] == unit)
        rows.append({"row_type": "mix", "situation": "mix", "family": "all", "unit": unit,
                     "pts_lost_per_game": total["pts_lost_per_game"] - cells_sum})
        rows.append(total)
    return pd.DataFrame(rows).assign(season=season)


def ranked_report(gaps: pd.DataFrame, season: int) -> pd.DataFrame:
    """Cells for `season` ranked by points lost, with the prior season alongside."""
    cells = gaps[gaps["row_type"] == "cell"]
    keys = ["unit", "situation", "family"]
    prev = (cells[cells["season"] == season - 1].set_index(keys)["pts_lost_per_game"]
            .rename(f"pts_lost_{season - 1}"))
    out = cells[cells["season"] == season].join(prev, on=keys)
    return out.sort_values("pts_lost_per_game", ascending=False).reset_index(drop=True)


def scoreboard_check(gaps: pd.DataFrame, team: str = config.TEAM) -> pd.DataFrame:
    """Validation: the scrimmage EPA gap (all units) vs. the team's actual
    scoring margin in FBS games. An average FBS team's margin is ~0."""
    games = pd.read_parquet(config.ROOT / "data" / "interim" / "games.parquet")
    games = games[games["completed"] & games["fbs_vs_fbs"]
                  & ((games["home_team"] == team) | (games["away_team"] == team))]
    home = games["home_team"] == team
    margin = (games["home_points"].where(home, games["away_points"])
              - games["away_points"].where(home, games["home_points"]))
    actual = margin.groupby(games["season"]).mean().rename("actual_margin_per_game")
    epa = (-gaps[gaps["row_type"] == "total"].groupby("season")["pts_lost_per_game"].sum()
           ).rename("epa_margin_per_game")
    return pd.concat([epa, actual], axis=1).round(1)


def main() -> None:
    plays = load_plays()
    gaps = pd.concat([season_gaps(plays[plays["season"] == y]) for y in config.SEASONS],
                     ignore_index=True)
    gaps.to_parquet(PROCESSED / "gaps.parquet", index=False)
    season = max(config.SEASONS)
    report = ranked_report(gaps, season)
    slug = config.TEAM.lower().replace(" ", "_")
    report.to_csv(PROCESSED / f"gaps_{slug}_{season}.csv", index=False)

    cols = ["unit", "situation", "family", "plays_per_game", "pts_lost_per_game", "noise_pts",
            "from_success_rate", "from_explosiveness", "from_failure_cost",
            "pts_lost_vs_acc", f"pts_lost_{season - 1}"]
    pd.set_option("display.width", 220)
    print(f"{config.TEAM} {season}: points lost per game vs. average FBS team "
          "(positive = costs VT points; opponent-adjusted)\n")
    print(report[cols].round(2).to_string(index=False))
    summary = (gaps[gaps["row_type"] != "cell"]
               .pivot_table(index=["season", "unit"], columns="row_type",
                            values="pts_lost_per_game").round(2))
    print("\nTotal points lost per game, and the part due to play mix:")
    print(summary.to_string())
    print("\nValidation: scrimmage EPA gap vs. actual scoring margin (FBS games):")
    print(scoreboard_check(gaps).to_string())


if __name__ == "__main__":
    main()
