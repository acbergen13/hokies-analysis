"""Stage 5: how much of a team's record was luck? And what is a point worth in wins?

Usage:
    python -m src.luck

All measures use completed FBS-vs-FBS games (regular season + postseason), the
same sample as the gap table, and are computed for every FBS team-season so a
team's luck can be ranked against the field. Positive luck = the team won more
(or recovered more) than expected.

Measures:
  pythag_luck      wins - Pythagorean wins. Exponent k fitted on 2022-2025.
  postgame_luck    wins - sum of CFBD postgame win probabilities (how often a
                   game played that way is won).
  one_score_luck   wins - 0.5 x games decided by 8 points or fewer.
  fumble_luck      fumble recoveries - expected recoveries. Expected uses the
                   season's league rate at which offenses recover their own
                   fumbles (~57%, not 50%). Counted in recoveries, converted to
                   points with the league EPA value of a recovery.

Not measured: interception luck. The usual method (INTs / passes defensed)
needs pass breakups, which CFBD play text records inconsistently (1-2% of
incompletions before 2025, 16-29% after), so it would measure recording
changes, not luck.

Points -> wins: OLS of season win% on scoring margin per game (2022-2025);
wins = slope x points per game x games.

Outputs: data/processed/luck.parquet (every FBS team-season)
         data/processed/conversion.json (pythag exponent, wins per point)
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src import config
from src.metrics import PROCESSED

INTERIM = config.ROOT / "data" / "interim"
FIT_SEASONS = [y for y in config.SEASONS if y < max(config.SEASONS)]  # final seasons only
ONE_SCORE = 8
OWN, LOST = "Fumble Recovery (Own)", {"Fumble Recovery (Opponent)", "Fumble Return Touchdown"}


# --- team-game table ---------------------------------------------------------------

def team_games(games: pd.DataFrame) -> pd.DataFrame:
    """One row per team per completed FBS-vs-FBS game."""
    g = games[games["completed"] & games["fbs_vs_fbs"]]
    sides = []
    for side, opp in (("home", "away"), ("away", "home")):
        sides.append(pd.DataFrame({
            "season": g["season"], "game_id": g["id"], "team": g[f"{side}_team"],
            "conference": g[f"{side}_conference"],
            "pf": g[f"{side}_points"], "pa": g[f"{opp}_points"],
            "win_prob": g[f"{side}_postgame_win_probability"]}))
    tg = pd.concat(sides, ignore_index=True)
    return tg.assign(margin=tg["pf"] - tg["pa"], win=(tg["pf"] > tg["pa"]).astype(float))


def season_records(tg: pd.DataFrame) -> pd.DataFrame:
    one = tg["margin"].abs() <= ONE_SCORE
    # Missing postgame probability: count the actual result (no luck either way).
    wp = tg["win_prob"].fillna(tg["win"])
    return (tg.assign(one_score=one, one_score_win=one & (tg["win"] == 1), wp=wp)
              .groupby(["season", "team"], as_index=False)
              .agg(conference=("conference", "first"), games=("win", "size"),
                   wins=("win", "sum"), pf=("pf", "sum"), pa=("pa", "sum"),
                   postgame_exp_wins=("wp", "sum"), one_score_games=("one_score", "sum"),
                   one_score_wins=("one_score_win", "sum")))


# --- Pythagorean expectation and points -> wins -------------------------------------

def pythag_pct(pf, pa, k: float):
    return pf ** k / (pf ** k + pa ** k)


def fit_pythag_exponent(rec: pd.DataFrame) -> float:
    """Exponent minimising squared error of win% across team-seasons."""
    win_pct = rec["wins"] / rec["games"]
    loss = lambda k: float(np.mean((pythag_pct(rec["pf"], rec["pa"], k) - win_pct) ** 2))
    return float(minimize_scalar(loss, bounds=(1.0, 5.0), method="bounded").x)


def fit_wins_per_point(rec: pd.DataFrame) -> float:
    """Change in season win% per +1 point of scoring margin per game (OLS slope)."""
    x = (rec["pf"] - rec["pa"]) / rec["games"]
    y = rec["wins"] / rec["games"]
    return float(np.polyfit(x, y, 1)[0])


# --- fumbles ---------------------------------------------------------------------

def fumble_counts(plays: pd.DataFrame) -> pd.DataFrame:
    """Per team-season: own fumbles, own recovered, opponent fumbles, opponent
    fumbles recovered. Only fumbles with a recovery (out-of-bounds 'Fumble' rows
    have no loose-ball contest and are excluded)."""
    f = plays[plays["play_type"].isin(LOST | {OWN})]
    own_kept = f["play_type"] == OWN
    off = f.groupby(["season", "offense"]).agg(own_fumbles=("play_type", "size"),
                                               own_recovered=("play_type", lambda s: (s == OWN).sum()))
    dfn = f.assign(took=~own_kept).groupby(["season", "defense"]).agg(
        opp_fumbles=("play_type", "size"), opp_recovered=("took", "sum"))
    out = off.rename_axis(["season", "team"]).join(dfn.rename_axis(["season", "team"]), how="outer")
    return out.fillna(0).reset_index()


def own_recovery_rate(plays: pd.DataFrame) -> pd.Series:
    f = plays[plays["play_type"].isin(LOST | {OWN})]
    return (f["play_type"] == OWN).groupby(f["season"]).mean()


def recovery_value(plays: pd.DataFrame) -> float:
    """EPA swing between the offense keeping and losing a fumble (~4 points)."""
    f = plays[plays["play_type"].isin(LOST | {OWN})]
    kept = f["play_type"] == OWN
    return float(f.loc[kept, "ppa"].mean() - f.loc[~kept, "ppa"].mean())


def add_fumble_luck(fc: pd.DataFrame, rate: pd.Series, value: float) -> pd.DataFrame:
    p = fc["season"].map(rate)
    expected = p * fc["own_fumbles"] + (1 - p) * fc["opp_fumbles"]
    actual = fc["own_recovered"] + fc["opp_recovered"]
    return fc.assign(recoveries=actual, expected_recoveries=expected,
                     fumble_luck=actual - expected, fumble_luck_pts=(actual - expected) * value)


# --- pipeline ------------------------------------------------------------------------

def build_luck(games: pd.DataFrame, plays: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rec = season_records(team_games(games))
    fit = rec[rec["season"].isin(FIT_SEASONS)]
    k = fit_pythag_exponent(fit)
    slope = fit_wins_per_point(fit)
    value = recovery_value(plays)
    fum = add_fumble_luck(fumble_counts(plays), own_recovery_rate(plays), value)
    luck = rec.merge(fum, on=["season", "team"], how="left")
    luck = luck.assign(
        pythag_wins=luck["games"] * pythag_pct(luck["pf"], luck["pa"], k),
        margin_per_game=(luck["pf"] - luck["pa"]) / luck["games"],
        fumble_luck_pts_per_game=luck["fumble_luck_pts"] / luck["games"],
    )
    luck = luck.assign(
        pythag_luck=luck["wins"] - luck["pythag_wins"],
        postgame_luck=luck["wins"] - luck["postgame_exp_wins"],
        one_score_luck=luck["one_score_wins"] - 0.5 * luck["one_score_games"],
        fumble_luck_wins=slope * luck["fumble_luck_pts_per_game"] * luck["games"],
    )
    conv = {"pythag_exponent": k, "win_pct_per_point_per_game": slope,
            "fumble_recovery_value_pts": value, "fit_seasons": FIT_SEASONS}
    return add_luck_ranks(luck), conv


LUCK_COLS = ["pythag_luck", "postgame_luck", "one_score_luck", "fumble_luck"]


def add_luck_ranks(luck: pd.DataFrame) -> pd.DataFrame:
    """Rank 1 = luckiest in that season."""
    ranks = {f"{c}_rank": luck.groupby("season")[c].rank(ascending=False, method="min")
             for c in LUCK_COLS}
    return luck.assign(**ranks)


def main() -> None:
    games = pd.read_parquet(INTERIM / "games.parquet")
    plays = pd.read_parquet(INTERIM / "plays_scrimmage.parquet")
    luck, conv = build_luck(games, plays)
    luck.to_parquet(PROCESSED / "luck.parquet", index=False)
    (PROCESSED / "conversion.json").write_text(json.dumps(conv, indent=2))

    print(f"Pythagorean exponent k = {conv['pythag_exponent']:.2f} (fit on {FIT_SEASONS})")
    print(f"+1 point/game of margin = +{conv['win_pct_per_point_per_game']:.4f} win% "
          f"= {conv['win_pct_per_point_per_game'] * 12:.2f} wins over 12 games")
    print(f"A fumble recovery is worth {conv['fumble_recovery_value_pts']:.2f} points\n")
    vt = luck[luck["team"] == config.TEAM].set_index("season")
    n = luck.groupby("season")["team"].size().rename("fbs_teams")
    cols = ["games", "wins", "pythag_wins", "pythag_luck", "postgame_exp_wins", "postgame_luck",
            "one_score_games", "one_score_wins", "one_score_luck", "fumble_luck",
            "fumble_luck_pts_per_game", "fumble_luck_wins"]
    pd.set_option("display.width", 220)
    print(f"{config.TEAM}, FBS games (positive = luckier than expected):")
    print(vt[cols].round(2).to_string())
    print("\nRank among FBS teams (1 = luckiest):")
    print(vt[[f"{c}_rank" for c in LUCK_COLS]].join(n).astype(int).to_string())


if __name__ == "__main__":
    main()
