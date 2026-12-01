"""Stage 4b: did a team change during the season? Early (Sep-Oct) vs. late (Nov+).

Usage:
    python -m src.split

Why a fixed calendar split: choosing the split point *after* seeing which games
went badly (e.g. "VT's last 4") finds a dramatic swing for almost any team.
A rule fixed in advance, applied to every team, avoids that. Regular-season
games before Nov 1 are "early"; Nov 1 onward are "late". Postseason is excluded.

Two checks decide whether a swing is real:
  1. Exact permutation test: of all ways to pick n_late of the team's games,
     what share look at least this much worse than the rest? (One-sided.)
  2. Base rate: where does the swing rank among every FBS team-season 2022-2026?

Points per game use the same opponent-adjusted plays and benchmark as the
stage 4 `total` rows, so a team's game points average to its season gap.

Output: data/processed/season_split.parquet (every team-season, unit, family)
"""
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

from src import config
from src.gaps import SIGN, UNITS, prepare
from src.metrics import PROCESSED, load_plays

LATE_START = (11, 1)  # month, day
MAX_EXACT = 50_000    # beyond this many combinations, sample instead


def stretch(start_date: pd.Series, season_type: pd.Series) -> pd.Series:
    """'early' / 'late' for regular-season games, NA for postseason."""
    when = pd.to_datetime(start_date, utc=True).dt.tz_convert("US/Eastern")
    late = (when.dt.month > LATE_START[0]) | (
        (when.dt.month == LATE_START[0]) & (when.dt.day >= LATE_START[1]))
    out = pd.Series(np.where(late, "late", "early"), index=start_date.index, dtype="string")
    return out.where(season_type == "regular")


def game_points(data: pd.DataFrame) -> pd.DataFrame:
    """Points lost per game vs. the average FBS team, for every team, game,
    unit and family. Positive = cost. Sums over a team's plays of
    sign * (adjusted EPA - league mean)."""
    frames = []
    for unit in UNITS:
        col = f"adj_{unit}"
        pts = SIGN[unit] * (data[col] - data[col].mean())
        frames.append(data.assign(team=data[unit], unit=unit, pts=pts)
                          .groupby(["team", "game_id", "unit", "play_family"], as_index=False)["pts"].sum())
    out = pd.concat(frames, ignore_index=True)
    total = out.groupby(["team", "game_id", "unit"], as_index=False)["pts"].sum().assign(play_family="all")
    return pd.concat([out, total], ignore_index=True)


def permutation_p(values: np.ndarray, late: np.ndarray, seed: int = 0) -> float:
    """One-sided p-value: share of ways to label len(late) games as 'late' with
    a late-minus-early mean at least as large as observed. Exact when feasible."""
    n, k = len(values), int(late.sum())
    if k == 0 or k == n:
        return np.nan
    observed = values[late].mean() - values[~late].mean()
    total = values.sum()

    def stat(idx):
        s = values[list(idx)].sum()
        return s / k - (total - s) / (n - k)

    if comb(n, k) <= MAX_EXACT:
        stats = np.array([stat(c) for c in combinations(range(n), k)])
    else:
        rng = np.random.default_rng(seed)
        stats = np.array([stat(rng.choice(n, k, replace=False)) for _ in range(MAX_EXACT)])
    return float(np.mean(stats >= observed - 1e-12))


def swings(gp: pd.DataFrame) -> pd.DataFrame:
    """Per team, unit, family: early and late points lost per game, the swing
    (late - early; positive = got worse) and its permutation p-value."""
    rows = []
    for (team, unit, fam), g in gp.dropna(subset=["stretch"]).groupby(["team", "unit", "play_family"]):
        late = (g["stretch"] == "late").to_numpy()
        vals = g["pts"].to_numpy()
        rows.append({"team": team, "unit": unit, "family": fam,
                     "games_early": int((~late).sum()), "games_late": int(late.sum()),
                     "pts_early": vals[~late].mean() if (~late).any() else np.nan,
                     "pts_late": vals[late].mean() if late.any() else np.nan,
                     "p_value": permutation_p(vals, late)})
    out = pd.DataFrame(rows)
    return out.assign(swing=out["pts_late"] - out["pts_early"])


def season_split(plays: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    data = prepare(plays)
    gp = game_points(data)
    g = games.set_index("id")
    gp["stretch"] = stretch(gp["game_id"].map(g["start_date"]), gp["game_id"].map(g["season_type"]))
    return swings(gp).assign(season=int(plays["season"].iloc[0]))


def add_base_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Compare each swing with all team-seasons (same unit and family) that have
    3+ games in both stretches.
    swing_percentile: 1.0 = the biggest late-season decline.
    base_rate_p: share of team-seasons with a swing at least this large, an
    empirical p-value against 'a typical FBS season' (it includes real-world
    causes like injuries, so it is stricter than the permutation test)."""
    ok = (df["games_early"] >= 3) & (df["games_late"] >= 3)
    by = df[ok].groupby(["unit", "family"])["swing"]
    return df.assign(swing_percentile=by.rank(pct=True),
                     base_rate_p=by.rank(ascending=False, method="max", pct=True))


def main() -> None:
    plays = load_plays()
    games = pd.read_parquet(config.ROOT / "data" / "interim" / "games.parquet")
    df = add_base_rate(pd.concat([season_split(plays[plays["season"] == y], games)
                                  for y in config.SEASONS], ignore_index=True))
    df.to_parquet(PROCESSED / "season_split.parquet", index=False)

    season = max(config.SEASONS)
    vt = df[(df["team"] == config.TEAM) & (df["season"] == season)]
    cols = ["unit", "family", "games_early", "games_late", "pts_early", "pts_late",
            "swing", "p_value", "swing_percentile"]
    pd.set_option("display.width", 200)
    print(f"{config.TEAM} {season}: points lost per game, Sep-Oct vs. Nov "
          "(positive = costs VT; swing > 0 = got worse)\n")
    print(vt[cols].round(3).to_string(index=False))
    n = df[(df["unit"] == "offense") & (df["family"] == "all")]["swing_percentile"].notna().sum()
    print(f"\nswing_percentile is relative to {n} FBS team-seasons, 2022-{season}.")


if __name__ == "__main__":
    main()
