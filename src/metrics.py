"""Stage 3: team-season efficiency metrics with FBS/ACC ranks and opponent adjustment.

Usage:
    python -m src.metrics

Output: data/processed/team_metrics.parquet, one row per
    (season, team, unit, family, metric) with raw and opponent-adjusted values
    and their FBS and ACC ranks (rank 1 = best; for defense, lowest value is best).

Metrics:
    success_rate   share of plays gaining >=50% of distance on 1st down, >=70% on
                   2nd, 100% on 3rd/4th; turnovers are never successes
    epa_per_play   mean CFBD `ppa` (expected points added)
    explosiveness  mean `ppa` on successful plays only (Connelly's IsoPPP):
                   how big the wins are when the offense wins
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from src import config

INTERIM = config.ROOT / "data" / "interim"
PROCESSED = config.ROOT / "data" / "processed"

TURNOVER_TYPES = {"Interception", "Pass Interception Return", "Interception Return Touchdown",
                  "Fumble Recovery (Opponent)", "Fumble Return Touchdown"}
SUCCESS_SHARE = {1: 0.5, 2: 0.7, 3: 1.0, 4: 1.0}
METRICS = ["success_rate", "epa_per_play", "explosiveness"]
FAMILIES = ["all", "rush", "pass"]
ALPHA_GRID = [10, 50, 100, 200, 400, 800, 1600, 3200]


# --- play-level definitions ------------------------------------------------------

def is_turnover(play_type: pd.Series) -> pd.Series:
    return play_type.isin(TURNOVER_TYPES)


def is_success(down: pd.Series, distance: pd.Series, yards_gained: pd.Series,
               turnover: pd.Series) -> pd.Series:
    """Yardage-based success. Turnovers are excluded explicitly because their
    `yards_gained` can include the return (96% of pick-sixes would 'succeed')."""
    needed = distance * down.map(SUCCESS_SHARE)
    return (yards_gained >= needed) & ~turnover


def add_play_columns(plays: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Success, turnover, and home-field sign (+1 offense home, -1 away, 0 neutral)."""
    neutral = plays["game_id"].map(games.set_index("id")["neutral_site"]).fillna(False)
    home_sign = np.where(plays["offense"] == plays["home"], 1, -1)
    turnover = is_turnover(plays["play_type"])
    return plays.assign(
        turnover=turnover,
        success=is_success(plays["down"], plays["distance"], plays["yards_gained"], turnover),
        hfa=np.where(neutral.astype(bool), 0, home_sign),
    )


def metric_target(plays: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Rows and target column ('y') that define each metric."""
    if metric == "success_rate":
        return plays.assign(y=plays["success"].astype(float))
    has_ppa = plays[plays["ppa"].notna()]
    if metric == "epa_per_play":
        return has_ppa.assign(y=has_ppa["ppa"])
    if metric == "explosiveness":
        wins = has_ppa[has_ppa["success"]]
        return wins.assign(y=wins["ppa"])
    raise ValueError(metric)


def family_subset(plays: pd.DataFrame, family: str) -> pd.DataFrame:
    return plays if family == "all" else plays[plays["play_family"] == family]


# --- raw team metrics --------------------------------------------------------------

def raw_values(data: pd.DataFrame) -> pd.DataFrame:
    """Unadjusted mean of the target, for each team as offense and as defense."""
    frames = []
    for unit in ("offense", "defense"):
        g = data.groupby(unit)["y"].agg(["mean", "size"])
        frames.append(g.rename(columns={"mean": "raw", "size": "n_plays"})
                       .rename_axis("team").reset_index().assign(unit=unit))
    return pd.concat(frames, ignore_index=True)


# --- opponent adjustment -------------------------------------------------------------

def design_matrix(data: pd.DataFrame, teams: list[str]) -> sparse.csr_matrix:
    """[offense one-hot | defense one-hot | home-field sign], sparse."""
    idx = {t: i for i, t in enumerate(teams)}
    n, k = len(data), len(teams)
    rows = np.arange(n)
    off = sparse.csr_matrix((np.ones(n), (rows, data["offense"].map(idx))), shape=(n, k))
    dfn = sparse.csr_matrix((np.ones(n), (rows, data["defense"].map(idx))), shape=(n, k))
    hfa = sparse.csr_matrix(data["hfa"].to_numpy(dtype=float).reshape(-1, 1))
    return sparse.hstack([off, dfn, hfa]).tocsr()


def fit_components(data: pd.DataFrame, alpha: float) -> dict:
    """Ridge fit of y ~ offense + defense + home field. Returns the intercept,
    each team's offense and defense effect (vs. average), and the home-field
    effect per unit of `hfa`."""
    teams = sorted(set(data["offense"]) | set(data["defense"]))
    model = Ridge(alpha=alpha).fit(design_matrix(data, teams), data["y"])
    k = len(teams)
    return {"intercept": float(model.intercept_),
            "offense": pd.Series(model.coef_[:k], index=teams),
            "defense": pd.Series(model.coef_[k:2 * k], index=teams),
            "hfa": float(model.coef_[2 * k])}


def fit_adjusted(data: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Each team's expected value vs. an average opponent at a neutral site:
    intercept + the team's offense (or defense) coefficient."""
    fit = fit_components(data, alpha)
    return pd.concat([
        pd.DataFrame({"team": fit[u].index, "unit": u, "adj": fit["intercept"] + fit[u].values})
        for u in ("offense", "defense")
    ], ignore_index=True)


def cv_error(data: pd.DataFrame, alpha: float, folds: int = 5) -> float:
    """Mean squared error on held-out *games* (not plays: plays from one game
    are correlated, so splitting by play would leak information)."""
    teams = sorted(set(data["offense"]) | set(data["defense"]))
    X, y = design_matrix(data, teams), data["y"].to_numpy()
    errors = []
    for train, test in GroupKFold(n_splits=folds).split(X, y, groups=data["game_id"]):
        model = Ridge(alpha=alpha).fit(X[train], y[train])
        errors.append(np.mean((model.predict(X[test]) - y[test]) ** 2))
    return float(np.mean(errors))


def choose_alpha(data: pd.DataFrame, grid=ALPHA_GRID) -> tuple[float, pd.Series]:
    curve = pd.Series({a: cv_error(data, a) for a in grid}, name="cv_mse")
    return float(curve.idxmin()), curve


# --- ranks -------------------------------------------------------------------------------

RANK_KEYS = ["season", "metric", "family", "unit"]


def add_ranks(df: pd.DataFrame, value: str, keys: list[str] = RANK_KEYS,
              conference: str = config.CONFERENCE) -> pd.DataFrame:
    """Rank 1 = best within each group of `keys`. Defensive values are negated
    first, so 'higher is better' holds for every row (a defense allowing less
    EPA is better)."""
    better = df[value].where(df["unit"] == "offense", -df[value])
    groups = [df[k] for k in keys]
    fbs = better.groupby(groups).rank(ascending=False, method="min")
    conf = better.where(df["conference"] == conference).groupby(groups).rank(
        ascending=False, method="min")
    return df.assign(**{f"{value}_fbs_rank": fbs, f"{value}_acc_rank": conf})


def team_conferences(plays: pd.DataFrame) -> pd.Series:
    return plays.groupby("offense")["offense_conference"].agg(lambda s: s.mode().iloc[0])


# --- pipeline --------------------------------------------------------------------------

def season_metrics(plays: pd.DataFrame, alphas: dict[str, float]) -> pd.DataFrame:
    season = int(plays["season"].iloc[0])
    conf = team_conferences(plays)
    out = []
    for metric in METRICS:
        target = metric_target(plays, metric)
        for family in FAMILIES:
            data = family_subset(target, family)
            merged = raw_values(data).merge(fit_adjusted(data, alphas[metric]),
                                            on=["team", "unit"])
            out.append(merged.assign(season=season, metric=metric, family=family))
    df = pd.concat(out, ignore_index=True)
    df["conference"] = df["team"].map(conf)
    return add_ranks(add_ranks(df, "raw"), "adj")


def load_plays() -> pd.DataFrame:
    plays = pd.read_parquet(INTERIM / "plays_clean.parquet")
    games = pd.read_parquet(INTERIM / "games.parquet")
    return add_play_columns(plays, games)


def select_alphas(plays: pd.DataFrame, season: int = 2025) -> dict[str, float]:
    """Pick the ridge penalty per metric by game-grouped CV on one full season."""
    alphas = {}
    for metric in METRICS:
        data = metric_target(plays[plays["season"] == season], metric)
        alphas[metric], curve = choose_alpha(data)
        best = curve.min()
        print(f"{metric:14s} alpha={alphas[metric]:<6g} CV MSE by alpha: "
              + " ".join(f"{a}:{(v / best - 1) * 100:+.2f}%" for a, v in curve.items()))
    return alphas


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    plays = load_plays()
    print("Ridge penalty (alpha) chosen by 5-fold CV over games, 2025 season;")
    print("numbers are % worse than the best alpha:")
    alphas = select_alphas(plays)
    metrics = pd.concat([season_metrics(plays[plays["season"] == y], alphas)
                         for y in config.SEASONS], ignore_index=True)
    cols = ["season", "team", "conference", "unit", "family", "metric", "n_plays",
            "raw", "raw_fbs_rank", "raw_acc_rank", "adj", "adj_fbs_rank", "adj_acc_rank"]
    metrics[cols].to_parquet(PROCESSED / "team_metrics.parquet", index=False)
    print(f"\nWrote {len(metrics):,} rows to data/processed/team_metrics.parquet")


if __name__ == "__main__":
    main()
