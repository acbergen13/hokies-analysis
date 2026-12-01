"""Stage 1 sanity checks on data/raw/. Reads only cached files; no API calls."""
import pandas as pd

from src import config

NULL_COLS = ["ppa", "down", "distance", "yardsToGoal", "playType",
             "offenseScore", "defenseScore", "clock_minutes", "period"]


def load_games(year: int) -> pd.DataFrame:
    final = config.DATA_RAW / "games" / f"games_{year}.parquet"
    partial = config.DATA_RAW / "games" / f"games_{year}_partial.parquet"
    return pd.read_parquet(final if final.exists() else partial)


def load_weekly(name: str, year: int) -> pd.DataFrame:
    files = sorted((config.DATA_RAW / name).glob(f"{name}_{year}_*.parquet"))
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fbs_vs_fbs(games: pd.DataFrame) -> pd.DataFrame:
    both = (games["homeClassification"] == "fbs") & (games["awayClassification"] == "fbs")
    return games[both]


def season_counts(year: int) -> dict:
    games, plays, drives = load_games(year), load_weekly("plays", year), load_weekly("drives", year)
    fbs = fbs_vs_fbs(games[games["completed"].fillna(False).astype(bool)])
    plays_per_game = plays.groupby("gameId").size()
    fbs_plays = plays_per_game.reindex(fbs["id"])
    teams = pd.read_parquet(config.DATA_RAW / "teams" / f"fbs_teams_{year}.parquet")
    return {
        "season": year,
        "fbs_teams": len(teams),
        "games_listed": len(games),
        "games_completed": int(games["completed"].fillna(False).sum()),
        "fbs_v_fbs_done": len(fbs),
        "weeks_cached": len(list((config.DATA_RAW / "plays").glob(f"plays_{year}_*"))),
        "plays": len(plays),
        "drives": len(drives),
        "median_plays_per_fbs_game": float(fbs_plays.median()),
        "fbs_games_missing_plays": int(fbs_plays.isna().sum()),
    }


def null_rates(year: int) -> pd.Series:
    plays = load_weekly("plays", year)
    cols = [c for c in NULL_COLS if c in plays.columns]
    rates = plays[cols].isna().mean().mul(100).round(1)
    rates.name = year
    return rates


def scores_from_plays(plays: pd.DataFrame) -> pd.Series:
    """Highest score each team reaches across the game's play rows."""
    off = plays[["offense", "offenseScore"]].set_axis(["team", "score"], axis=1)
    dfn = plays[["defense", "defenseScore"]].set_axis(["team", "score"], axis=1)
    return pd.concat([off, dfn]).groupby("team")["score"].max()


def scores_from_drives(drives: pd.DataFrame) -> pd.Series:
    off = drives[["offense", "endOffenseScore"]].set_axis(["team", "score"], axis=1)
    dfn = drives[["defense", "endDefenseScore"]].set_axis(["team", "score"], axis=1)
    return pd.concat([off, dfn]).groupby("team")["score"].max()


def vt_spot_check(year: int = 2026) -> pd.DataFrame:
    games = load_games(year)
    vt = games[((games["homeTeam"] == config.TEAM) | (games["awayTeam"] == config.TEAM))
               & games["completed"].fillna(False).astype(bool)].sort_values("startDate")
    game = vt.iloc[-1]
    plays = load_weekly("plays", year).query("gameId == @game.id")
    drives = load_weekly("drives", year).query("gameId == @game.id")
    from_plays, from_drives = scores_from_plays(plays), scores_from_drives(drives)
    print(f"\nVT spot check: {year} week {game.week}, {game.startDate[:10]}: "
          f"{game.awayTeam} at {game.homeTeam} (game id {game.id}, {len(plays)} plays)")
    rows = []
    for side in ("home", "away"):
        team = game[f"{side}Team"]
        rows.append({"team": team, "games_endpoint": game[f"{side}Points"],
                     "max_score_in_plays": from_plays.get(team),
                     "max_score_in_drives": from_drives.get(team)})
    return pd.DataFrame(rows)


def run_checks() -> None:
    pd.set_option("display.width", 160)
    years = list(config.SEASONS)
    print("\n=== Row counts per season ===")
    print(pd.DataFrame([season_counts(y) for y in years]).to_string(index=False))
    print("\n=== Null rate (%) in plays, by season ===")
    print(pd.concat([null_rates(y) for y in years], axis=1).to_string())
    print(vt_spot_check(2026).to_string(index=False))
