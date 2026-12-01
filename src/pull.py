"""Stage 1: pull raw CFBD data for 2022-2026 into data/raw/ as Parquet.

Usage:
    python -m src.pull            # pull anything missing, then run sanity checks
    python -m src.pull --check    # sanity checks only (no API calls)

Layout:
    data/raw/reference/conferences.parquet, play_types.parquet
    data/raw/teams/fbs_teams_{year}.parquet
    data/raw/games/games_{year}.parquet           (or games_{year}_partial.parquet)
    data/raw/plays/plays_{year}_{seasonType}_w{week:02d}.parquet
    data/raw/drives/drives_{year}_{seasonType}_w{week:02d}.parquet
    data/raw/ratings/sp_{year}.parquet             (final seasons only)
"""
import argparse

import pandas as pd

from src import config
from src.cfbd_api import CFBDError, cached_pull, get_json, make_session, to_frame, write_parquet
from src.completeness import final_weeks, season_is_final

WEEKLY = {"plays": "/plays", "drives": "/drives"}


def raw_path(*parts: str):
    return config.DATA_RAW.joinpath(*parts)


def games_path(year: int, partial: bool = False):
    return raw_path("games", f"games_{year}{'_partial' if partial else ''}.parquet")


def weekly_path(name: str, year: int, season_type: str, week: int):
    return raw_path(name, f"{name}_{year}_{season_type}_w{week:02d}.parquet")


def ensure_quota(session, needed: int) -> None:
    """Stop before starting a pull that would exhaust the monthly quota."""
    info = get_json(session, "/info")
    remaining, limit = info.get("remainingCalls"), info.get("monthlyLimit")
    print(f"API quota: {remaining} of {limit} calls remaining this month; "
          f"this step needs ~{needed}")
    if remaining is not None and remaining < needed + 10:
        raise CFBDError("Not enough API quota remaining; try after the monthly reset.")


def pull_reference(session) -> None:
    cached_pull(session, "/conferences", None, raw_path("reference", "conferences.parquet"))
    cached_pull(session, "/plays/types", None, raw_path("reference", "play_types.parquet"))


def pull_teams(session, year: int) -> None:
    cached_pull(session, "/teams/fbs", {"year": year},
                raw_path("teams", f"fbs_teams_{year}.parquet"))


def pull_games(session, year: int, now: pd.Timestamp) -> pd.DataFrame:
    """Final seasons are cached once; an in-progress season is re-pulled into
    a clearly labelled _partial snapshot each run."""
    final_file = games_path(year)
    if final_file.exists():
        return pd.read_parquet(final_file)
    params = {"year": year, "seasonType": "both", "classification": "fbs"}
    games = to_frame(get_json(session, "/games", params))
    if season_is_final(games, year, now):
        write_parquet(games, final_file)
        games_path(year, partial=True).unlink(missing_ok=True)
    else:
        write_parquet(games, games_path(year, partial=True))
    return games


def pull_sp(session, year: int) -> None:
    """SP+ ratings, used to validate the opponent adjustment. Only for final
    seasons: in-season ratings change weekly and must not be frozen in cache."""
    if games_path(year).exists():
        cached_pull(session, "/ratings/sp", {"year": year},
                    raw_path("ratings", f"sp_{year}.parquet"))


def missing_weekly(year: int, games: pd.DataFrame, now: pd.Timestamp):
    """(name, season_type, week) for every final week not yet cached."""
    return [(name, st, wk)
            for st, wk in final_weeks(games, now)
            for name in WEEKLY
            if not weekly_path(name, year, st, wk).exists()]


def pull_weekly(session, year: int, todo) -> None:
    for name, season_type, week in todo:
        params = {"year": year, "week": week, "seasonType": season_type,
                  "classification": "fbs"}
        df = cached_pull(session, WEEKLY[name], params, weekly_path(name, year, season_type, week))
        print(f"  {name} {year} {season_type} wk{week:02d}: {len(df):,} rows")


def run_pull(now: pd.Timestamp) -> None:
    session = make_session()
    ensure_quota(session, needed=2 + 3 * len(config.SEASONS))
    pull_reference(session)
    games_by_year = {}
    for year in config.SEASONS:
        pull_teams(session, year)
        games_by_year[year] = pull_games(session, year, now)
        pull_sp(session, year)
    todo = {y: missing_weekly(y, g, now) for y, g in games_by_year.items()}
    ensure_quota(session, needed=sum(len(t) for t in todo.values()))
    for year, items in todo.items():
        print(f"{year}: {len(items)} weekly files to pull")
        pull_weekly(session, year, items)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only run sanity checks")
    args = parser.parse_args()
    if not args.check:
        run_pull(pd.Timestamp.now(tz="UTC"))
    from src.checks import run_checks
    run_checks()


if __name__ == "__main__":
    main()
