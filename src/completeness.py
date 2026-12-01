"""Rules for when data is final enough to cache permanently.

These decide what goes into data/raw/, so they are tested in tests/.
"""
import pandas as pd

from src.config import FINAL_GRACE_DAYS

SEASON_TYPES = ("regular", "postseason")


def game_is_final(games: pd.DataFrame, now: pd.Timestamp,
                  grace_days: int = FINAL_GRACE_DAYS) -> pd.Series:
    """True if the game is completed, or was scheduled long enough ago that it
    will never be played (cancelled/postponed)."""
    start = pd.to_datetime(games["startDate"], utc=True)
    completed = games["completed"].fillna(False).astype(bool)
    return completed | (start < now - pd.Timedelta(days=grace_days))


def final_weeks(games: pd.DataFrame, now: pd.Timestamp) -> list[tuple[str, int]]:
    """(seasonType, week) pairs in which every game is final."""
    games = games[games["seasonType"].isin(SEASON_TYPES)]
    final = game_is_final(games, now)
    by_week = final.groupby([games["seasonType"], games["week"]]).all()
    return sorted((st, int(wk)) for (st, wk), ok in by_week.items() if ok)


def season_is_final(games: pd.DataFrame, year: int, now: pd.Timestamp) -> bool:
    """A season is final once bowls/CFP are over (Feb 1 next year) and every
    listed game is final. The date guard matters: before bowl matchups are
    announced, the games list can look 'complete' while missing the postseason."""
    if now < pd.Timestamp(year=year + 1, month=2, day=1, tz="UTC"):
        return False
    return bool(game_is_final(games, now).all())
