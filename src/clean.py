"""Stage 2: turn raw CFBD plays into an analysis-ready play table.

Usage:
    python -m src.clean

Outputs (data/interim/):
    plays_scrimmage.parquet  FBS-vs-FBS run/pass plays, every filter as a flag
    plays_clean.parquet      the analysis sample (all filters applied)
    games.parquet            all games 2022-2026 with an fbs_vs_fbs flag
    clean_audit.csv          rows removed at each step, per season
"""
import re

import numpy as np
import pandas as pd

from src import config
from src.raw import load_games, load_weekly

INTERIM = config.ROOT / "data" / "interim"

# --- play-type mapping ---------------------------------------------------
PASS_TYPES = {"Pass Reception", "Pass Completion", "Pass Incompletion", "Passing Touchdown",
              "Sack", "Interception", "Pass Interception Return",
              "Interception Return Touchdown", "Pass"}
RUSH_TYPES = {"Rush", "Rushing Touchdown"}
# These types mix runs, catches and sacks; the family comes from the play text.
TEXT_TYPES = {"Fumble", "Fumble Recovery (Own)", "Fumble Recovery (Opponent)",
              "Fumble Return Touchdown", "Safety"}
PASS_TEXT = re.compile(r"\bpass\b|\bsack|intercept", re.IGNORECASE)
RUSH_TEXT = re.compile(r"\brun\b|\brush\b|scramble|kneel", re.IGNORECASE)
KNEEL_TEXT = re.compile(r"kneel|takes a knee", re.IGNORECASE)
# Older play-by-play logs many kneels as "TEAM run for a loss of 2 yards".
TEAM_RUN_TEXT = re.compile(r"^\s*(?:\(\d+:\d+\)\s*)?TEAM run\b", re.IGNORECASE)
FUMBLE_TEXT = re.compile(r"fumble", re.IGNORECASE)
SPIKE_TEXT = re.compile(r"\bspike", re.IGNORECASE)

# --- garbage time ----------------------------------------------------------
# A play is garbage time when the pre-snap margin is strictly greater than the
# threshold for its quarter (Bill Connelly / CFBD definition; validated against
# CFBD's excludeGarbageTime play counts in stage 2). No garbage time in Q1.
GARBAGE_MARGIN = {2: 38, 3: 28, 4: 22}


def play_family(play_type: pd.Series, text: pd.Series) -> pd.Series:
    """'pass', 'rush', or NA (not a scrimmage run/pass play)."""
    text = text.fillna("")
    from_text = np.where(text.str.contains(PASS_TEXT), "pass",
                         np.where(text.str.contains(RUSH_TEXT), "rush", None))
    family = np.select([play_type.isin(PASS_TYPES), play_type.isin(RUSH_TYPES),
                        play_type.isin(TEXT_TYPES)],
                       ["pass", "rush", from_text], default=None)
    return pd.Series(family, index=play_type.index, dtype="string")


def is_kneel(text: pd.Series, yards_gained: pd.Series) -> pd.Series:
    """Explicit kneel text, or a TEAM run for a 0-5 yard loss without a fumble
    (how 2022-2024 play-by-play often records a kneel)."""
    text = text.fillna("")
    team_kneel = (text.str.contains(TEAM_RUN_TEXT) & yards_gained.between(-5, 0)
                  & ~text.str.contains(FUMBLE_TEXT))
    return text.str.contains(KNEEL_TEXT) | team_kneel


def is_spike(text: pd.Series) -> pd.Series:
    """Only detectable from 2025 on ("pass incomplete, Spike"). Earlier text
    writes a spike like any incompletion, so 2022-2024 spikes stay in."""
    return text.fillna("").str.contains(SPIKE_TEXT)


def order_plays(plays: pd.DataFrame) -> pd.DataFrame:
    """Game order. Drive/play number tracks the clock better than play id."""
    plays = plays.assign(_id=plays["id"].astype("int64"))
    return (plays.sort_values(["gameId", "driveNumber", "playNumber", "_id"])
                 .drop(columns="_id").reset_index(drop=True))


def add_presnap_score(plays: pd.DataFrame) -> pd.DataFrame:
    """CFBD scores are *after* the play (a TD row already counts the TD).
    The pre-snap score is the previous row's score in the same game.
    Expects plays already in game order."""
    offense_home = plays["offense"] == plays["home"]
    home_after = plays["offenseScore"].where(offense_home, plays["defenseScore"])
    away_after = plays["defenseScore"].where(offense_home, plays["offenseScore"])
    by_game = plays["gameId"]
    home_pre = home_after.groupby(by_game).shift(1, fill_value=0)
    away_pre = away_after.groupby(by_game).shift(1, fill_value=0)
    return plays.assign(
        offense_score_pre=home_pre.where(offense_home, away_pre),
        defense_score_pre=away_pre.where(offense_home, home_pre),
        margin_pre=(home_pre - away_pre).where(offense_home, away_pre - home_pre),
    )


def is_garbage_time(period: pd.Series, margin: pd.Series,
                    thresholds: dict[int, int] = GARBAGE_MARGIN) -> pd.Series:
    limit = period.map(thresholds)  # NaN for Q1 and OT -> never garbage
    return (margin.abs() > limit).fillna(False).astype(bool)


def field_zone(yards_to_goal: pd.Series) -> pd.Series:
    return pd.cut(yards_to_goal, bins=[0, 20, 50, 79, 100], right=True,
                  labels=["red_zone", "opp_territory", "own_territory", "own_deep"])


def distance_bucket(distance: pd.Series) -> pd.Series:
    return pd.cut(distance, bins=[0, 3, 7, np.inf], labels=["short", "medium", "long"])


def is_passing_down(down: pd.Series, distance: pd.Series) -> pd.Series:
    """Connelly's passing downs: 2nd and 8+, 3rd/4th and 5+. All others are
    standard downs."""
    return ((down == 2) & (distance >= 8)) | (down.isin([3, 4]) & (distance >= 5))


def score_state(margin: pd.Series) -> pd.Series:
    """Offense's perspective; 8 points = one score."""
    return pd.cut(margin, bins=[-np.inf, -9, -1, 0, 8, np.inf],
                  labels=["trail_9plus", "trail_1to8", "tied", "lead_1to8", "lead_9plus"])


def fbs_vs_fbs(games: pd.DataFrame) -> pd.Series:
    return (games["homeClassification"] == "fbs") & (games["awayClassification"] == "fbs")


def to_snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def add_features(plays: pd.DataFrame) -> pd.DataFrame:
    plays = add_presnap_score(order_plays(plays))
    return plays.assign(
        play_family=play_family(plays["playType"], plays["playText"]),
        is_kneel=is_kneel(plays["playText"], plays["yardsGained"]),
        is_spike=is_spike(plays["playText"]),
        is_overtime=plays["period"] > 4,
        valid_situation=plays["down"].between(1, 4) & plays["distance"].ge(1)
                        & plays["yardsToGoal"].between(1, 99),
        is_garbage=is_garbage_time(plays["period"], plays["margin_pre"]),
        field_zone=field_zone(plays["yardsToGoal"]),
        distance_bucket=distance_bucket(plays["distance"]),
        early_down=plays["down"].isin([1, 2]),
        passing_down=is_passing_down(plays["down"], plays["distance"]),
        score_state=score_state(plays["margin_pre"]),
    )


# Filters applied in order; the audit records rows removed by each.
FILTERS = [
    ("run_or_pass", lambda p: p["play_family"].notna()),
    ("not_kneel_or_spike", lambda p: ~(p["is_kneel"] | p["is_spike"])),
    ("regulation", lambda p: ~p["is_overtime"]),
    ("valid_down_distance", lambda p: p["valid_situation"]),
    ("not_garbage_time", lambda p: ~p["is_garbage"]),
]


def apply_filters(plays: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    counts = {"fbs_vs_fbs_rows": len(plays)}
    for name, keep in FILTERS:
        plays = plays[keep(plays)]
        counts[name] = len(plays)
    return plays, counts


def clean_season(year: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    games = load_games(year)
    plays = load_weekly("plays", year)
    fbs_ids = set(games.loc[fbs_vs_fbs(games), "id"])
    audit = {"season": year, "raw_rows": len(plays)}
    plays = add_features(plays[plays["gameId"].isin(fbs_ids)]).assign(season=year)
    scrimmage = plays[plays["play_family"].notna()]
    clean, counts = apply_filters(plays)
    return scrimmage, clean, audit | counts


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=to_snake).reset_index(drop=True)


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    scrimmage, clean, audits = [], [], []
    for year in config.SEASONS:
        s, c, a = clean_season(year)
        scrimmage.append(s), clean.append(c), audits.append(a)
    games = pd.concat([load_games(y) for y in config.SEASONS], ignore_index=True)
    finalize(pd.concat(scrimmage)).to_parquet(INTERIM / "plays_scrimmage.parquet", index=False)
    finalize(pd.concat(clean)).to_parquet(INTERIM / "plays_clean.parquet", index=False)
    finalize(games.assign(fbs_vs_fbs=fbs_vs_fbs(games))).to_parquet(INTERIM / "games.parquet", index=False)
    audit = pd.DataFrame(audits)
    audit.to_csv(INTERIM / "clean_audit.csv", index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
