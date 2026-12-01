"""Tests for the season-split rules and the permutation test."""
import numpy as np
import pandas as pd
import pytest

from src.split import game_points, permutation_p, stretch


def test_stretch_uses_eastern_calendar_and_skips_postseason():
    dates = pd.Series(["2026-10-31T23:30:00Z",   # Oct 31, 7:30pm ET -> early
                       "2026-11-01T03:30:00Z",   # Oct 31, 11:30pm ET -> early
                       "2026-11-01T17:00:00Z",   # Nov 1 -> late
                       "2026-12-20T17:00:00Z"])  # bowl
    types = pd.Series(["regular", "regular", "regular", "postseason"])
    out = stretch(dates, types)
    assert out.tolist()[:3] == ["early", "early", "late"]
    assert pd.isna(out.iloc[3])


def test_permutation_p_is_one_over_combinations_for_the_most_extreme_split():
    # Late games are the 4 worst of 11: only 1 of C(11,4)=330 splits is as extreme.
    values = np.array([0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13], dtype=float)
    late = np.array([False] * 7 + [True] * 4)
    assert permutation_p(values, late) == pytest.approx(1 / 330)


def test_permutation_p_is_large_when_late_games_are_typical():
    # Late games average 3.0, exactly like the early games.
    values = np.array([1, 5, 3, 3, 2, 4, 3, 3, 1, 5, 3], dtype=float)
    late = np.array([True] * 4 + [False] * 7)
    assert permutation_p(values, late) > 0.3


def test_permutation_p_nan_without_both_stretches():
    assert np.isnan(permutation_p(np.array([1.0, 2.0]), np.array([False, False])))


def test_game_points_average_to_the_season_gap():
    # Two teams, two games; team A's offense is +1 EPA/play better than the mean.
    data = pd.DataFrame({
        "game_id": [1, 1, 2, 2], "offense": ["A", "B", "A", "B"], "defense": ["B", "A", "B", "A"],
        "play_family": ["pass"] * 4,
        "adj_offense": [1.0, -1.0, 1.0, -1.0], "adj_defense": [1.0, -1.0, 1.0, -1.0]})
    gp = game_points(data)
    a_off = gp[(gp.team == "A") & (gp.unit == "offense") & (gp.play_family == "all")]
    assert a_off["pts"].tolist() == [-1.0, -1.0]  # better than average = negative cost
    b_def = gp[(gp.team == "B") & (gp.unit == "defense") & (gp.play_family == "all")]
    assert b_def["pts"].tolist() == [1.0, 1.0]    # B's defense allowed A's +1 = cost


def test_base_rate_p_is_share_of_team_seasons_with_at_least_this_swing():
    from src.split import add_base_rate
    df = pd.DataFrame({"unit": "offense", "family": "pass", "games_early": 7, "games_late": 4,
                       "swing": [10.0, 5.0, 1.0, -2.0]})
    out = add_base_rate(df)
    assert out["base_rate_p"].tolist() == [0.25, 0.5, 0.75, 1.0]
    assert out["swing_percentile"].tolist() == [1.0, 0.75, 0.5, 0.25]
