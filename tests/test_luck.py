"""Tests for the luck measures and the points-to-wins conversion."""
import numpy as np
import pandas as pd
import pytest

from src.luck import (add_fumble_luck, fit_pythag_exponent, fit_wins_per_point, fumble_counts,
                      pythag_pct, season_records, team_games)


def games_frame(rows):
    cols = ["season", "id", "home_team", "away_team", "home_conference", "away_conference",
            "home_points", "away_points", "home_postgame_win_probability",
            "away_postgame_win_probability", "completed", "fbs_vs_fbs"]
    return pd.DataFrame(rows, columns=cols)


def test_team_games_uses_only_completed_fbs_vs_fbs_games():
    g = games_frame([
        (2026, 1, "A", "B", "ACC", "ACC", 21, 14, 0.8, 0.2, True, True),
        (2026, 2, "A", "FCS U", "ACC", None, 70, 0, 1.0, 0.0, True, False),   # vs FCS
        (2026, 3, "A", "C", "ACC", "SEC", None, None, None, None, False, True),  # unplayed
    ])
    tg = team_games(g)
    assert len(tg) == 2 and set(tg["game_id"]) == {1}
    a = tg[tg.team == "A"].iloc[0]
    assert (a.pf, a.pa, a.margin, a.win) == (21, 14, 7, 1.0)


def test_one_score_is_eight_points_or_fewer_and_missing_win_prob_counts_result():
    g = games_frame([
        (2026, 1, "A", "B", "ACC", "ACC", 28, 20, 0.6, 0.4, True, True),     # 8 -> one score
        (2026, 2, "A", "C", "ACC", "ACC", 30, 21, None, None, True, True),   # 9 -> not; no WP
    ])
    rec = season_records(team_games(g)).set_index("team")
    assert rec.loc["A", "one_score_games"] == 1 and rec.loc["A", "one_score_wins"] == 1
    assert rec.loc["A", "postgame_exp_wins"] == pytest.approx(0.6 + 1.0)


def test_pythag_basics():
    assert pythag_pct(30, 30, 2.5) == pytest.approx(0.5)
    assert pythag_pct(30, 20, 2.5) > 0.5
    assert pythag_pct(30, 20, 3.0) > pythag_pct(30, 20, 2.0)  # higher k = more decisive


def test_fit_pythag_exponent_recovers_known_value():
    rng = np.random.default_rng(0)
    pf, pa = rng.uniform(15, 45, 400), rng.uniform(15, 45, 400)
    rec = pd.DataFrame({"pf": pf, "pa": pa, "games": 1.0, "wins": pythag_pct(pf, pa, 2.7)})
    assert fit_pythag_exponent(rec) == pytest.approx(2.7, abs=0.01)


def test_fit_wins_per_point_is_the_slope():
    rec = pd.DataFrame({"pf": [30.0, 20.0, 25.0], "pa": [20.0, 30.0, 25.0], "games": 1.0,
                        "wins": [0.8, 0.2, 0.5]})  # win% = 0.5 + 0.03 * margin
    assert fit_wins_per_point(rec) == pytest.approx(0.03)


def test_fumble_counts_credit_the_right_team():
    plays = pd.DataFrame({
        "season": 2026, "offense": ["A", "A", "B", "A"], "defense": ["B", "B", "A", "B"],
        "play_type": ["Fumble Recovery (Own)", "Fumble Recovery (Opponent)",
                      "Fumble Return Touchdown", "Fumble"]})  # last: out of bounds, excluded
    fc = fumble_counts(plays).set_index("team")
    # A recovered B's fumble (the return TD), so A's opp_recovered is 1.
    assert fc.loc["A", ["own_fumbles", "own_recovered", "opp_fumbles", "opp_recovered"]].tolist() == [2, 1, 1, 1]
    assert fc.loc["B", ["own_fumbles", "own_recovered", "opp_fumbles", "opp_recovered"]].tolist() == [1, 0, 2, 1]


def test_fumble_luck_uses_league_own_recovery_rate_not_fifty_percent():
    fc = pd.DataFrame({"season": [2026], "team": ["A"], "own_fumbles": [10], "own_recovered": [6],
                       "opp_fumbles": [10], "opp_recovered": [4]})
    out = add_fumble_luck(fc, pd.Series({2026: 0.6}), value=4.0).iloc[0]
    # expected = 0.6*10 + 0.4*10 = 10; actual = 10 -> exactly average luck
    assert out.expected_recoveries == pytest.approx(10.0)
    assert out.fumble_luck == pytest.approx(0.0) and out.fumble_luck_pts == pytest.approx(0.0)
