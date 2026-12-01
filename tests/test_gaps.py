"""Tests for the gap table rules: situation partition, sign, decomposition, noise."""
import numpy as np
import pandas as pd
import pytest

from src.gaps import bootstrap_se, decompose, pts_lost, situation


def test_situations_are_exclusive_and_red_zone_wins():
    down = pd.Series([1, 2, 3, 4, 1, 3])
    ytg = pd.Series([75, 30, 40, 60, 20, 5])
    assert situation(down, ytg).tolist() == ["early_downs", "early_downs", "late_downs",
                                             "late_downs", "red_zone", "red_zone"]


def test_positive_means_costs_points_for_both_units():
    # Offense below average and defense allowing above average both cost points.
    assert pts_lost("offense", 0.05, 0.10, 20) == pytest.approx(1.0)
    assert pts_lost("defense", 0.15, 0.10, 20) == pytest.approx(1.0)
    # Better than average is negative (a strength).
    assert pts_lost("offense", 0.15, 0.10, 20) < 0
    assert pts_lost("defense", 0.05, 0.10, 20) < 0


def plays(success, ppa):
    return pd.DataFrame({"success": success, "ppa": ppa})


def test_decomposition_sums_exactly_to_raw_gap():
    rng = np.random.default_rng(1)
    team = plays(rng.random(300) < 0.38, rng.normal(0.0, 1.2, 300))
    league = plays(rng.random(3000) < 0.43, rng.normal(0.1, 1.2, 3000))
    parts = decompose(team, league)
    assert sum(parts.values()) == pytest.approx(team.ppa.mean() - league.ppa.mean())


def test_decomposition_attributes_to_the_right_part():
    league = plays([True, False], [1.0, -1.0])
    fewer_wins = plays([True, False, False, False], [1.0, -1.0, -1.0, -1.0])
    smaller_wins = plays([True, False], [0.5, -1.0])
    worse_losses = plays([True, False], [1.0, -2.0])
    assert decompose(fewer_wins, league)["explosiveness"] == 0
    assert decompose(fewer_wins, league)["failure_cost"] == 0
    assert decompose(smaller_wins, league)["success_rate"] == 0
    assert decompose(worse_losses, league)["success_rate"] == 0
    assert decompose(worse_losses, league)["failure_cost"] < 0


def test_bootstrap_se_is_zero_when_every_game_is_identical():
    df = pd.DataFrame({"game_id": [1, 1, 2, 2, 3, 3], "ppa": [0.5, -0.5] * 3})
    assert bootstrap_se(df) == pytest.approx(0.0)


def test_bootstrap_se_positive_when_games_differ():
    df = pd.DataFrame({"game_id": [1, 1, 2, 2], "ppa": [1.0, 1.0, -1.0, -1.0]})
    assert bootstrap_se(df) > 0


# --- opponent adjustment and additivity -------------------------------------------

from src.gaps import adjust_for_opponent, season_gaps  # noqa: E402


def test_adjust_for_opponent_removes_opponent_and_venue():
    fit = {"offense": pd.Series({"A": 0.2, "B": -0.1}),
           "defense": pd.Series({"A": -0.05, "B": 0.3}), "hfa": 0.02}
    plays = pd.DataFrame({"offense": ["A"], "defense": ["B"], "hfa": [1], "y": [0.5]})
    out = adjust_for_opponent(plays, fit)
    assert out["adj_offense"].iloc[0] == pytest.approx(0.5 - 0.3 - 0.02)   # A's offense vs B's soft D
    assert out["adj_defense"].iloc[0] == pytest.approx(0.5 - 0.2 - 0.02)   # B's defense vs A's good O


def synthetic_season(seed=0):
    """4 teams, round robin; every team has the same number of plays in every
    cell, so play mix is identical across teams."""
    rng = np.random.default_rng(seed)
    teams, rows, gid = ["Virginia Tech", "B", "C", "D"], [], 0
    cells = [(d, ytg, fam) for d, ytg in [(1, 60), (3, 60), (1, 10)] for fam in ("rush", "pass")]
    for i, home in enumerate(teams):
        for away in teams[i + 1:]:
            gid += 1
            for off, dfn in [(home, away), (away, home)]:
                for down, ytg, fam in cells:
                    for _ in range(3):
                        ppa = rng.normal(0.1 if off == "Virginia Tech" else 0.0, 1)
                        rows.append({"season": 2026, "game_id": gid, "offense": off, "defense": dfn,
                                     "down": down, "yards_to_goal": ytg, "play_family": fam,
                                     "ppa": ppa, "success": ppa > 0, "hfa": 0,
                                     "offense_conference": "ACC", "defense_conference": "ACC"})
    return pd.DataFrame(rows)


def test_cells_plus_mix_equal_total_and_mix_is_zero_for_identical_play_mix():
    gaps = season_gaps(synthetic_season())
    for unit in ("offense", "defense"):
        g = gaps[gaps.unit == unit].set_index("row_type")
        cells = gaps[(gaps.unit == unit) & (gaps.row_type == "cell")]
        assert g.loc["mix", "pts_lost_per_game"] == pytest.approx(0, abs=1e-9)
        assert cells.pts_lost_per_game.sum() == pytest.approx(g.loc["total", "pts_lost_per_game"])


def test_decomposition_parts_sum_to_cell_points():
    cells = season_gaps(synthetic_season()).query("row_type == 'cell'")
    parts = cells[["from_success_rate", "from_explosiveness", "from_failure_cost"]].sum(axis=1)
    assert np.allclose(parts, cells["pts_lost_per_game"])
