"""Tests for metric definitions, ranking direction, and the opponent adjustment."""
import numpy as np
import pandas as pd

from src.metrics import add_ranks, fit_adjusted, is_success, is_turnover, metric_target


def s(values):
    return pd.Series(values)


# --- success rate ---------------------------------------------------------------

def test_success_thresholds_by_down():
    down = s([1, 1, 2, 2, 3, 3, 4])
    dist = s([10, 10, 10, 10, 5, 5, 1])
    yards = s([5, 4, 7, 6, 5, 4, 1])
    no_to = s([False] * 7)
    assert is_success(down, dist, yards, no_to).tolist() == [True, False, True, False,
                                                             True, False, True]


def test_turnover_is_never_a_success():
    # A pick-six records big yards_gained; it must still be a failure.
    turnover = is_turnover(s(["Interception Return Touchdown", "Rush"]))
    out = is_success(s([1, 1]), s([10, 10]), s([60, 60]), turnover)
    assert out.tolist() == [False, True]


def test_explosiveness_uses_only_successful_plays_with_ppa():
    plays = pd.DataFrame({"success": [True, False, True], "ppa": [1.0, -1.0, np.nan]})
    assert metric_target(plays, "explosiveness")["y"].tolist() == [1.0]
    assert metric_target(plays, "epa_per_play")["y"].tolist() == [1.0, -1.0]
    assert metric_target(plays, "success_rate")["y"].tolist() == [1.0, 0.0, 1.0]


# --- ranks -----------------------------------------------------------------------------

def test_offense_ranks_high_first_defense_ranks_low_first():
    base = {"conference": ["ACC", "ACC", "SEC"], "raw": [0.3, 0.1, 0.2]}
    off = add_ranks(pd.DataFrame(base | {"unit": "offense"}), "raw", keys=["unit"])
    dfn = add_ranks(pd.DataFrame(base | {"unit": "defense"}), "raw", keys=["unit"])
    assert off["raw_fbs_rank"].tolist() == [1, 3, 2]
    assert dfn["raw_fbs_rank"].tolist() == [3, 1, 2]


def test_conference_rank_only_among_conference_members():
    df = pd.DataFrame({"unit": "offense", "conference": ["ACC", "SEC", "ACC"],
                       "raw": [0.1, 0.9, 0.2]})
    out = add_ranks(df, "raw", keys=["unit"])
    assert out["raw_acc_rank"].tolist()[0] == 2 and out["raw_acc_rank"].tolist()[2] == 1
    assert np.isnan(out["raw_acc_rank"].iloc[1])


def test_ranks_are_computed_within_each_group():
    df = pd.DataFrame({"unit": ["offense", "offense", "defense", "defense"],
                       "conference": "ACC", "raw": [0.1, 0.2, 0.1, 0.2]})
    out = add_ranks(df, "raw", keys=["unit"])
    assert out["raw_fbs_rank"].tolist() == [2, 1, 1, 2]


# --- opponent adjustment ------------------------------------------------------------

def simulate(schedule, off_skill, def_skill, plays_per_game=400, seed=0):
    """Plays where y = offense skill + defense skill + noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for g, (o, d) in enumerate(schedule):
        y = off_skill[o] + def_skill[d] + rng.normal(0, 0.5, plays_per_game)
        rows.append(pd.DataFrame({"game_id": g, "offense": o, "defense": d, "hfa": 0, "y": y}))
    return pd.concat(rows, ignore_index=True)


def test_adjustment_credits_offense_that_faced_tough_defenses():
    # Offenses A and B are equally good. A only faces the elite defense X;
    # B only faces the bad defense Z. Raw numbers make A look worse.
    off_skill = {"A": 0.2, "B": 0.2, "C": 0.0, "X": 0.0, "Z": 0.0}
    def_skill = {"X": -0.3, "Z": 0.3, "A": 0.0, "B": 0.0, "C": 0.0}
    schedule = [("A", "X")] * 4 + [("B", "Z")] * 4 + [("C", "X"), ("C", "Z")] * 4
    data = simulate(schedule, off_skill, def_skill)
    raw = data.groupby("offense")["y"].mean()
    adj = fit_adjusted(data, alpha=1.0).query("unit == 'offense'").set_index("team")["adj"]
    assert raw["B"] - raw["A"] > 0.5                  # raw gap is a schedule artefact
    assert abs(adj["A"] - adj["B"]) < 0.05            # adjusted: they are equal
    assert adj["A"] > adj["C"] + 0.1                  # and both better than C


def test_ridge_shrinks_toward_league_average():
    off_skill = {"A": 0.5, "B": -0.5}
    def_skill = {"A": 0.0, "B": 0.0}
    data = simulate([("A", "B"), ("B", "A")], off_skill, def_skill, plays_per_game=20)
    weak = fit_adjusted(data, alpha=1.0).query("unit == 'offense'").set_index("team")["adj"]
    strong = fit_adjusted(data, alpha=1000.0).query("unit == 'offense'").set_index("team")["adj"]
    assert (strong["A"] - strong["B"]) < (weak["A"] - weak["B"])
