"""Tests for every cleaning rule that changes which plays are analysed."""
import pandas as pd

from src.clean import (add_presnap_score, apply_filters, distance_bucket, fbs_vs_fbs,
                       field_zone, is_garbage_time, is_kneel, is_passing_down, is_spike,
                       order_plays, play_family, score_state, to_snake)


def s(values, dtype=None):
    return pd.Series(values, dtype=dtype)


# --- garbage time ------------------------------------------------------------

def test_garbage_time_thresholds_are_strictly_greater_than():
    period = s([2, 2, 3, 3, 4, 4])
    margin = s([38, 39, 28, 29, 22, 23])
    assert is_garbage_time(period, margin).tolist() == [False, True, False, True, False, True]


def test_no_garbage_time_in_first_quarter_or_overtime():
    assert not is_garbage_time(s([1, 5, 6]), s([60, 60, 60])).any()


def test_garbage_time_is_symmetric_for_trailing_offense():
    assert is_garbage_time(s([4]), s([-30])).all()


# --- pre-snap score ------------------------------------------------------------

def plays_frame(rows):
    cols = ["gameId", "driveNumber", "playNumber", "id", "offense", "defense", "home",
            "offenseScore", "defenseScore"]
    return pd.DataFrame(rows, columns=cols)


def test_presnap_score_excludes_points_scored_on_the_play():
    p = plays_frame([
        (1, 1, 1, "10", "A", "B", "A", 0, 0),   # run
        (1, 1, 2, "11", "A", "B", "A", 7, 0),   # TD: row already shows 7
        (1, 2, 1, "12", "B", "A", "A", 0, 7),   # B's first play
    ])
    out = add_presnap_score(p)
    assert out["offense_score_pre"].tolist() == [0, 0, 0]
    assert out["defense_score_pre"].tolist() == [0, 0, 7]
    assert out["margin_pre"].tolist() == [0, 0, -7]


def test_presnap_score_resets_between_games():
    p = plays_frame([
        (1, 1, 1, "10", "A", "B", "A", 21, 0),
        (2, 1, 1, "20", "C", "D", "C", 0, 0),
    ])
    assert add_presnap_score(p)["margin_pre"].tolist() == [0, 0]


def test_order_plays_uses_drive_then_play_number_not_id():
    p = plays_frame([
        (1, 2, 1, "5", "B", "A", "A", 0, 7),
        (1, 1, 1, "9", "A", "B", "A", 0, 0),
    ])
    assert order_plays(p)["driveNumber"].tolist() == [1, 2]


# --- play family -------------------------------------------------------------------

def test_play_family_by_type():
    types = s(["Rush", "Rushing Touchdown", "Sack", "Pass Reception", "Interception",
               "Kickoff", "Penalty", "End Period", "Timeout"])
    out = play_family(types, s([""] * len(types)))
    assert out.tolist()[:5] == ["rush", "rush", "pass", "pass", "pass"]
    assert out.iloc[5:].isna().all()


def test_fumble_family_inferred_from_text():
    types = s(["Fumble Recovery (Opponent)"] * 4)
    text = s(["J.Doe run for 3 yds fumbled, recovered by X",
              "J.Doe pass complete to K.Roe for 8 yds K.Roe fumbled",
              "J.Doe sacked by X for a loss of 7 yards J.Doe fumbled",
              "Muffed snap, recovered by X"])
    assert play_family(types, text).tolist()[:3] == ["rush", "pass", "pass"]
    assert pd.isna(play_family(types, text).iloc[3])


def test_kneel_and_spike_detection():
    text = s(["Kneel down by Marshall at MAR15 for loss of 1 yard.",
              "#2 D.Lagway pass incomplete, Spike",
              "#2 D.Lagway pass incomplete to the left",
              None])
    assert is_kneel(text, s([-1, 0, 0, 0])).tolist() == [True, False, False, False]
    assert is_spike(text).tolist() == [False, True, False, False]


def test_kneel_older_text_formats():
    text = s(["C. Bazelak takes a knee",
              "TEAM run for a loss of 2 yards to the Navy 44",
              "(00:41) TEAM run for no gain to the Buff 41",
              "TEAM run for a loss of 23 yards TEAM fumbled, recovered by FlaSt",  # botched snap
              "TEAM run for 5 yds to the NCSt 44",                               # real gain
              "Roman Hemby run for no gain to the Buff 41"])                      # real run
    yards = s([-1, -2, 0, -23, 5, 0])
    assert is_kneel(text, yards).tolist() == [True, True, True, False, False, False]


# --- situation columns ----------------------------------------------------------------

def test_field_zone_boundaries():
    out = field_zone(s([1, 20, 21, 50, 51, 79, 80, 99])).astype(str).tolist()
    assert out == ["red_zone", "red_zone", "opp_territory", "opp_territory",
                   "own_territory", "own_territory", "own_deep", "own_deep"]


def test_distance_bucket_boundaries():
    out = distance_bucket(s([1, 3, 4, 7, 8, 25])).astype(str).tolist()
    assert out == ["short", "short", "medium", "medium", "long", "long"]


def test_passing_downs():
    down = s([1, 2, 2, 3, 3, 4])
    dist = s([15, 7, 8, 4, 5, 5])
    assert is_passing_down(down, dist).tolist() == [False, False, True, False, True, True]


def test_score_state_one_score_is_eight_points():
    out = score_state(s([-9, -8, -1, 0, 1, 8, 9])).astype(str).tolist()
    assert out == ["trail_9plus", "trail_1to8", "trail_1to8", "tied",
                   "lead_1to8", "lead_1to8", "lead_9plus"]


# --- filters ----------------------------------------------------------------------

def test_fbs_vs_fbs_requires_both_teams():
    g = pd.DataFrame({"homeClassification": ["fbs", "fbs", "fcs"],
                      "awayClassification": ["fbs", "fcs", "fbs"]})
    assert fbs_vs_fbs(g).tolist() == [True, False, False]


def test_apply_filters_counts_each_step():
    p = pd.DataFrame({
        "play_family": ["rush", "pass", None, "rush", "rush", "pass"],
        "is_kneel": [False, False, False, True, False, False],
        "is_spike": [False, False, False, False, False, False],
        "is_overtime": [False, False, False, False, True, False],
        "valid_situation": [True, True, True, True, True, True],
        "is_garbage": [False, True, False, False, False, False],
    }).astype({"play_family": "string"})
    clean, counts = apply_filters(p)
    assert len(clean) == 2
    assert counts == {"fbs_vs_fbs_rows": 6, "run_or_pass": 5, "not_kneel_or_spike": 4,
                      "regulation": 3, "valid_down_distance": 3, "not_garbage_time": 2}


def test_to_snake():
    assert to_snake("offenseScore") == "offense_score"
    assert to_snake("clock_minutes") == "clock_minutes"
    assert to_snake("gameId") == "game_id"
