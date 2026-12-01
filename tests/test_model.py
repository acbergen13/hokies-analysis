"""Tests for the win-model feature table and the SHAP additivity it relies on."""
import numpy as np
import pandas as pd
import pytest

from src.model import (FEATURES, balanced_background, explain, fill_missing, make_gbm,
                       team_game_features)


def plays(rows):
    cols = ["game_id", "offense", "defense", "down", "yards_to_goal", "play_family", "ppa", "turnover"]
    return pd.DataFrame(rows, columns=cols)


def test_features_split_by_cell_and_unit():
    p = plays([
        (1, "A", "B", 1, 60, "rush", 0.5, False),   # A early rush
        (1, "A", "B", 2, 60, "rush", -0.1, False),  # A early rush
        (1, "A", "B", 3, 60, "pass", -4.0, True),   # A late pass, interception
        (1, "A", "B", 1, 10, "pass", 1.0, False),   # A red zone
        (1, "B", "A", 1, 70, "pass", 0.3, False),   # B early pass
    ])
    f = team_game_features(p).set_index("team")
    assert list(f.columns[1:]) == FEATURES
    assert f.loc["A", "off_early_rush_epa"] == pytest.approx(0.2)
    assert f.loc["A", "off_late_pass_epa"] == pytest.approx(-4.0)
    assert f.loc["A", "off_rz_epa"] == pytest.approx(1.0)
    assert f.loc["A", "off_turnovers"] == 1
    assert f.loc["B", "def_takeaways"] == 1             # B's defense forced A's INT
    assert f.loc["B", "def_early_rush_epa"] == pytest.approx(0.2)   # what B allowed
    assert np.isnan(f.loc["A", "off_late_rush_epa"])    # no such plays -> NaN


def test_fill_missing_uses_given_means():
    X = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 4.0]})
    out = fill_missing(X, pd.Series({"a": 1.0, "b": 2.0}))
    assert out.to_numpy().tolist() == [[1.0, 2.0], [1.0, 4.0]]


def test_shap_contributions_sum_to_prediction_minus_base():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, len(FEATURES))), columns=FEATURES)
    y = (X["off_early_pass_epa"] - X["def_early_pass_epa"] + rng.normal(0, 0.5, 400) > 0).astype(int)
    model = make_gbm().fit(X, y)
    sv, base = explain(model, X.sample(100, random_state=0), X.head(20))
    pred = model.predict_proba(X.head(20))[:, 1]
    assert np.allclose(sv.sum(axis=1) + base, pred, atol=1e-4)
    # the two features that generate y should dominate
    top2 = set(sv.abs().mean().sort_values(ascending=False).index[:2])
    assert top2 == {"off_early_pass_epa", "def_early_pass_epa"}


def test_balanced_background_takes_both_rows_of_each_game():
    table = pd.DataFrame({"game_id": np.repeat(np.arange(200), 2), "win": [1, 0] * 200})
    X = pd.DataFrame({"x": np.arange(400.0)})
    bg = balanced_background(table, X, n_games=50)
    picked = table.loc[bg.index]
    assert len(bg) == 100 and picked.groupby("game_id").size().eq(2).all()
    assert picked["win"].mean() == 0.5
