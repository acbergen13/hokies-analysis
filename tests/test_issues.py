"""Tests for the evidence rules in the ranked issue list."""
import pandas as pd

from src.issues import evidence, split_evidence, when_issues


def test_cell_evidence_thresholds():
    assert evidence(2.0, 1.0) == "strong"
    assert evidence(1.5, 1.0) == "moderate"
    assert evidence(0.5, 1.0) == "weak"


def test_split_evidence_is_bonferroni_over_four_tests():
    assert split_evidence(2 / 668) == "strong"      # 0.003 x 4 = 0.012
    assert split_evidence(63 / 668) == "exploratory"  # 0.094 x 4 = 0.38
    assert split_evidence(0.0125) == "exploratory"  # exactly 0.05 is not < 0.05


def test_when_issues_skip_the_all_family_and_non_significant_swings():
    split = pd.DataFrame({
        "unit": "offense", "family": ["all", "pass", "rush", "pass"],
        "swing": [17.9, 16.6, 1.3, 4.0], "p_value": [0.03, 0.018, 0.31, 0.2],
        "pts_early": 0.0, "pts_late": [12.7, 9.9, 2.8, 3.0], "games_late": 4,
        "base_rate_p": [0.007, 0.003, 0.35, 0.2]})
    out = when_issues(split, slope=0.02)
    assert out["issue"].tolist() == ["offense pass, November decline"]
