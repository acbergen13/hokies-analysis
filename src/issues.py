"""Assemble the ranked issue list for one team-season, in points/game and wins.

Usage:
    python -m src.issues        (after gaps, split and luck)

Sections:
  where   the 12 season-long cells from stage 4 (non-overlapping; they add up)
  when    late-season (Nov) declines from src/split.py that pass the
          significance rule; these OVERLAP the cells (same points, sliced by time)
  luck    not fixable; shown so issues are not blamed on bad luck (or vice versa)

Wins = win% per point/game (luck.py) x points/game x games affected.
Evidence for 'where' cells: strong if |points| >= 2x noise; moderate if >= 1x
noise; weak otherwise.
Evidence for 'when' items: candidates are run or pass declines (not 'all',
which is their sum) with permutation p < 0.05. Because 4 unit x family tests
are run, and the November idea came from looking at this data, a candidate is
strong only if base_rate_p x 4 < 0.05 (Bonferroni against the FBS base rate);
otherwise it is 'exploratory'.

Output: data/processed/issues_{team}_{season}.csv
"""
import json

import numpy as np
import pandas as pd

from src import config
from src.metrics import PROCESSED

SPLIT_P = 0.05
SPLIT_TESTS = 4  # offense/defense x rush/pass
LABELS = {"early_downs": "early downs", "late_downs": "3rd/4th down", "red_zone": "red zone"}


def evidence(pts: float, noise: float) -> str:
    if abs(pts) >= 2 * noise:
        return "strong"
    if abs(pts) >= noise:
        return "moderate"
    return "weak"


def split_evidence(base_rate_p: float, tests: int = SPLIT_TESTS) -> str:
    return "strong" if base_rate_p * tests < SPLIT_P else "exploratory"


def where_issues(gaps: pd.DataFrame, games: int, slope: float) -> pd.DataFrame:
    cells = gaps[gaps["row_type"] == "cell"]
    return pd.DataFrame({
        "section": "where",
        "issue": cells["unit"] + ", " + cells["situation"].map(LABELS) + " " + cells["family"],
        "pts_per_game": cells["pts_lost_per_game"],
        "games_affected": games,
        "wins": slope * cells["pts_lost_per_game"] * games,
        "noise_wins": slope * cells["noise_pts"] * games,
        "evidence": [evidence(p, n) for p, n in zip(cells["pts_lost_per_game"], cells["noise_pts"])],
        "detail": [f"success rate {a:+.2f}, explosiveness {b:+.2f}, failure cost {c:+.2f} pts/g"
                   for a, b, c in zip(cells["from_success_rate"], cells["from_explosiveness"],
                                      cells["from_failure_cost"])],
    })


def when_issues(split: pd.DataFrame, slope: float) -> pd.DataFrame:
    """Run/pass late-season declines with permutation p < 0.05; evidence from
    the multiple-testing-corrected FBS base rate."""
    s = split[split["family"].isin(["rush", "pass"]) & (split["swing"] > 0)
              & (split["p_value"] < SPLIT_P)]
    return pd.DataFrame({
        "section": "when",
        "issue": s["unit"] + " " + s["family"] + ", November decline",
        "pts_per_game": s["pts_late"],
        "games_affected": s["games_late"],
        "wins": slope * s["pts_late"] * s["games_late"],
        "noise_wins": np.nan,
        "evidence": [split_evidence(b) for b in s["base_rate_p"]],
        "detail": [f"{e:+.1f} pts/g Sep-Oct -> {l:+.1f} Nov (swing {w:+.1f}; permutation p={p:.3f}; "
                   f"only {b:.1%} of FBS team-seasons declined as much); overlaps 'where' cells"
                   for e, l, w, p, b in zip(s["pts_early"], s["pts_late"], s["swing"],
                                            s["p_value"], s["base_rate_p"])],
    })


def luck_rows(luck: pd.Series) -> pd.DataFrame:
    """Luck as cost: positive = luck cost the team wins."""
    items = [("Pythagorean (wins vs. points scored/allowed)", -luck["pythag_luck"], np.nan),
             ("Postgame win expectancy (CFBD)", -luck["postgame_luck"], np.nan),
             ("One-score games", -luck["one_score_luck"], np.nan),
             ("Fumble recoveries", -luck["fumble_luck_wins"], -luck["fumble_luck_pts_per_game"])]
    return pd.DataFrame({
        "section": "luck", "issue": [i[0] for i in items],
        "pts_per_game": [i[2] for i in items], "games_affected": luck["games"],
        "wins": [i[1] for i in items], "noise_wins": np.nan, "evidence": "",
        "detail": [f"{int(luck['one_score_wins'])}-{int(luck['one_score_games'] - luck['one_score_wins'])} "
                   "in one-score games" if "One-score" in i[0] else "" for i in items],
    })


def build_issues(team: str = config.TEAM, season: int = max(config.SEASONS)) -> pd.DataFrame:
    gaps = pd.read_parquet(PROCESSED / "gaps.parquet").query("season == @season")
    split = pd.read_parquet(PROCESSED / "season_split.parquet").query(
        "season == @season and team == @team")
    luck = pd.read_parquet(PROCESSED / "luck.parquet").query(
        "season == @season and team == @team").iloc[0]
    slope = json.loads((PROCESSED / "conversion.json").read_text())["win_pct_per_point_per_game"]
    fixable = pd.concat([where_issues(gaps, int(luck["games"]), slope), when_issues(split, slope)])
    fixable = fixable.sort_values("wins", ascending=False).reset_index(drop=True)
    fixable.insert(0, "rank", np.where(fixable["wins"] > 0, np.arange(1, len(fixable) + 1), np.nan))
    return pd.concat([fixable, luck_rows(luck)], ignore_index=True)


def main() -> None:
    season = max(config.SEASONS)
    issues = build_issues(season=season)
    slug = config.TEAM.lower().replace(" ", "_")
    issues.to_csv(PROCESSED / f"issues_{slug}_{season}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 110)
    cols = ["rank", "issue", "pts_per_game", "games_affected", "wins", "noise_wins", "evidence", "detail"]
    for section, title in [("when", "WHEN (overlaps the cells below)"),
                           ("where", "WHERE (season-long cells; add up)"), ("luck", "LUCK")]:
        part = issues[issues["section"] == section]
        if section == "where":
            part = part[part["wins"] > 0]
        print(f"\n== {title}  (positive = cost VT; wins over the games affected)")
        print(part[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
