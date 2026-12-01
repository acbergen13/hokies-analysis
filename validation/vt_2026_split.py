"""Stage 4 checks: EPA gap vs. actual scoring margin, and VT 2026 first-7 vs. last-4 FBS games.

Run from the project root: PYTHONPATH=. .venv/bin/python validation/vt_2026_split.py
"""
import pandas as pd
from src.gaps import prepare, cell_row, SITUATIONS, FAMILIES
from src.metrics import load_plays

pd.set_option("display.width", 200)
g = pd.read_parquet("data/interim/games.parquet")
gaps = pd.read_parquet("data/processed/gaps.parquet")
T = "Virginia Tech"
print("1. EPA gap vs actual scoreboard, VT vs FBS opponents")
for y in range(2022, 2027):
    gy = g[(g.season == y) & g.completed & g.fbs_vs_fbs & ((g.home_team == T) | (g.away_team == T))]
    home = gy.home_team == T
    margin = (gy.home_points.where(home, gy.away_points) - gy.away_points.where(home, gy.home_points))
    tot = gaps[(gaps.season == y) & (gaps.row_type == "total")].pts_lost_per_game.sum()
    print(f"   {y}: EPA says {-tot:+5.1f} pts/g vs avg team | actual margin {margin.mean():+5.1f} pts/g ({len(gy)} games)")

print("\n2. 2026 split: first 7 FBS games (5-2) vs last 4 (0-4)")
plays = load_plays()
data = prepare(plays[plays.season == 2026])
vt_games = sorted(data.loc[(data.offense == T) | (data.defense == T)].drop_duplicates("game_id")
                  .sort_values("game_id").game_id)  # CFBD ids increase with date within a season
gdates = g.set_index("id").start_date
vt_games = sorted(vt_games, key=lambda i: gdates[i])
halves = {"first 7": vt_games[:7], "last 4": vt_games[7:]}
rows = []
for name, ids in halves.items():
    sub = data[~(((data.offense == T) | (data.defense == T)) & ~data.game_id.isin(ids))]
    for unit in ("offense", "defense"):
        acc = sub[f"{unit}_conference"] == "ACC"
        r = {"games": name, "cell": "TOTAL"} | cell_row(sub, unit, T, len(ids), acc)
        rows.append(r)
        for sit in SITUATIONS:
            for fam in FAMILIES:
                cell = sub[(sub.situation == sit) & (sub.play_family == fam)]
                rows.append({"games": name, "cell": f"{sit}/{fam}"} | cell_row(cell, unit, T, len(ids), acc))
df = pd.DataFrame(rows)
wide = df.pivot_table(index=["unit", "cell"], columns="games", values="pts_lost_per_game").round(2)
wide["change"] = (wide["last 4"] - wide["first 7"]).round(2)
print(wide.sort_values("change", ascending=False).to_string())
