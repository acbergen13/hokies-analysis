"""Which garbage-time rule reproduces CFBD's excludeGarbageTime play counts (2025 regular)?

Run from the project root: PYTHONPATH=. .venv/bin/python validation/garbage_time_vs_cfbd.py
"""
import pandas as pd
from src import config
from src.clean import add_features, fbs_vs_fbs, is_garbage_time, play_family
from src.raw import load_games, load_weekly

V = config.DATA_RAW / "validation"
cf = {gt: pd.read_parquet(V / f"adv_game_2025_regular_gt{gt}.parquet")[["gameId", "team", "offense_plays"]]
      for gt in (0, 1)}
games = load_games(2025)
ids = set(games.loc[fbs_vs_fbs(games) & (games.seasonType == "regular"), "id"])
p = add_features(load_weekly("plays", 2025).query("gameId in @ids"))

def compare(mask, gt, label):
    mine = p[mask].groupby(["gameId", "offense"]).size().rename("mine").reset_index()
    m = cf[gt].merge(mine, left_on=["gameId", "team"], right_on=["gameId", "offense"])
    d = m.mine - m.offense_plays
    print(f"{label:38s} exact {(d == 0).mean():6.1%}  |diff|<=1 {(d.abs() <= 1).mean():6.1%}  mean diff {d.mean():+.2f}  n={len(m)}")

base = p.play_family.notna()
print("-- baseline (CFBD with garbage time included) --")
compare(base, 0, "run/pass")
compare(base & ~p.is_kneel & ~p.is_spike, 0, "run/pass minus kneel/spike")
compare(base & ~p.is_overtime, 0, "run/pass, no OT")
compare(base & ~p.is_kneel & ~p.is_spike & ~p.is_overtime, 0, "run/pass minus kneel/spike, no OT")

print("-- garbage-time rules vs CFBD excludeGarbageTime=true --")
rules = {"Q2>38 Q3>28 Q4>22": {2: 38, 3: 28, 4: 22},
         "Q2>=38 Q3>=28 Q4>=22": {2: 37, 3: 27, 4: 21},
         "Q1>43 Q2>37 Q3>27 Q4>21": {1: 43, 2: 37, 3: 27, 4: 21},
         "Q1>28 Q2>24 Q3>21 Q4>16": {1: 28, 2: 24, 3: 21, 4: 16}}
for label, th in rules.items():
    for margin_col in ("margin_pre",):
        g = is_garbage_time(p.period, p[margin_col], th)
        compare(base & ~g, 1, label)
# post-play margin variant of the main rule, to show why pre-snap matters
post = p.offenseScore - p.defenseScore
compare(base & ~is_garbage_time(p.period, post, rules["Q2>38 Q3>28 Q4>22"]), 1, "Q2>38.. using POST-play margin")

print("-- what does CFBD count? --")
ST = {"Kickoff", "Punt", "Field Goal Good", "Field Goal Missed", "Kickoff Return (Offense)", "Punt Return",
      "Blocked Field Goal", "Blocked Punt", "Blocked Punt Touchdown", "Kickoff Return Touchdown",
      "Punt Return Touchdown", "Blocked Field Goal Touchdown", "Missed Field Goal Return"}
has_ppa = p.ppa.notna()
compare(has_ppa, 0, "any play with ppa")
compare(has_ppa & ~p.playType.isin(ST), 0, "ppa, not special teams")
compare(has_ppa & ~p.playType.isin(ST) & p.down.between(1, 4), 0, "ppa, not ST, down 1-4")
th = rules["Q2>38 Q3>28 Q4>22"]
for label, th2 in rules.items():
    compare(has_ppa & ~p.playType.isin(ST) & ~is_garbage_time(p.period, p.margin_pre, th2), 1, "ppa/notST + " + label)
print(p[has_ppa & ~p.playType.isin(ST) & p.play_family.isna()].playType.value_counts().head(8).to_dict())

print("-- garbage rules on CFBD's exact base (any play with ppa) --")
for label, th2 in rules.items():
    compare(has_ppa & ~is_garbage_time(p.period, p.margin_pre, th2), 1, label)
compare(has_ppa & ~is_garbage_time(p.period, post, rules["Q2>38 Q3>28 Q4>22"]), 1, "Q2>38.. POST-play margin")
ep = p[(p.playType == "End Period") & has_ppa]
pd.set_option("display.max_colwidth", 120)
print(ep.playText.sample(8, random_state=1).to_string())
print("End Period w/ ppa, family from text:", play_family(pd.Series("Fumble", index=ep.index), ep.playText).value_counts(dropna=False).to_dict())
