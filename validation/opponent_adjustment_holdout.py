"""Out-of-sample test: do opponent-adjusted ratings predict held-out games better than raw averages?

Run from the project root: PYTHONPATH=. .venv/bin/python validation/opponent_adjustment_holdout.py
"""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from src.metrics import load_plays, metric_target, fit_adjusted

plays = load_plays()
for season in (2023, 2024, 2025):
    for metric, alpha in [("epa_per_play", 200), ("success_rate", 100)]:
        data = metric_target(plays[plays.season == season], metric)
        err = {"league mean": [], "raw": [], "adjusted": []}
        for tr, te in GroupKFold(5).split(data, groups=data.game_id):
            train, test = data.iloc[tr], data.iloc[te]
            mu = train.y.mean()
            ro, rd = train.groupby("offense").y.mean(), train.groupby("defense").y.mean()
            adj = fit_adjusted(train, alpha)
            ao = adj[adj.unit == "offense"].set_index("team").adj
            ad = adj[adj.unit == "defense"].set_index("team").adj
            tg = test.groupby(["game_id", "offense", "defense"]).agg(y=("y", "mean"), n=("y", "size")).reset_index()
            preds = {"league mean": pd.Series(mu, index=tg.index),
                     "raw": tg.offense.map(ro).fillna(mu) + tg.defense.map(rd).fillna(mu) - mu,
                     "adjusted": tg.offense.map(ao).fillna(mu) + tg.defense.map(ad).fillna(mu) - mu}
            for k, pr in preds.items():
                err[k].append(np.average((tg.y - pr) ** 2, weights=tg.n))
        e = {k: np.mean(v) for k, v in err.items()}
        print(f"{season} {metric:13s} held-out team-game MSE: league mean {e['league mean']:.5f} | raw {e['raw']:.5f} | adjusted {e['adjusted']:.5f}"
              f"  -> adjusted is {(1 - e['adjusted'] / e['raw']) * 100:.1f}% better than raw")
