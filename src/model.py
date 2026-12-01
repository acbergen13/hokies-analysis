"""Stage 6a: win-driver model. Which game stats separate FBS wins from losses,
and which of them cost Virginia Tech wins in 2026?

Usage:
    python -m src.model

Purpose: an independent check on the issue list. Stage 4 turned EPA gaps into
points arithmetically; this model instead *learns* from 2022-2025 FBS games
which stats decide wins, then SHAP splits each VT 2026 game's predicted win
probability across those stats.

Data: one row per team per FBS-vs-FBS game (both sides of each game), clean
plays (no garbage time). 12 features mirror the stage 4 cells, per unit:
early-down rush/pass EPA per play, 3rd/4th-down rush/pass EPA per play,
red-zone EPA per play (rush+pass: ~6 plays a game is too few to split), and
turnovers (offense: lost; defense: forced). Turnover plays are also inside the
EPA features, so the model splits their credit between the two.

Model: GradientBoostingClassifier on win (0/1), trained on 2022-2025,
validated with game-grouped CV (both rows of a game stay in the same fold) and
on 2026 as a true holdout; logistic regression as a baseline.

SHAP: TreeExplainer on the *probability* scale with an interventional
background, so contributions add up exactly to (prediction - average
prediction). The background is 50 whole games (both teams' rows), so the
baseline is ~0.5, an average team, not whatever a random sample happens to win.
Why not HistGradientBoosting: with sklearn 1.9 + shap 0.54, SHAP misreads its
trees (its own additivity check fails by up to 0.07 win probability per game);
the classic GradientBoostingClassifier is exact (error ~1e-8). Summed over a team's games they are wins gained (+) or lost (-)
relative to an average team.

Outputs: data/processed/model_metrics.json, shap_global.csv (mean |SHAP| by
feature, 2026), shap_vt_{season}.csv (VT per-game SHAP).
"""
import json

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.gaps import situation
from src.luck import team_games
from src.metrics import PROCESSED, load_plays
from src.split import stretch

TRAIN_SEASONS = [y for y in config.SEASONS if y < max(config.SEASONS)]
CELLS = [("early", "rush"), ("early", "pass"), ("late", "rush"), ("late", "pass")]
SIT_NAME = {"early_downs": "early", "late_downs": "late", "red_zone": "rz"}
N_BACKGROUND_GAMES = 50  # x2 rows = 100, SHAP's default background cap
SEED = 0


def feature_names() -> list[str]:
    names = []
    for unit in ("off", "def"):
        names += [f"{unit}_{s}_{f}_epa" for s, f in CELLS] + [f"{unit}_rz_epa"]
        names.append("off_turnovers" if unit == "off" else "def_takeaways")
    return names


FEATURES = feature_names()


def team_game_features(plays: pd.DataFrame) -> pd.DataFrame:
    """One row per (game_id, team) with the 12 features. NaN where a team had
    no plays in a cell that game (filled later with training means)."""
    p = plays[plays["ppa"].notna()].assign(
        sit=situation(plays["down"], plays["yards_to_goal"]).map(SIT_NAME))
    p = p.assign(cell=np.where(p["sit"] == "rz", "rz", p["sit"] + "_" + p["play_family"]))
    frames = []
    for unit, col in (("off", "offense"), ("def", "defense")):
        epa = p.pivot_table(index=["game_id", col], columns="cell", values="ppa", aggfunc="mean")
        epa.columns = [f"{unit}_{c}_epa" for c in epa.columns]
        to = p.groupby(["game_id", col])["turnover"].sum().rename(
            "off_turnovers" if unit == "off" else "def_takeaways")
        frames.append(epa.join(to).rename_axis(["game_id", "team"]))
    out = frames[0].join(frames[1], how="outer").reset_index()
    return out.reindex(columns=["game_id", "team"] + FEATURES)


def model_table(plays: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    tg = team_games(games)[["season", "game_id", "team", "win", "margin"]]
    g = games.set_index("id")
    tbl = tg.merge(team_game_features(plays), on=["game_id", "team"], how="inner")
    return tbl.assign(stretch=stretch(tbl["game_id"].map(g["start_date"]),
                                      tbl["game_id"].map(g["season_type"])),
                      start_date=tbl["game_id"].map(g["start_date"]))


def fill_missing(X: pd.DataFrame, means: pd.Series) -> pd.DataFrame:
    return X.fillna(means)


def make_gbm() -> GradientBoostingClassifier:
    # Shallow trees + early stopping: the signal is mostly additive, and this
    # keeps SHAP attributions stable.
    return GradientBoostingClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                      subsample=0.8, n_iter_no_change=20,
                                      validation_fraction=0.15, random_state=SEED)


def balanced_background(table: pd.DataFrame, X: pd.DataFrame, n_games: int = N_BACKGROUND_GAMES,
                        seed: int = SEED) -> pd.DataFrame:
    """Both rows of n random games: one winner and one loser each, so the
    average prediction (SHAP's baseline) is ~0.5, an average team."""
    ids = pd.Series(table["game_id"].unique()).sample(n_games, random_state=seed)
    return X[table["game_id"].isin(ids).to_numpy()]


def make_logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def scores(y, p) -> dict:
    return {"auc": roc_auc_score(y, p), "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p)}


def cross_validate(train: pd.DataFrame, folds: int = 5) -> dict:
    """Game-grouped CV: both rows of a game land in the same fold."""
    out = {"gbm": [], "logit": []}
    for tr, te in GroupKFold(n_splits=folds).split(train, groups=train["game_id"]):
        a, b = train.iloc[tr], train.iloc[te]
        means = a[FEATURES].mean()
        Xa, Xb = fill_missing(a[FEATURES], means), fill_missing(b[FEATURES], means)
        for name, model in (("gbm", make_gbm()), ("logit", make_logit())):
            model.fit(Xa, a["win"])
            out[name].append(scores(b["win"], model.predict_proba(Xb)[:, 1]))
    return {k: pd.DataFrame(v).mean().round(4).to_dict() for k, v in out.items()}


def explain(model, background: pd.DataFrame, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    explainer = shap.TreeExplainer(model, data=background, model_output="probability",
                                   feature_perturbation="interventional")
    sv = explainer.shap_values(X)
    return pd.DataFrame(sv, columns=FEATURES, index=X.index), float(explainer.expected_value)


def compare_with_issues(vt_shap: pd.DataFrame, season: int) -> pd.DataFrame:
    """Wins lost per stage 4 cell (EPA arithmetic) next to wins lost per
    matching model feature (-SHAP summed over the team's games). Red-zone
    cells are summed because the model has one red-zone feature per unit."""
    gaps = pd.read_parquet(PROCESSED / "gaps.parquet").query(
        "season == @season and row_type == 'cell'")
    luck = pd.read_parquet(PROCESSED / "luck.parquet").query(
        "season == @season and team == @config.TEAM").iloc[0]
    slope = json.loads((PROCESSED / "conversion.json").read_text())["win_pct_per_point_per_game"]
    unit = gaps["unit"].str[:3]
    sit = gaps["situation"].map({"early_downs": "early", "late_downs": "late", "red_zone": "rz"})
    feature = np.where(sit == "rz", unit + "_rz_epa", unit + "_" + sit + "_" + gaps["family"] + "_epa")
    epa = (gaps.assign(feature=feature, epa_wins_lost=slope * gaps["pts_lost_per_game"] * luck["games"])
               .groupby("feature")["epa_wins_lost"].sum())
    model = (-vt_shap[FEATURES].sum()).rename("model_wins_lost")
    out = pd.concat([epa, model], axis=1).dropna()
    return out.sort_values("epa_wins_lost", ascending=False)


def main() -> None:
    plays = load_plays()
    games = pd.read_parquet(config.ROOT / "data" / "interim" / "games.parquet")
    tbl = model_table(plays, games)
    train = tbl[tbl["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    test = tbl[tbl["season"] == max(config.SEASONS)].reset_index(drop=True)

    cv = cross_validate(train)
    means = train[FEATURES].mean()
    Xtr, Xte = fill_missing(train[FEATURES], means), fill_missing(test[FEATURES], means)
    gbm, logit = make_gbm().fit(Xtr, train["win"]), make_logit().fit(Xtr, train["win"])
    holdout = {"gbm": scores(test["win"], gbm.predict_proba(Xte)[:, 1]),
               "logit": scores(test["win"], logit.predict_proba(Xte)[:, 1])}
    metrics = {"train_seasons": TRAIN_SEASONS, "n_train": len(train), "n_test": len(test),
               "cv": cv, "holdout_2026": {k: {m: round(v, 4) for m, v in d.items()}
                                          for k, d in holdout.items()}}
    (PROCESSED / "model_metrics.json").write_text(json.dumps(metrics, indent=2))

    background = balanced_background(train, Xtr)
    sv, base = explain(gbm, background, Xte)
    glob = sv.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")
    glob.to_csv(PROCESSED / "shap_global.csv")

    vt = test["team"] == config.TEAM
    vt_rows = test.loc[vt, ["game_id", "start_date", "stretch", "win", "margin"]].join(sv[vt]).assign(
        pred=gbm.predict_proba(Xte[vt])[:, 1], base=base)
    vt_rows.sort_values("start_date").to_csv(
        PROCESSED / f"shap_vt_{max(config.SEASONS)}.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"Trained on {len(train):,} team-games ({TRAIN_SEASONS}); 2026 holdout {len(test):,}")
    print("Game-grouped CV:", cv)
    print("2026 holdout:  ", metrics["holdout_2026"])
    print(f"\nWhat separates FBS wins from losses (mean |SHAP|, win-probability points, 2026):")
    print(glob.round(3).to_string())
    totals = vt_rows[FEATURES].sum().sort_values()
    by_stretch = vt_rows.groupby("stretch")[FEATURES].sum().T
    out = pd.concat([totals.rename("season"), by_stretch], axis=1).loc[totals.index]
    print(f"\n{config.TEAM} 2026: wins gained (+) / lost (-) vs. an average team, by feature")
    print(f"(base {base:.3f} per game; predicted wins {vt_rows['pred'].sum():.2f}, "
          f"actual {vt_rows['win'].sum():.0f}, games {len(vt_rows)})")
    print(out.round(2).to_string())

    cmp = compare_with_issues(vt_rows, max(config.SEASONS))
    cmp.to_csv(PROCESSED / "model_vs_issues.csv")
    r = cmp["epa_wins_lost"].corr(cmp["model_wins_lost"])
    rho = cmp["epa_wins_lost"].rank().corr(cmp["model_wins_lost"].rank())
    metrics["vt_agreement"] = {"pearson": round(r, 3), "spearman": round(rho, 3), "n": len(cmp)}
    (PROCESSED / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nAgreement with the stage 4 issue list (wins lost, positive = cost): "
          f"r = {r:.2f}, rank r = {rho:.2f}, n = {len(cmp)} cells")
    print(cmp.round(2).to_string())


if __name__ == "__main__":
    main()
