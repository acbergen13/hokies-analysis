"""Stage 6b: the README charts. Static PNGs (light mode) plus a CSV of each
chart's data next to it (the table view).

Usage:
    python -m src.charts      (after issues, split, luck and model)

Design rules (dataviz method): color assigned by job, palettes validated with
the dataviz validator (categorical blue/orange, diverging blue/red, ordinal
blue ramp 250/400/600 all pass; orange is < 3:1 on white, so it is always
direct-labelled); thin bars (<= 24px) with a 4px rounded data end, square at
the baseline; 2px lines; >= 8px markers with a 2px surface ring; hairline
solid grid; text in text inks, never in series colors.
"""
import json
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402

from src import config  # noqa: E402
from src.gaps import prepare  # noqa: E402
from src.metrics import PROCESSED, load_plays  # noqa: E402
from src.split import game_points  # noqa: E402

FIG_DIR = config.ROOT / "reports" / "figures"
SEASON = max(config.SEASONS)
TEAM = config.TEAM

# palette.md (light). Roles, not raw hex, in the chart code below.
INK, INK_2 = "#191919", "#666666"
SURFACE, GRID, AXIS = "#ffffff", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"     # slot 1, slot 2, diverging warm pole
CONTEXT = "#c2c2c2"                                      # de-emphasised marks (emphasis form)
EVIDENCE = {"strong": "#1757ac", "moderate": "#338ced", "weak": "#84b9f3",
            "exploratory": "#84b9f3"}                     # ordinal blue ramp 600/400/250
DPI_BASE = 100   # 1 "px" in the specs = 1/100 inch; saved at 2x for sharpness
BAR_MAX_PX, ROUND_PX = 24, 4

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 1, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


# --- figure scaffolding and marks -------------------------------------------------

def new_figure(width: float, height: float, title: str, subtitle: str):
    """Title + wrapped subtitle. Returns (fig, top): `top` is the figure
    fraction just below the header, where the legend or plot starts."""
    fig = plt.figure(figsize=(width, height), dpi=DPI_BASE)
    lines = textwrap.wrap(subtitle, width=int(width * 13.5))
    fig.text(0.02, 1 - 0.18 / height, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 1 - 0.5 / height, "\n".join(lines), fontsize=9.5, color=INK_2, va="top",
             linespacing=1.4)
    header_in = 0.5 + 0.2 * len(lines) + 0.12
    return fig, 1 - header_in / height


def content_axes(fig, top: float, left: float, right: float, bottom_in: float,
                 legend: bool = True):
    """Axes below the header (and legend row), `bottom_in` inches from the bottom."""
    h = fig.get_figheight()
    top_ax = top - (0.42 if legend else 0.12) / h
    bottom = bottom_in / h
    return fig.add_axes([left, bottom, right - left, top_ax - bottom])


def hairline_grid(ax, axis: str = "x") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)


def px_per_unit(ax) -> tuple[float, float]:
    t = ax.transData
    (x0, y0), (x1, y1) = t.transform((0, 0)), t.transform((1, 1))
    return abs(x1 - x0), abs(y1 - y0)


def bar(ax, pos: float, value: float, thickness: float, color: str, horizontal: bool = True) -> None:
    """Bar from 0 to value with a 4px rounded data end and a square baseline
    end, drawn as an explicit outline. Corner radii are converted from pixels
    to data units on each axis, so corners stay circular whatever the aspect.
    Call after the axes limits are final."""
    if value == 0 or np.isnan(value):
        return
    pxx, pxy = px_per_unit(ax)
    sign, length = np.sign(value), abs(value)
    px_len, px_cross = (pxx, pxy) if horizontal else (pxy, pxx)
    rl = min(ROUND_PX / px_len, length / 2)        # radius along the bar
    rc = min(ROUND_PX / px_cross, thickness / 2)   # radius across the bar
    c0, c1 = pos - thickness / 2, pos + thickness / 2
    local = [(0, c0), (length - rl, c0), (length, c0), (length, c0 + rc),
             (length, c1 - rc), (length, c1), (length - rl, c1), (0, c1), (0, c0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
             Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    verts = [(sign * l, c) if horizontal else (c, sign * l) for l, c in local]
    ax.add_patch(PathPatch(Path(verts, codes), fc=color, ec="none", lw=0))


def thickness_units(ax, slot: float = 1.0, horizontal: bool = True, share: float = 0.6) -> float:
    """Bar thickness in data units: share of the slot, capped at 24px."""
    pxx, pxy = px_per_unit(ax)
    px_per = pxy if horizontal else pxx
    return min(share * slot, BAR_MAX_PX / px_per)


def legend_items(fig, items: list[tuple[str, str]], y: float, marker: str = "s") -> None:
    handles = [plt.Line2D([], [], marker=marker, linestyle="", markersize=8, markerfacecolor=c,
                          markeredgecolor=SURFACE, markeredgewidth=2) for _, c in items]
    fig.legend(handles, [t for t, _ in items], loc="upper left", bbox_to_anchor=(0.015, y), ncol=len(items),
               frameon=False, fontsize=9, labelcolor=INK_2, handletextpad=0.3, columnspacing=1.4)


def save(fig, name: str, data: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=DPI_BASE * 2)
    plt.close(fig)
    data.to_csv(FIG_DIR / f"{name}.csv", index=False)
    print(f"  wrote reports/figures/{name}.png (+ .csv)")


def ordinal(n: int) -> str:
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def eastern(dates: pd.Series) -> pd.Series:
    return pd.to_datetime(dates, utc=True).dt.tz_convert("US/Eastern")


# --- 1. ranked issues --------------------------------------------------------------

def chart_issues() -> None:
    slug = TEAM.lower().replace(" ", "_")
    df = pd.read_csv(PROCESSED / f"issues_{slug}_{SEASON}.csv")
    df = df[(df["section"] != "luck") & (df["wins"] > 0.05)].sort_values("wins", ascending=False)
    df = df.assign(label=df["issue"].str.replace("defense, ", "Defense: ").str.replace("offense, ", "Offense: ")
                   .str.replace("offense pass, November decline", "Offense: passing, November collapse*")
                   .str.replace("defense rush, November decline", "Defense: run D, November decline*"))
    n = len(df)
    fig, top = new_figure(8, 0.42 * n + 2.2, f"{TEAM} {SEASON}: biggest issues, in wins lost",
                          "Wins lost vs. an average FBS team over the games affected. Whiskers = ±1 noise "
                          "(11-game sample). *November items overlap the season-long items.")
    ax = content_axes(fig, top, 0.37, 0.92, 0.6)
    ys = np.arange(n)[::-1]
    xmax = (df["wins"] + df["noise_wins"].fillna(0)).max() * 1.18
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, n - 0.4)
    th = thickness_units(ax)
    for y, (_, r) in zip(ys, df.iterrows()):
        bar(ax, y, r["wins"], th, EVIDENCE[r["evidence"]])
        if not np.isnan(r["noise_wins"]):
            ax.plot([max(r["wins"] - r["noise_wins"], 0), r["wins"] + r["noise_wins"]], [y, y],
                    color=INK_2, linewidth=1, solid_capstyle="butt", zorder=3)
        end = r["wins"] + (0 if np.isnan(r["noise_wins"]) else r["noise_wins"])
        ax.text(end + xmax * 0.012, y, f"{r['wins']:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, df["label"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("wins lost")
    hairline_grid(ax, "x")
    legend_items(fig, [("strong evidence", EVIDENCE["strong"]), ("moderate", EVIDENCE["moderate"]),
                       ("weak / exploratory", EVIDENCE["weak"])], y=top)
    save(fig, "1_ranked_issues", df[["rank", "section", "issue", "pts_per_game", "games_affected",
                                     "wins", "noise_wins", "evidence"]])


# --- 2. passing by game ---------------------------------------------------------------

def vt_game_points() -> pd.DataFrame:
    plays = load_plays()
    gp = game_points(prepare(plays[plays["season"] == SEASON]))
    games = pd.read_parquet(config.ROOT / "data" / "interim" / "games.parquet").set_index("id")
    vt = gp[(gp["team"] == TEAM)].copy()
    vt["date"] = eastern(vt["game_id"].map(games["start_date"]))
    home = vt["game_id"].map(games["home_team"])
    vt["opponent"] = np.where(home == TEAM, vt["game_id"].map(games["away_team"]), home)
    return vt


def chart_passing_by_game(vt: pd.DataFrame) -> None:
    d = vt[(vt["unit"] == "offense") & (vt["play_family"] == "pass")].sort_values("date")
    d = d.assign(pts_vs_avg=-d["pts"], month=d["date"].dt.month)  # flip: + = better than average
    n = len(d)
    fig, top = new_figure(8, 4.9, f"{TEAM} {SEASON}: passing offense, game by game",
                          "Points per game vs. an average FBS passing offense, opponent-adjusted "
                          "(above 0 = better). FBS games only.")
    ax = content_axes(fig, top, 0.09, 0.98, 0.85)
    lim = np.ceil(d["pts_vs_avg"].abs().max() / 5) * 5 + 2
    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylim(-lim, lim)
    th = thickness_units(ax, horizontal=False, share=0.55)
    for x, v in enumerate(d["pts_vs_avg"]):
        bar(ax, x, v, th, BLUE if v >= 0 else RED, horizontal=False)
    ax.axhline(0, color=AXIS, linewidth=1)
    split_at = int((d["month"] < 11).sum())
    ax.axvline(split_at - 0.5, color=AXIS, linewidth=1)
    early, late = d["pts_vs_avg"].iloc[:split_at].mean(), d["pts_vs_avg"].iloc[split_at:].mean()
    ax.text(split_at / 2 - 0.5, lim * 0.93, f"Sep–Oct: {early:+.1f} pts/game", ha="center", fontsize=9.5, color=INK)
    ax.text(split_at + (n - split_at) / 2 - 0.5, lim * 0.93, f"November: {late:+.1f} pts/game",
            ha="center", fontsize=9.5, color=INK)
    labels = [f"{o.replace(' ', chr(10)) if len(o) > 8 else o}\n{dt:%b %-d}"
              for o, dt in zip(d["opponent"], d["date"])]
    ax.set_xticks(range(n), labels, fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("points vs. average")
    hairline_grid(ax, "y")
    legend_items(fig, [("better than average", BLUE), ("worse than average", RED)], y=top)
    save(fig, "2_passing_by_game", d[["date", "opponent", "pts_vs_avg"]].assign(date=d["date"].dt.date))


# --- 3. how unusual is the November drop ---------------------------------------------------

def chart_swing_distribution() -> None:
    s = pd.read_parquet(PROCESSED / "season_split.parquet")
    s = s[(s["unit"] == "offense") & (s["family"] == "pass") & s["swing_percentile"].notna()]
    vt = s[(s["team"] == TEAM) & (s["season"] == SEASON)].iloc[0]
    rank = int((s["swing"] >= vt["swing"]).sum())
    fig, top = new_figure(8, 4.6, "How unusual is VT's November passing drop?",
                          f"Change in passing offense from Sep–Oct to November (points/game; right = got "
                          f"worse), all {len(s)} FBS team-seasons 2022–{SEASON}.")
    ax = content_axes(fig, top, 0.08, 0.97, 0.6, legend=False)
    edges = np.arange(np.floor(s["swing"].min()), np.ceil(s["swing"].max()) + 1.5, 1.5)
    counts, _ = np.histogram(s["swing"], bins=edges)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, counts.max() * 1.25)
    width = (edges[1] - edges[0])
    pxx, _ = px_per_unit(ax)
    gap = 2 / pxx  # 2px surface gap between adjacent bars
    for left, c in zip(edges[:-1], counts):
        bar(ax, left + width / 2, c, width - gap, CONTEXT, horizontal=False)
    ax.axvline(vt["swing"], color=BLUE, linewidth=2)
    ax.text(vt["swing"] - 0.4, counts.max() * 1.12,
            f"{TEAM} {SEASON}: +{vt['swing']:.1f}\n{ordinal(rank)}-largest of {len(s)}",
            ha="right", va="top", fontsize=9.5, color=INK)
    ax.set_xlabel("late-season change in passing offense (points/game, + = worse)")
    ax.set_ylabel("team-seasons")
    hairline_grid(ax, "y")
    save(fig, "3_swing_distribution", s[["season", "team", "swing", "p_value", "base_rate_p"]])


# --- 4. does EPA track the scoreboard -----------------------------------------------------

def epa_margins() -> pd.DataFrame:
    plays = load_plays()
    rows = []
    for y in config.SEASONS:
        gp = game_points(prepare(plays[plays["season"] == y]))
        tot = gp[gp["play_family"] == "all"].groupby(["team", "game_id"])["pts"].sum()
        rows.append((-tot.groupby("team").mean()).rename("epa_margin").reset_index().assign(season=y))
    luck = pd.read_parquet(PROCESSED / "luck.parquet")[["season", "team", "margin_per_game"]]
    return pd.concat(rows).merge(luck, on=["season", "team"])


def chart_validation(m: pd.DataFrame) -> None:
    r = m["epa_margin"].corr(m["margin_per_game"])
    fig, top = new_figure(6.6, 6.8, "EPA tracks the scoreboard",
                          f"Every FBS team-season 2022–{SEASON}: scrimmage EPA margin vs. actual scoring "
                          f"margin per FBS game (r = {r:.2f}). Diagonal = perfect agreement.")
    ax = content_axes(fig, top, 0.13, 0.96, 0.65)
    lim = np.ceil(max(m["epa_margin"].abs().max(), m["margin_per_game"].abs().max()) / 10) * 10
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.plot([-lim, lim], [-lim, lim], color=AXIS, linewidth=1, zorder=1)
    other = m[m["team"] != TEAM]
    ax.scatter(other["epa_margin"], other["margin_per_game"], s=64, c=CONTEXT,
               edgecolors=SURFACE, linewidths=2, zorder=2)
    vt = m[m["team"] == TEAM].sort_values("season")
    ax.scatter(vt["epa_margin"], vt["margin_per_game"], s=64, c=BLUE, edgecolors=SURFACE,
               linewidths=2, zorder=3)
    placed = []
    for _, row in vt.iterrows():
        xy = (row["epa_margin"], row["margin_per_game"])
        # a VT point within 2 points of one already labelled gets its label on the left
        near = any(abs(xy[0] - p[0]) < 2 and abs(xy[1] - p[1]) < 2 for p in placed)
        ax.annotate(f"VT {row['season']}", xy, xytext=(-8, -3) if near else (8, -3),
                    textcoords="offset points", fontsize=9, color=INK, ha="right" if near else "left")
        placed.append(xy)
    ax.set_xlabel("EPA margin per game (scrimmage plays only)")
    ax.set_ylabel("actual scoring margin per game")
    hairline_grid(ax, "both")
    legend_items(fig, [(TEAM, BLUE), ("other FBS team-seasons", CONTEXT)], y=top, marker="o")
    save(fig, "4_epa_vs_scoreboard", m)


# --- 5. model: what cost VT wins ------------------------------------------------------------

FEATURE_LABELS = {
    "off_early_rush_epa": "Offense: early-down runs", "off_early_pass_epa": "Offense: early-down passes",
    "off_late_rush_epa": "Offense: 3rd/4th-down runs", "off_late_pass_epa": "Offense: 3rd/4th-down passes",
    "off_rz_epa": "Offense: red zone", "off_turnovers": "Offense: turnovers lost",
    "def_early_rush_epa": "Defense: early-down runs", "def_early_pass_epa": "Defense: early-down passes",
    "def_late_rush_epa": "Defense: 3rd/4th-down runs", "def_late_pass_epa": "Defense: 3rd/4th-down passes",
    "def_rz_epa": "Defense: red zone", "def_takeaways": "Defense: takeaways",
}


def chart_model() -> None:
    shap_vt = pd.read_csv(PROCESSED / f"shap_vt_{SEASON}.csv")
    metrics = json.loads((PROCESSED / "model_metrics.json").read_text())
    wins = shap_vt[list(FEATURE_LABELS)].sum().sort_values()
    n = len(wins)
    auc = metrics["holdout_2026"]["gbm"]["auc"]
    agree = metrics["vt_agreement"]["pearson"]
    fig, top = new_figure(8, 0.36 * n + 2.2, f"Win model: what cost {TEAM} wins in {SEASON}",
                          f"SHAP contributions summed over 11 FBS games: wins vs. an average team. Model "
                          f"trained on 2022–25 (2026 AUC {auc:.2f}); agrees with the EPA issue list at "
                          f"r = {agree:.2f}.")
    ax = content_axes(fig, top, 0.33, 0.94, 0.6)
    lim = wins.abs().max() * 1.3
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.6, n - 0.4)
    th = thickness_units(ax)
    for y, (feat, v) in enumerate(wins.items()):
        bar(ax, y, v, th, BLUE if v >= 0 else RED)
        ax.text(v + (lim * 0.02 if v >= 0 else -lim * 0.02), y, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9, color=INK)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(range(n), [FEATURE_LABELS[f] for f in wins.index])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("wins gained (+) / lost (−)")
    hairline_grid(ax, "x")
    legend_items(fig, [("helped", BLUE), ("hurt", RED)], y=top)
    save(fig, "5_model_shap", wins.rename("wins").rename_axis("feature").reset_index()
         .assign(label=lambda d: d["feature"].map(FEATURE_LABELS)))


# --- 6. luck ---------------------------------------------------------------------------------

def chart_luck() -> None:
    luck = pd.read_parquet(PROCESSED / "luck.parquet")
    vt = luck[luck["team"] == TEAM].sort_values("season")
    fig, top = new_figure(7, 4.4, f"{TEAM}: actual vs. expected wins (FBS games)",
                          "Expected = Pythagorean wins from points scored and allowed. "
                          "The gap between them is luck (close games, bounces).")
    ax = content_axes(fig, top, 0.1, 0.97, 0.5)
    x = np.arange(len(vt))
    ax.set_xlim(-0.6, len(vt) - 0.4)
    ax.set_ylim(0, max(vt["wins"].max(), vt["pythag_wins"].max()) + 2)
    dx = 0.07  # small sideways offset so equal values (2026) don't hide each other
    for xi, (_, r) in zip(x, vt.iterrows()):
        ax.plot([xi - dx, xi + dx], [r["wins"], r["pythag_wins"]], color=AXIS, linewidth=2, zorder=1)
        ax.text(xi + 0.2, (r["wins"] + r["pythag_wins"]) / 2, f"{r['pythag_luck']:+.1f}",
                va="center", fontsize=9, color=INK)
    ax.scatter(x + dx, vt["pythag_wins"], s=90, c=ORANGE, edgecolors=SURFACE, linewidths=2, zorder=3)
    ax.scatter(x - dx, vt["wins"], s=90, c=BLUE, edgecolors=SURFACE, linewidths=2, zorder=4)
    ax.set_xticks(x, vt["season"].astype(str))
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("wins")
    hairline_grid(ax, "y")
    legend_items(fig, [("actual wins", BLUE), ("expected (Pythagorean) wins", ORANGE)], y=top, marker="o")
    save(fig, "6_luck", vt[["season", "games", "wins", "pythag_wins", "pythag_luck",
                            "one_score_games", "one_score_wins"]])


def main() -> None:
    chart_issues()
    vt = vt_game_points()
    chart_passing_by_game(vt)
    chart_swing_distribution()
    chart_validation(epa_margins())
    chart_model()
    chart_luck()


if __name__ == "__main__":
    main()
