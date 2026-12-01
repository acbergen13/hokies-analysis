"""Tests for chart helpers that affect what a chart says."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.charts import bar, ordinal  # noqa: E402


def test_ordinal_suffixes():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 102, 111)] == \
        ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "102nd", "111th"]


def test_bar_spans_exactly_zero_to_value():
    fig, ax = plt.subplots()
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    bar(ax, 0, -7.5, 1.0, "#000000", horizontal=False)
    bar(ax, 2, 4.0, 1.0, "#000000", horizontal=True)
    v, h = ax.patches
    vy = v.get_path().vertices[:, 1]
    hx = h.get_path().vertices[:, 0]
    assert vy.min() == -7.5 and vy.max() == 0
    assert hx.min() == 0 and hx.max() == 4.0
    plt.close(fig)
