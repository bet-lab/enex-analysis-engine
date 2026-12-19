"""Catalog-curve plots render with the dartwork-mpl release the project requires."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from enex_analysis.components.fan import Fan  # noqa: E402
from enex_analysis.components.pump import Pump  # noqa: E402

CM = 1 / 2.54  # inches per centimetre


@pytest.fixture
def shown(monkeypatch):
    """Record the figures handed to ``plt.show`` instead of opening a window."""
    figures: list[matplotlib.figure.Figure] = []
    monkeypatch.setattr(plt, "show", lambda *_a, **_k: figures.append(plt.gcf()))
    yield figures
    plt.close("all")


def pixels(fig) -> np.ndarray:
    """Draw ``fig`` now and return its RGBA pixels."""
    fig.canvas.draw()
    out: np.ndarray = np.array(fig.canvas.buffer_rgba())  # a copy
    return out


@pytest.fixture
def shown_pixels(monkeypatch):
    """Record each figure handed to ``plt.show`` with the pixels drawn at that moment."""
    shows: list[tuple[matplotlib.figure.Figure, np.ndarray]] = []
    monkeypatch.setattr(plt, "show", lambda *_a, **_k: shows.append((plt.gcf(), pixels(plt.gcf()))))
    yield shows
    plt.close("all")


def drawn_series(ax) -> tuple[int, int]:
    """Number of scatter collections and fitted lines on ``ax``."""
    return len(ax.collections), len(ax.lines)


def test_pump_graph_draws_every_pump_at_ten_by_five_centimetres(shown):
    """Both catalog pumps appear as data points and a fitted curve on one 10 cm × 5 cm figure."""
    pump = Pump()
    pump.show_graph()
    assert len(shown) == 1
    fig = shown[0]
    assert fig.get_size_inches() == pytest.approx((10 * CM, 5 * CM), rel=1e-12)
    (ax,) = fig.axes
    n = len(pump.pump_list)
    assert drawn_series(ax) == (n, n)


def test_fan_graph_draws_each_curve_only_for_the_fans_that_have_it(shown):
    """Pressure and efficiency panels show the fans that tabulate them; a power-only fan is left out."""
    fan = Fan()
    fan.show_graph()
    assert len(shown) == 1
    fig = shown[0]
    assert fig.get_size_inches() == pytest.approx((15 * CM, 5 * CM), rel=1e-12)
    assert len(fig.axes) == 2
    for ax, key in zip(fig.axes, ("pressure", "efficiency"), strict=True):
        n = sum(key in f for f in fan.fan_list)
        assert n >= 1
        assert drawn_series(ax) == (n, n)


def covered(fig) -> list[tuple[str, int, int]]:
    """Per panel: its y label, and the data points and fitted-curve samples inside its legend box."""
    fig.canvas.draw()
    out = []
    for ax in fig.axes:
        box = ax.get_legend().get_window_extent()
        points = [p for c in ax.collections for p in c.get_offset_transform().transform(c.get_offsets())]
        samples = [p for line in ax.lines for p in line.get_transform().transform(line.get_xydata())]
        out.append((ax.get_ylabel(), sum(box.contains(*p) for p in points), sum(box.contains(*p) for p in samples)))
    return out


@pytest.mark.parametrize("cls", [Pump, Fan], ids=["pump", "fan"])
def test_legends_leave_every_point_and_curve_visible_under_default_settings(shown, cls):
    """With matplotlib's default settings, no legend covers a data point or a fitted-curve sample.

    The graphs bring their own style; the caller's settings are left as they were.
    """
    with plt.style.context("default"):
        before = dict(matplotlib.rcParams)
        cls().show_graph()
        assert dict(matplotlib.rcParams) == before
    (fig,) = shown
    assert [(n_points, n_samples) for _, n_points, n_samples in covered(fig)] == [(0, 0)] * len(fig.axes)


CALLER_STYLES = {
    "dark_background": "dark_background",
    "legend_upper_right": {"legend.loc": "upper right"},
    "large_fonts": {"font.size": 24, "xtick.labelsize": 24, "ytick.labelsize": 24},
}


def shown_under(style, cls, shows: list[tuple[matplotlib.figure.Figure, np.ndarray]]) -> np.ndarray:
    """Pixels of ``cls().show_graph()`` drawn at ``plt.show`` under the caller ``style``; the caller's rcParams stay."""
    with plt.style.context(style, after_reset=True):
        before = dict(matplotlib.rcParams)
        cls().show_graph()
        assert dict(matplotlib.rcParams) == before
    return shows[-1][1]


@pytest.mark.parametrize("style", CALLER_STYLES.values(), ids=CALLER_STYLES.keys())
@pytest.mark.parametrize("cls", [Pump, Fan], ids=["pump", "fan"])
def test_graph_is_the_same_picture_under_a_caller_style(shown_pixels, cls, style):
    """A dark theme, a legend position or large fonts set by the caller do not reach the graph.

    Under ``dark_background`` the axis labels and ticks would otherwise be white on the
    graph's white face, and under ``legend.loc="upper right"`` a legend would cover data.
    """
    expected = shown_under("default", cls, shown_pixels)
    assert np.array_equal(shown_under(style, cls, shown_pixels), expected)


@pytest.mark.parametrize("style", ["default", *CALLER_STYLES.values()], ids=["default", *CALLER_STYLES.keys()])
@pytest.mark.parametrize("cls", [Pump, Fan], ids=["pump", "fan"])
def test_a_redraw_after_show_keeps_the_graph(shown_pixels, cls, style):
    """Redrawn after ``show`` returned (a window resize, a notebook re-render), the graph keeps its ticks.

    The automatic tick count depends on the tick-label size; read from the caller's
    settings at the redraw, it dropped the pump's y ticks from six to three.
    """
    at_show = shown_under(style, cls, shown_pixels)
    with plt.style.context(style, after_reset=True):
        assert np.array_equal(pixels(shown_pixels[-1][0]), at_show)
