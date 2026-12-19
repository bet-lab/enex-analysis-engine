"""Catalog-curve plots render with the dartwork-mpl release the project requires."""

from __future__ import annotations

import matplotlib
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
