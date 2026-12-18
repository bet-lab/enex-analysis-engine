"""Cycle plots keep real zero values (0 °C, 0 kJ/kg) instead of dropping them as 'falsy'."""

from __future__ import annotations

import math

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from enex_analysis import visualization as viz  # noqa: E402


@pytest.fixture
def captured(monkeypatch):
    """Capture the point dictionaries handed to the drawing helper instead of rendering them."""
    seen: dict[str, dict[str, float]] = {}

    def fake_draw(_ax, pts_x, pts_y, *_args, **_kwargs) -> None:
        seen["x"], seen["y"] = dict(pts_x), dict(pts_y)

    monkeypatch.setattr(viz, "_draw_cycle_lines_and_annotations", fake_draw)
    return seen


@pytest.fixture
def axes():
    """A fresh matplotlib axes, closed afterwards."""
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def test_ts_diagram_keeps_zero_celsius_evaporator_temperature(captured, axes):
    """A 0 °C saturation temperature with entropy supplied is plotted at 0 °C, not NaN."""
    result = {"T_ref_evap_sat [°C]": 0.0, "s_ref_evap_sat [J/(kg·K)]": 1500.0}
    viz.plot_ts_diagram(axes, result, "R134a")
    assert captured["y"]["1_star"] == 0.0
    assert captured["x"]["1_star"] == pytest.approx(1.5)


def test_ts_diagram_prefers_the_primary_key_and_falls_back_to_the_legacy_key(captured, axes):
    """Primary names win when present; legacy names are used only when the primary is absent."""
    viz.plot_ts_diagram(axes, {"T1 [°C]": 7.0, "s1 [J/(kg·K)]": 1700.0}, "R134a")
    assert captured["y"]["1"] == 7.0
    viz.plot_ts_diagram(axes, {"T_ref_cmp_in [°C]": 0.0, "T1 [°C]": 7.0}, "R134a")
    assert captured["y"]["1"] == 0.0


def test_ts_diagram_reports_absent_points_as_nan(captured, axes):
    """A point with no data stays NaN so its segment is skipped explicitly."""
    viz.plot_ts_diagram(axes, {}, "R134a")
    assert all(math.isnan(v) for v in captured["y"].values())


def test_ph_diagram_keeps_zero_valued_enthalpy_and_pressure(captured, axes):
    """The P–h path has the same fallback and must keep a true zero."""
    result = {"h_ref_cmp_in [J/kg]": 0.0, "P_ref_cmp_in [Pa]": 400000.0}
    viz.plot_ph_diagram(axes, result, "R134a")
    assert captured["x"]["1"] == 0.0
    assert captured["y"]["1"] == pytest.approx(400.0)


def test_none_entries_count_as_absent(captured, axes):
    """A JSON-style ``None`` is treated as no value, not multiplied."""
    viz.plot_ph_diagram(axes, {"h_ref_cmp_in [J/kg]": None, "h1 [J/kg]": 250000.0}, "R134a")
    assert captured["x"]["1"] == pytest.approx(250.0)
