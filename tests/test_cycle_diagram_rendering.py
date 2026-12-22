"""Cycle diagrams of a real operating point render with the dartwork-mpl release the project requires.

The state labels of a cycle (compressor and expansion-valve inlet and outlet) stand a fixed
distance in points from their states. A row without refrigerant states draws only the
saturation dome, so these tests draw a converged operating point of the model.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from enex_analysis import visualization as viz  # noqa: E402
from enex_analysis.api.routers import ashpb_router as router_mod  # noqa: E402
from enex_analysis.tmhp.air_source_heat_pump_boiler import AirSourceHeatPumpBoiler  # noqa: E402
from enex_analysis.tmhp.visualization import plot_ph_diagram, plot_th_diagram  # noqa: E402

STATE_UNITS = ("[Pa]", "[J/kg]", "[°C]", "[J/(kg·K)]")
STATE_LABELS = ["cmp,in", "cmp,out", "exp,in", "exp,out"]


@pytest.fixture(scope="module")
def operating_point() -> dict[str, Any]:
    """Solve with the R134a refrigerant used by the cycle diagram route."""
    model = AirSourceHeatPumpBoiler(ref="R134a")
    assert model.ref == "R134a"
    row = model.analyze_steady(T_tank_w=50.0, T0=7.0, Q_ref_tank=4000.0)
    assert isinstance(row, dict) and row["converged"] and row["hp_is_on"]
    return {k: v for k, v in row.items() if k.endswith(STATE_UNITS)} | {"hp_is_on": True}


PLOTS: dict[str, Callable[..., Any]] = {
    "TMHP P-h": plot_ph_diagram,
    "TMHP T-h": plot_th_diagram,
    "enex P-h": viz.plot_ph_diagram,
    "enex T-h": viz.plot_th_diagram,
    "enex T-s": viz.plot_ts_diagram,
}


@pytest.mark.parametrize("plot", PLOTS.values(), ids=PLOTS.keys())
def test_each_cycle_plot_labels_the_four_states_of_an_operating_point(plot, operating_point):
    """Every cycle plot draws the operating point with its compressor and valve state labels."""
    fig, ax = plt.subplots()
    try:
        plot(ax, operating_point, "R134a")
        assert sorted(t.get_text() for t in ax.texts) == STATE_LABELS
    finally:
        plt.close(fig)


@pytest.mark.parametrize("dpi", [72, 300])
@pytest.mark.parametrize("plot", [viz.plot_ph_diagram, viz.plot_th_diagram, viz.plot_ts_diagram])
def test_labels_keep_their_distance_in_points_at_any_resolution(plot, dpi, operating_point):
    """Inlet and outlet labels stand 4 pt beside their states, the bound labels 2 pt off their lines."""
    fig, ax = plt.subplots(dpi=dpi)
    bounds = {"T_cond_bound": {"val": 55.0, "label": "hot"}, "T_evap_bound": {"val": 2.0, "label": "cold"}}
    try:
        plot(ax, operating_point, "R134a", **({} if plot is viz.plot_ph_diagram else bounds))
        expected = {
            "cmp,in": (4, 0),
            "cmp,out": (4, 0),
            "exp,in": (-4, 0),
            "exp,out": (-4, 0),
            "hot": (4, 2),
            "cold": (4, -2),
        }
        for text in ax.texts:
            name, at = text.get_text().split(":")[0], text.get_position()
            base = ax.get_yaxis_transform() if name in ("hot", "cold") else ax.transData
            shift = (text.get_transform().transform(at) - base.transform(at)) * 72 / dpi
            np.testing.assert_allclose(shift, expected[name], atol=1e-6)
        assert len(ax.texts) == (4 if plot is viz.plot_ph_diagram else 6)
    finally:
        plt.close(fig)


def test_cycle_diagram_route_draws_an_operating_point(monkeypatch, tmp_path, operating_point):
    """``/cycle-diagram`` draws the row's states on both panels and returns the figure as an SVG."""
    frame = pd.DataFrame(
        {
            "time_h": [0.0, 1.0],
            "E_tot [W]": 1000.0,
            "E_cmp [W]": 1000.0,
            "cop_sys [-]": 3.0,
            **{k: v for k, v in operating_point.items()},
        }
    )
    path = tmp_path / "annual_results.csv"
    frame.to_csv(path, index=False)
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    saved: list[list[list[str]]] = []
    savefig = Figure.savefig

    def recording_savefig(fig, *args, **kwargs):
        saved.append([sorted(t.get_text() for t in ax.texts) for ax in fig.axes])
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", recording_savefig)
    out = router_mod.generate_cycle_diagram(router_mod.CycleDiagramRequest(index=0))
    assert saved == [[STATE_LABELS, STATE_LABELS]]
    assert out["svg"].lstrip().startswith("<?xml") and "<svg" in out["svg"]
