"""Cycle diagrams of a real operating point render with the dartwork-mpl release the project requires.

The state labels of a cycle (compressor and expansion-valve inlet and outlet) are placed
with ``dartwork_mpl.make_offset``;
a row without refrigerant states draws only the saturation dome and never reaches
that call, so these tests draw a converged operating point of the model.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import matplotlib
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
