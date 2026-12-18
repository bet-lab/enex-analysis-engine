"""Regression contracts for the third review of the storage-tank engine (PR #20).

T1 inlet overrides, T2 ownership of converted electricity, T3 PV ledger
inputs, T4 mixing valve at a hot cold port, T5 re-post-processing split rows,
T6 reprocessing pieces, T7 live configuration, T9 aggregation witnesses.
"""

from __future__ import annotations

import pytest
from tank_checks import RHO_C
from test_tank_review_fixes import one_step
from test_tank_review_r2 import preheat_system_residual
from test_tank_solar_pv import BASE, assert_closed

from enex_analysis.dynamic_context import SolarCollectorMainsPreheat, SubsystemExergy, flow_exergy
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.tmhp.subsystems import SolarThermalCollector

HOUR = 3600


# ----------------------------------------------------- T1 inlet overrides


class _InlineHeater:
    """Electric heater on the makeup line raising the mains by 5 K, with its own exergy ledger."""

    def step(self, ctx, ctrl, dt, T_in):
        return {"T_tank_w_in_override_K": T_in + 5.0, "E_subsystem": lambda _T, dV: RHO_C * 5.0 * dV}

    def calc_exergy(self, df, T0_K):
        G = RHO_C * df["dV_tank_w_in [m3/s]"]
        T = df["T_sup_w [°C]"] + 273.15
        E = df["E_sub_boost [W]"]
        Xc = (E + flow_exergy(G, T, T0_K) - flow_exergy(G, T + 5.0, T0_K)).where(E > 0, 0.0)
        return SubsystemExergy(columns={"Xc_boost [W]": Xc}, X_tot_add=E)


def _inlet_devices(keys):
    collector = SolarCollectorMainsPreheat(
        SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0, dV_stc_w=1e-4)
    )
    devices = {"stc": collector, "boost": _InlineHeater()}
    return ElectricBoiler(**BASE, subsystems={k: devices[k] for k in keys})


@pytest.mark.parametrize("keys", [("stc", "boost"), ("boost", "stc")])
def test_two_inlet_overrides_in_one_piece_are_rejected(keys):
    """Two devices heating the makeup line both received the mains: 900–1,181 W were silently lost."""
    with pytest.raises(ValueError, match="override the makeup inlet"):
        one_step(_inlet_devices(keys))


@pytest.mark.parametrize("key", ["stc", "boost"])
def test_each_inlet_override_alone_closes_inlet_energy_and_exergy(key):
    """Either device alone bills exactly the heat it adds to the makeup and closes the system ledger."""
    r = one_step(_inlet_devices((key,)))
    G = RHO_C * r["dV_tank_w_in [m3/s]"]
    solar = r.get("Q_sol_stc [W]", 0.0) - r.get("Q_l_stc [W]", 0.0)
    assert r["E_sub [W]"] + solar == pytest.approx(G * (r["T_tank_w_in [°C]"] - 15.0), rel=1e-12, abs=1e-9)
    for col in ["X_sol_stc", "X_l_stc", "Xc_stc", "Xc_boost"]:
        r[col + " [W]"] = r.get(col + " [W]", 0.0)
    assert preheat_system_residual(r) - r["Xc_boost [W]"] == pytest.approx(0.0, abs=1e-9)
    assert r["solver_converged [-]"]


def test_inlet_override_check_runs_per_piece():
    """Overrides in different pieces are fine: only one device heats the makeup at a time."""

    class _Late(_InlineHeater):
        def step(self, ctx, ctrl, dt, T_in):
            out = super().step(ctx, ctrl, dt, T_in)
            return out if ctx.current_time_s >= 1800 else {**out, "T_tank_w_in_override_K": None, "E_subsystem": 0.0}

        def breakpoints(self, t0, t1):
            return [1800.0] if t0 < 1800.0 < t1 else []

    collector = SolarCollectorMainsPreheat(
        SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=0.5, dV_stc_w=1e-4)
    )
    model = ElectricBoiler(**BASE, subsystems={"stc": collector, "boost": _Late()})
    df = model.analyze_dynamic(HOUR, HOUR, 60.0, [("00:00", "01:00", 1.0)], [20.0], I_DN_schedule=[800.0])
    assert df["n_pieces [-]"].iloc[0] == 2
    assert_closed(df, model)
