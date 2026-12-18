"""Regression contracts for the third review of the storage-tank engine (PR #20).

T1 inlet overrides, T2 ownership of converted electricity, T3 PV ledger
inputs, T4 mixing valve at a hot cold port, T5 re-post-processing split rows,
T6 reprocessing pieces, T7 live configuration, T9 aggregation witnesses.
"""

from __future__ import annotations

import pytest
from tank_checks import RHO_C
from test_tank_review_fixes import one_step
from test_tank_review_r2 import SPLIT_RUN, _Column, _Exergy, _Rule, preheat_system_residual
from test_tank_solar_pv import BASE, assert_closed

from enex_analysis.dynamic_context import SolarCollectorMainsPreheat, SubsystemExergy, flow_exergy
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.tmhp.subsystems import SolarThermalCollector, UVLamp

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


# ------------------------------------- T2 ownership of converted electricity


def _with_lamp(extra):
    lamp = UVLamp(lamp_watts=100.0, exposure_sec=3600.0, period_sec=3600.0, num_switching=1)
    return ElectricBoiler(**BASE, subsystems={"lamp": lamp, "extra": extra})


@pytest.mark.parametrize(
    "extra, match",
    [
        pytest.param(_Column("X_uv [W]"), "derives from 'E_uv", id="result"),
        pytest.param(_Exergy("X_uv [W]", 2.0), "electricity of subsystem 'lamp'", id="exergy"),
        pytest.param(_Rule("E_custom [W]", {"X_uv [W]": "sum"}), "belongs to subsystem 'lamp'", id="rule"),
    ],
)
def test_lamp_exergy_converted_by_the_host_belongs_to_the_lamp(extra, match):
    """X_uv derives from the lamp's E_uv: another device may not replace it (1→100 W, 100→2 W, 100→300 W)."""
    with pytest.raises(ValueError, match=match):
        _with_lamp(extra).analyze_dynamic(*SPLIT_RUN)


def test_lamp_alone_reports_its_electricity_as_exergy():
    df = _with_lamp(_Column("E_custom [W]")).analyze_dynamic(*SPLIT_RUN)
    assert df["n_pieces [-]"].iloc[0] == 3
    assert df["E_uv [W]"].iloc[0] == df["X_uv [W]"].iloc[0] == 100.0


@pytest.mark.parametrize("column", ["X_heater [W]", "X_stc_pump [W]"])
def test_converted_columns_of_the_host_and_of_the_collector_are_owned(column):
    """X_heater belongs to the host; X_stc_pump to the collector, not to a third device."""
    model = EB_STC_tank(
        stc=SolarThermalCollector(preheat_start_hour=0.0), **BASE, subsystems={"x": _Exergy(column, 1.0)}
    )
    with pytest.raises(ValueError, match="reserved|electricity of subsystem 'stc'"):
        one_step(model)


@pytest.mark.parametrize("make", [lambda: EB_STC_tank, lambda: EB_STC_preheat])
def test_collector_may_report_its_own_converted_pump_exergy(make):
    """The built-in collector writes X_stc_pump next to the host's conversion of its E_stc_pump."""
    model = make()(stc=SolarThermalCollector(preheat_start_hour=0.0), **BASE)
    r = one_step(model, T_init=40.0)
    assert r["E_stc_pump [W]"] > 0
    assert r["X_stc_pump [W]"] == r["E_stc_pump [W]"]


def test_subsystem_result_named_like_internal_refill_state_is_kept():
    """The refill hysteresis is run state, not a row entry: a result '_is_refilling' survives."""
    df = ElectricBoiler(**BASE, subsystems={"c": _Column("_is_refilling")}).analyze_dynamic(*SPLIT_RUN)
    assert df["_is_refilling"].iloc[0] == 1.0
    assert "_is_refilling" not in ElectricBoiler(**BASE).analyze_dynamic(*SPLIT_RUN).columns
