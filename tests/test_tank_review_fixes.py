"""Regression contracts for the storage-tank review findings (PR #20).

Thermostat cutoff carried to the next step (R1), duty-cycled mains preheat
(R2), preheat without makeup and valve semantics (R3), grid-import round-off
(R4), direct gas-boiler inputs (R5), step-averaged schedules (R6),
environment inputs (R7), compatibility (R8), one subsystem per kind (R9) and
the exact tank update for a small loss coefficient (R10).
"""

from __future__ import annotations

from decimal import Decimal, getcontext

import numpy as np
import pandas as pd
import pytest
from tank_checks import RHO_C, flow, iso9806_outlet_K, noon_sun_clock
from test_tank_electric import boiler
from test_tank_solar_pv import BASE, assert_closed, collector_energy_residual, pv_model

from enex_analysis import dynamic_context
from enex_analysis.dynamic_context import (
    PeriodicSchedule,
    determine_heat_source_on_off,
    dhw_schedule,
)
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.enex_functions import update_tank_temperature
from enex_analysis.gas_boiler import GasBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.tmhp.dhw import build_dhw_usage_ratio
from enex_analysis.tmhp.subsystems import EnergyStorageSystem, SolarThermalCollector, UVLamp
from enex_analysis.tmhp.uv_treatment import calc_uv_lamp_power

HOUR = 3600


def one_step(model, *, T_init=60.0, frac=1.0, dt=60, T_sup=15.0, I_DN=800.0, T0=20.0, level=1.0) -> pd.Series:
    """One step with an all-day draw at ``frac``; returns the result row."""
    return model.analyze_dynamic(
        dt,
        dt,
        T_init,
        [("00:00", "24:00", frac)],
        [T0],
        I_DN_schedule=[I_DN],
        T_sup_w_schedule=[T_sup],
        tank_level_init=level,
    ).iloc[0]


def preheat(**kw) -> EB_STC_preheat:
    """Electric boiler with an always-open mains-preheat collector."""
    return EB_STC_preheat(stc=SolarThermalCollector(preheat_start_hour=0.0, **kw), **BASE)


# ------------------------------------------------------- R1 thermostat cutoff


def gas_cutoff_run(T_sup: float, irr: float) -> pd.DataFrame:
    """Reviewer case: the burner reaches 65 °C within the first hour, a full draw follows."""
    model = GasBoilerTank(
        **noon_sun_clock(), stc=SolarThermalCollector(preheat_start_hour=0.0), T_sup_w=T_sup, dV_mix_w_out_max=1e-4
    )
    return model.analyze_dynamic(7200, 3600, 45.0, [("01:00", "02:00", 1.0)], [20.0, 20.0], I_DN_schedule=[irr, 0.0])


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize("T_sup", [10.0, 15.0])
@pytest.mark.parametrize("irr", [120.0, 130.0, 150.0, 200.0, 600.0, 800.0])
def test_step_after_cutoff_matches_start_at_bound(T_sup, irr):
    """After an in-step cutoff the next step equals a step started exactly at the bound."""
    df = gas_cutoff_run(T_sup, irr)
    assert df["T_tank_w [°C]"].iloc[0] == pytest.approx(65.0, abs=1e-9)
    control_model = GasBoilerTank(
        **noon_sun_clock(), stc=SolarThermalCollector(preheat_start_hour=0.0), T_sup_w=T_sup, dV_mix_w_out_max=1e-4
    )
    control = control_model.analyze_dynamic(
        3600, 3600, 65.0, [("00:00", "01:00", 1.0)], [20.0], I_DN_schedule=[0.0]
    ).iloc[0]
    second = df.iloc[1]
    assert not second["burner_is_on"]
    assert second["Q_comb_w [W]"] == 0.0
    assert second["E_NG [W]"] == 0.0
    for col in ("T_tank_w [°C]", "Q_mix_w_out_unmet [W]", "Q_tank_loss [W]"):
        assert second[col] == pytest.approx(control[col], rel=1e-9, abs=1e-9)


@pytest.mark.usefixtures("whole_step_pieces")
def test_cutoff_state_is_passed_without_thermostat_tolerance(monkeypatch):
    """The cut-off itself, not the temperature tolerance, switches the next step off."""
    monkeypatch.setattr(dynamic_context, "THERMOSTAT_TOL_K", 0.0)
    df = gas_cutoff_run(10.0, 400.0)
    assert 65.0 - 1e-9 < df["T_tank_w [°C]"].iloc[0] < 65.0  # round-off below the bound
    assert df["Q_comb_w [W]"].iloc[1] == 0.0
    assert not df["burner_is_on"].iloc[1]


def test_thermostat_bounds_tolerate_round_off():
    """A temperature a round-off below the upper bound counts as reaching it."""
    assert not determine_heat_source_on_off(65.0 - 2e-13, 60.0, 65.0, True, 0.0, [(0.0, 24.0)])
    assert determine_heat_source_on_off(60.0 + 2e-13, 60.0, 65.0, False, 0.0, [(0.0, 24.0)])
    assert determine_heat_source_on_off(62.0, 60.0, 65.0, True, 0.0, [(0.0, 24.0)])


@pytest.mark.usefixtures("whole_step_pieces")
def test_electric_cutoff_step_then_heater_off():
    """The electric heater cut off at 60 °C stays off in the next step without a draw."""
    model = boiler(UA_tank=2.0)
    df = model.analyze_dynamic(2 * 1800, 1800, 50.0, [], [20.0, 20.0])
    assert df["T_tank_w [°C]"].iloc[0] == pytest.approx(60.0, abs=1e-9)
    assert df["E_heater [W]"].iloc[1] == 0.0
    assert not df["heater_is_on"].iloc[1]


# ------------------------------------------------- R2 mains preheat at the makeup flow


@pytest.mark.parametrize("frac", [1.0, 0.5, 0.2, 0.05, 0.01, 1e-3, 1e-5])
def test_preheat_makeup_of_any_size_stays_physical(frac):
    """The collector carries the makeup at its own flow: a small makeup leaves it hot, never above the limits.

    In line, the outlet is the ISO 9806 balance at the makeup flow (closed
    form) and enters the tank; a makeup so small that the outlet would reach
    ``T_stc_tank_max`` at the start of the step bypasses the collector and the
    tank receives the mains.  No pump power is spent either way.
    """
    model = preheat()
    stc = model.stc
    r = one_step(model, frac=frac)
    dV_in = r["dV_tank_w_in [m3/s]"]
    assert dV_in > 0
    assert r["E_stc_pump [W]"] == 0.0
    assert r["T_tank_w_in [°C]"] <= stc.T_stc_tank_max
    if r["stc_active [-]"]:
        assert r["stc_duty [-]"] == 1.0
        assert r["dV_stc [m3/s]"] == pytest.approx(dV_in, rel=1e-12)
        T_out = iso9806_outlet_K(stc, r["Q_sol_stc [W]"] / stc.A_stc, 288.15, 293.15, dV_in) - 273.15
        assert r["T_stc_w_out [°C]"] == pytest.approx(T_out, abs=1e-9)
        assert r["T_tank_w_in [°C]"] == r["T_stc_w_out [°C]"]
    else:
        assert r["stc_limit_hold [-]"]
        assert r["T_tank_w_in [°C]"] == 15.0 and r["dV_stc [m3/s]"] == 0.0
    df = r.to_frame().T.infer_objects()
    np.testing.assert_allclose(collector_energy_residual(df), 0.0, atol=1e-9)
    assert_closed(df, model)


def test_preheat_outlet_rises_as_the_makeup_falls():
    """At a smaller makeup the same collector heats the water further and delivers less heat in total."""
    rows = [one_step(preheat(), frac=frac) for frac in (1.0, 0.5, 0.2)]
    assert all(r["stc_active [-]"] for r in rows)
    outlets = [r["T_stc_w_out [°C]"] for r in rows]
    heat = [RHO_C * r["dV_tank_w_in [m3/s]"] * (r["T_tank_w_in [°C]"] - 15.0) for r in rows]
    assert outlets[0] < outlets[1] < outlets[2]
    assert heat[0] > heat[1] > heat[2] > 0


def test_preheat_partial_band_refill_stays_physical():
    """Reviewer case: a level-band top-up of 1.7e-8 m³/s no longer reaches 919 °C.

    Passing the collector at that flow would leave it near its stagnation
    temperature, so the storage limit bypasses it and the tank receives the mains.
    """
    model = GasBoilerTank(
        **noon_sun_clock(),
        stc=SolarThermalCollector(preheat_start_hour=0.0),
        stc_mode="mains_preheat",
        tank_always_full=False,
        tank_level_lower_bound=0.5,
        tank_level_upper_bound=1.0,
    )
    model.dV_tank_w_in_refill = (0.99999 - 0.5) * model.V_tank_full / 60
    df = model.analyze_dynamic(120, 60, 65.0, [], [20.0, 20.0], tank_level_init=0.5, I_DN_schedule=[800.0, 800.0])
    assert flow(df, "dV_tank_w_in [m3/s]")[1] < 1e-7
    assert (df["T_tank_w_in [°C]"] <= model.stc.T_stc_tank_max).all()
    last = df.iloc[1]
    assert last["stc_limit_hold [-]"] and not last["stc_active [-]"]
    assert last["T_tank_w_in [°C]"] == model.T_sup_w
    np.testing.assert_allclose(collector_energy_residual(df), 0.0, atol=1e-9)


@pytest.mark.usefixtures("whole_step_pieces")
def test_preheat_window_part_of_step_splits_the_step():
    """Makeup after the window closes bypasses the collector in its own piece."""
    stc = SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=0.5)
    model = EB_STC_preheat(stc=stc, **BASE)
    r = one_step(model, frac=0.5, dt=HOUR, T_init=45.0)
    first, second = model.pieces.iloc[0], model.pieces.iloc[1]
    assert r["n_pieces [-]"] == 2
    assert first["dt [s]"] == second["dt [s]"] == HOUR / 2
    assert first["T_tank_w_in [°C]"] == first["T_stc_pump_w_out [°C]"] > 15.0
    assert second["T_tank_w_in [°C]"] == 15.0
    assert second["dV_stc [m3/s]"] == 0.0
    assert r["dV_stc [m3/s]"] == pytest.approx(first["dV_tank_w_in [m3/s]"] / 2, rel=1e-12)
    vol = model.pieces["dV_tank_w_in [m3/s]"]
    T_in = (vol * model.pieces["T_tank_w_in [°C]"]).sum() / vol.sum()
    assert r["T_tank_w_in [°C]"] == pytest.approx(T_in, rel=1e-12)
    assert_closed(r.to_frame().T.infer_objects(), model)


@pytest.mark.parametrize("dV", [0.0, -1e-4, float("nan")])
def test_collector_without_loop_flow_is_rejected(dV):
    """A collector without a positive rated flow cannot be coupled."""
    with pytest.raises(ValueError, match="dV_stc_w"):
        EB_STC_tank(stc=SolarThermalCollector(dV_stc_w=dV), **BASE)


# ------------------------------------------- R3 preheat without makeup, valve


@pytest.mark.parametrize("T_sup", [40.0, 41.0])
def test_preheat_idle_when_mains_meets_target(T_sup):
    """With the mains at the service target no makeup flows and the pump stays off."""
    model = preheat()
    r = one_step(model, T_sup=T_sup)
    assert r["dV_tank_w_in [m3/s]"] == 0.0
    assert not r["stc_active [-]"]
    assert r["E_stc_pump [W]"] == 0.0
    assert r["T_tank_w_in [°C]"] == T_sup
    assert_closed(r.to_frame().T.infer_objects(), model)


def test_valve_draws_tank_water_when_tank_is_colder_than_target():
    """A tank below the target (mains colder still) delivers tank water only; mass and energy still close.

    (With the mains at the target the valve draws mains water only, see
    ``test_tank_review_r3.py::test_mains_at_target_supplies_the_service_alone``.)
    """
    model = ElectricBoiler(**{**BASE, "heater_capacity": 0.0})
    r = one_step(model, T_init=20.0, T_sup=15.0)
    assert r["dV_tank_w_out [m3/s]"] == pytest.approx(r["dV_mix_w_out_req [m3/s]"])
    assert r["dV_mix_sup_w_in [m3/s]"] == 0.0
    assert r["T_mix_w_out [°C]"] == r["T_tank_w [°C]"]
    assert 15.0 < r["T_tank_w [°C]"] < 20.0
    expected_unmet = RHO_C * r["dV_mix_w_out_req [m3/s]"] * (40.0 - r["T_tank_w [°C]"])
    assert r["Q_mix_w_out_unmet [W]"] == pytest.approx(expected_unmet, rel=1e-9)
    assert_closed(r.to_frame().T.infer_objects(), model)


# ------------------------------------------------------- R4 grid round-off


@pytest.mark.parametrize("frac", [0.0, 1.0])
def test_battery_only_supply_imports_nothing(frac):
    """A load the battery covers exactly imports no grid power; zero-denominator efficiencies are NaN."""
    model = pv_model(ess=EnergyStorageSystem(SOC_init=0.9), heater_capacity=1002.0)
    r = one_step(model, T_init=45.0, frac=frac, I_DN=0.0)
    assert r["E_heater [W]"] == 1002.0
    assert r["E_grid_import [W]"] == 0.0
    assert r["X_tot_sys [W]"] == 0.0
    assert np.isnan(r["cop_grid [-]"])
    assert np.isnan(r["X_ratio_store_mix_out [-]"])
    assert r["E_inv_out [W]"] == pytest.approx(1002.0, rel=1e-12)


def test_grid_still_covers_a_real_shortfall():
    """With an empty battery the grid import stays the full load."""
    model = pv_model(ess=EnergyStorageSystem(SOC_init=0.1), heater_capacity=1002.0)
    r = one_step(model, T_init=45.0, frac=1.0, I_DN=0.0)
    assert r["E_grid_import [W]"] == pytest.approx(1002.0)
    assert np.isfinite(r["cop_grid [-]"])


# --------------------------------------------------- R5 direct gas boiler


@pytest.mark.parametrize("eta", [0.0, -0.1, 1.2, float("nan")])
def test_direct_gas_boiler_rejects_efficiency_outside_unit_interval(eta):
    """Combustion efficiency must lie in (0, 1]."""
    with pytest.raises(ValueError, match="eta_comb"):
        GasBoiler(eta_comb=eta)


@pytest.mark.parametrize(
    "kw",
    [
        dict(heater_capacity_schedule=[np.nan]),
        dict(heater_capacity_schedule=[np.inf]),
        dict(heater_capacity_schedule=[-1.0]),
        dict(heater_capacity_const=np.nan),
        dict(heater_capacity_const=-5.0),
    ],
)
def test_direct_gas_boiler_rejects_invalid_capacity(kw):
    """Capacities must be finite and non-negative; NaN no longer removes the limit."""
    with pytest.raises(ValueError, match="capacity"):
        GasBoiler().analyze_dynamic(60, 60, [("00:00", "24:00", 1.0)], [20.0], **kw)


@pytest.mark.parametrize("T0", [np.nan, -273.15, -300.0])
def test_direct_gas_boiler_rejects_invalid_dead_state(T0):
    """The dead state must be finite and above 0 K."""
    with pytest.raises(ValueError, match="T0_schedule"):
        GasBoiler().analyze_dynamic(60, 60, [("00:00", "24:00", 1.0)], [T0])


# ------------------------------------------------- R6 step-averaged schedules


@pytest.mark.parametrize("dt", [60, 300, 600, 900, 1800, 3600])
def test_uv_energy_does_not_depend_on_step(dt):
    """A 100 W lamp on for 60 s per hour uses 6 kJ per hour at every step width."""
    uv = UVLamp(lamp_watts=100.0, exposure_sec=60.0, num_switching=1, period_sec=3600.0)
    model = boiler(heater_capacity=0.0, subsystems={"uv": uv})
    df = model.analyze_dynamic(HOUR, dt, 55.0, [], np.full(HOUR // dt, 20.0))
    assert (df["E_uv [W]"] * dt).sum() == pytest.approx(6000.0, rel=1e-12)
    np.testing.assert_allclose(df["Q_sub_tank [W]"], uv.heat_to_water_fraction * df["E_uv [W]"])
    assert_closed(df, model)


@pytest.mark.parametrize("dt", [60, 300, 600, 900, 1800, 3600])
def test_draw_volume_does_not_depend_on_step(dt):
    """A 07:05–07:10 draw of 6 L/min gives 60 L over two days at every step width."""
    model = boiler()
    n = 2 * 86400 // dt
    df = model.analyze_dynamic(n * dt, dt, 55.0, [("07:05", "07:10", 1.0)], np.full(n, 20.0))
    assert (flow(df, "dV_mix_w_out_req [m3/s]") * dt).sum() * 1000 == pytest.approx(60.0, rel=1e-12)


@pytest.mark.parametrize("dt", [60, 600, 3600])
def test_draw_window_over_midnight(dt):
    """A window from 23:55 to 00:05 draws 10 min per day, split over the day boundary."""
    n = 86400 // dt
    ratio = dhw_schedule([("23:55", "00:05", 1.0)]).step_average(np.arange(n) * dt, float(dt))
    assert ratio.sum() * dt == pytest.approx(600.0, rel=1e-12)
    assert ratio[0] > 0 and ratio[-1] > 0


@pytest.mark.parametrize("dt", [60, 300, 1800])
def test_direct_gas_boiler_draw_volume_does_not_depend_on_step(dt):
    """The direct boiler averages its draw schedule over each step too."""
    n = 2 * 86400 // dt
    df = GasBoiler().analyze_dynamic(n * dt, dt, [("07:05", "07:10", 1.0)], np.full(n, 20.0))
    assert (df["dV_w_serv_req [m3/s]"] * dt).sum() * 1000 == pytest.approx(60.0, rel=1e-12)


DIRECT_PEAK = [("01:00", "01:30", 1.0), ("01:30", "02:00", 0.2)]
DIRECT_ENERGY_COLUMNS = ["Q_comb_load", "E_NG", "Q_w_serv", "Q_w_serv_unmet", "X_NG", "X_w_serv", "X_c_tot"]


def direct_peak_totals(dt: int, capacity: float) -> dict[str, float]:
    df = GasBoiler(dV_w_serv_m3s=1e-4).analyze_dynamic(
        4 * HOUR, dt, DIRECT_PEAK, np.full(4 * HOUR // dt, 20.0), heater_capacity_const=capacity
    )
    totals = {c: float((df[f"{c} [W]"] * dt).sum()) for c in DIRECT_ENERGY_COLUMNS}
    totals["served"] = float((df["dV_w_serv [m3/s]"] * dt).sum())
    totals["unmet"] = float((df["dV_w_serv_unmet [m3/s]"] * dt).sum())
    return totals


@pytest.mark.parametrize("dt", [1800, 3600, 7200, 14400])
@pytest.mark.parametrize("capacity", [3000.0, 9000.0, 20000.0])
def test_direct_gas_boiler_capacity_limits_each_draw_not_the_step_average(dt, capacity):
    """Without storage, a long step cannot spread a peak over its quiet part.

    The full draw (1e-4 m3/s of 45 °C service water; the combustor heats its
    2/3 share from 15 to 60 °C, 12.558 kW) for 30 min, then 20 % for 30 min.
    A 9 kW burner falls short during the peak only (6,404,400 J unmet);
    averaging the draw over a 2 h step first (3.7674 kW) would hide that.
    Every energy, flow and exergy total equals the 30 min (grid-aligned)
    reference for any step.
    """
    ref = direct_peak_totals(1800, capacity)
    got = direct_peak_totals(dt, capacity)
    if capacity == 9000.0:
        assert ref["Q_w_serv_unmet"] > 0 and ref["unmet"] > 0
    for key, value in ref.items():
        assert got[key] == pytest.approx(value, rel=1e-12, abs=1e-9), key


def test_grid_aligned_schedules_match_instantaneous_values_bit_for_bit():
    """Schedules on the step grid give exactly the previous start-of-step values."""
    entries = [("07:00", "08:00", 1.0), ("12:00", "12:30", 0.5), ("12:15", "13:00", 0.7), ("19:01", "21:59", 0.6)]
    t = np.arange(0, 2 * 86400, 60, dtype=float)
    new = dhw_schedule(entries).step_average(t, 60.0)
    assert np.array_equal(new, build_dhw_usage_ratio(entries, t % 86400))
    # Two 900 s pulses per 3 h start at 3000 s and 6900 s, on the 60 s grid.
    lamp = UVLamp(lamp_watts=100.0, exposure_sec=900.0, num_switching=2, period_sec=10800.0)
    adapter = dynamic_context.UVLampAdapter(lamp)
    old = np.array([calc_uv_lamp_power(x, 10800.0, 2, 900.0, 100.0) for x in t])
    assert old.any()
    assert np.array_equal(adapter._schedule.step_average(t, 60.0), old)


def test_operating_window_offers_capacity_for_its_share_of_the_step():
    """A heater window closing mid-step offers its capacity for that share of the step."""
    model = boiler(on_schedule={"winter": [(0.0, 0.25)]}, UA_tank=0.0)
    df = model.analyze_dynamic(2 * HOUR, HOUR, 20.0, [], [20.0, 20.0])
    assert df["E_heater [W]"].iloc[0] == pytest.approx(0.25 * 6000.0, rel=1e-12)
    assert df["E_heater [W]"].iloc[1] == 0.0


def test_periodic_schedule_rejects_invalid_windows():
    """Negative values and windows outside the period are rejected."""
    with pytest.raises(ValueError):
        PeriodicSchedule.from_windows([(0.0, 10.0, -1.0)], 100.0)
    with pytest.raises(ValueError):
        PeriodicSchedule.from_windows([(0.0, 200.0, 1.0)], 100.0)
    with pytest.raises(ValueError):
        dhw_schedule([("25:00", "26:00", 1.0)])


# ------------------------------------------------------ R7 environment input


@pytest.mark.parametrize(
    "kw",
    [
        dict(I_DN_schedule=[-1.0]),
        dict(I_DN_schedule=[np.nan]),
        dict(I_dH_schedule=[-1.0]),
        dict(I_dH_schedule=[np.inf]),
        dict(T_sup_w_schedule=[-300.0]),
        dict(T_sup_w_schedule=[np.nan]),
    ],
)
@pytest.mark.parametrize("make", [lambda: pv_model(), lambda: EB_STC_preheat(stc=SolarThermalCollector(), **BASE)])
def test_invalid_environment_schedules_are_rejected(kw, make):
    """Irradiance must be finite and >= 0, temperatures finite and above 0 K."""
    with pytest.raises(ValueError):
        make().analyze_dynamic(60, 60, 45.0, [], [20.0], **kw)


@pytest.mark.parametrize("T0", [-273.15, -300.0, np.nan])
def test_invalid_dead_state_is_rejected(T0):
    """A dead state at or below 0 K cannot give finite exergy."""
    with pytest.raises(ValueError, match="T0_schedule"):
        ElectricBoiler(**BASE).analyze_dynamic(60, 60, 45.0, [], [T0])


# --------------------------------------------------------- R8 compatibility


def test_gas_tank_steady_keeps_flow_columns():
    """The steady snapshot keeps the inlet, mixed-outlet and flow columns."""
    r = GasBoilerTank().analyze_steady(55.0, 20.0, 1000.0)
    for col in (
        "T_tank_w_in [°C]",
        "T_mix_w_out [°C]",
        "dV_mix_w_out [m3/s]",
        "dV_tank_w_out [m3/s]",
        "dV_tank_w_in [m3/s]",
        "dV_mix_sup_w_in [m3/s]",
    ):
        assert col in r
    assert r["T_tank_w_in [°C]"] == 10.0


@pytest.mark.parametrize("make", [lambda: ElectricBoiler(**BASE), lambda: GasBoilerTank()])
def test_steady_snapshot_reports_no_storage(make):
    """The exergy of a steady snapshot reports no storage (it has no start state)."""
    model = make()
    df = model.analyze_steady(55.0, 20.0, 1000.0, return_dict=False)
    assert df["Xst_tank [W]"].tolist() == [0.0]


# ------------------------------------------------------ R9 one per kind


@pytest.mark.parametrize(
    "subs",
    [
        lambda: dict(a=SolarThermalCollector(), b=SolarThermalCollector()),
        lambda: dict(uv1=UVLamp(lamp_watts=100.0, exposure_sec=60.0), uv2=UVLamp(lamp_watts=200.0, exposure_sec=60.0)),
    ],
)
def test_duplicate_subsystem_kind_is_rejected(subs):
    """Two collectors or two UV lamps would overwrite each other's result columns."""
    with pytest.raises(ValueError, match="only one"):
        ElectricBoiler(subsystems=subs(), **BASE)


def test_collector_passed_twice_is_rejected():
    """A collector in ``subsystems`` next to ``stc=`` is a second collector."""
    with pytest.raises(ValueError):
        EB_STC_tank(stc=SolarThermalCollector(), subsystems={"other": SolarThermalCollector()}, **BASE)


class _Heater:
    """Minimal custom subsystem reporting a fixed column name."""

    def step(self, ctx, ctrl, dt, T_in):
        return {"Q_contribution": 10.0, "E_subsystem": 10.0, "T_tank_w_in_override_K": None}

    def assemble_results(self, ctx, ctrl, state, T):
        return {"E_custom [W]": 10.0}

    def calc_exergy(self, df, T0_K):
        return None


def test_custom_subsystems_with_clashing_columns_are_rejected():
    """Two subsystems that write the same result column stop the run."""
    model = ElectricBoiler(subsystems={"a": _Heater(), "b": _Heater()}, **BASE)
    with pytest.raises(ValueError, match="both report"):
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])


# -------------------------------------------------- R10 exact tank update


def _reference_update(T: float, Q: float, UA: float, T0: float, C: float, dt: float) -> float:
    """Exact lumped-tank update in 60-digit decimal arithmetic."""
    getcontext().prec = 60
    T_, Q_, UA_, T0_, C_, dt_ = (Decimal(v) for v in (T, Q, UA, T0, C, dt))
    if UA_ == 0:
        return float(T_ + Q_ * dt_ / C_)
    x = UA_ * dt_ / C_
    return float(T_ + (Q_ - UA_ * (T_ - T0_)) / UA_ * (1 - (-x).exp()))


@pytest.mark.parametrize("UA", [0.0, 1e-14, 1e-12, 1e-8, 1e-6, 1.0, 1e6])
def test_exact_tank_update_is_accurate_for_every_loss_coefficient(UA):
    """The exact update matches high-precision arithmetic from UA = 0 to 1e6 W/K."""
    args = (300.0, 3000.0, UA, 290.0, 837200.0, 60.0)
    assert update_tank_temperature(*args) == pytest.approx(_reference_update(*args), rel=1e-14, abs=1e-12)


def test_exact_tank_update_is_continuous_at_zero_loss():
    """A vanishing loss coefficient converges to the lossless update."""
    lossless = update_tank_temperature(300.0, 3000.0, 0.0, 290.0, 837200.0, 60.0)
    for UA in (1e-14, 1e-12):
        assert abs(update_tank_temperature(300.0, 3000.0, UA, 290.0, 837200.0, 60.0) - lossless) < 1e-9
