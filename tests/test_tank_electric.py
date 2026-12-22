"""Physical contracts of the dynamic electric storage boiler.

Covers refill and draining (A1), one solved state per row (A2), stored exergy
(A3), subsystem coupling (A5), multi-day schedules (A6), wall capacitance
(A10) and input handling (A11) of ``ElectricBoiler``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tank_checks import (
    RHO_C,
    Array,
    energy_residual,
    flow,
    k,
    mass_residual,
    specific_exergy,
    stored_exergy_rate,
    valve_residuals,
)

from enex_analysis import dynamic_context
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.tmhp.subsystems import UVLamp

HOUR = 3600
README_KW = dict(
    heater_capacity=6000.0,
    V_tank_full=0.2,
    T_sup_w_C=10.0,
    T_tank_w_lower_bound_C=50.0,
    T_tank_w_upper_bound_C=60.0,
    T_tank_w_in_C=10.0,
    T_mix_w_out_C=45.0,
    dV_mix_w_out_max=0.0001,
)


def boiler(**kw) -> ElectricBoiler:
    """README boiler with keyword overrides."""
    return ElectricBoiler(**{**README_KW, **kw})


def run(model, hours: float, dt: int, schedule, T_init: float = 55.0, T0: float = 10.0, **kw) -> pd.DataFrame:
    """Run a short dynamic simulation at a constant dead state."""
    n = int(hours * HOUR) // dt
    return model.analyze_dynamic(n * dt, dt, T_init, schedule, np.full(n, T0), **kw)


def assert_closed(df: pd.DataFrame, model, source_col: str = "E_heater [W]") -> None:
    """Mass, first-law and valve balances close on every reported row."""
    scale = RHO_C * model.V_tank_full * 330.0
    np.testing.assert_allclose(mass_residual(df, model), 0.0, atol=1e-12)
    np.testing.assert_allclose(energy_residual(df, model, source_col), 0.0, atol=1e-8 * scale)
    m_res, e_res = valve_residuals(df)
    np.testing.assert_allclose(m_res, 0.0, atol=1e-15)
    np.testing.assert_allclose(e_res, 0.0, atol=1e-6)


# ---------------------------------------------------------------- A1 refill


def test_readme_boiler_stays_physical_under_one_hour_draw():
    """The README constructor keeps the tank full and below the thermostat under a 1-h 6 L/min draw."""
    model = boiler()
    df = run(model, 4, 600, [("01:00", "02:00", 1.0)])
    assert df["tank_level [-]"].eq(1.0).all()
    assert df["T_tank_w [°C]"].max() <= 60.0 + 1e-6
    assert df["T_tank_w [°C]"].min() > 10.0
    np.testing.assert_allclose(flow(df, "dV_tank_w_in [m3/s]"), flow(df, "dV_tank_w_out [m3/s]"), atol=0)
    assert df["dV_mix_w_out_unmet [m3/s]"].eq(0.0).all()
    assert_closed(df, model)


@pytest.mark.parametrize(
    "kw",
    [
        dict(prevent_simultaneous_flow=True),
        dict(tank_always_full=False),
        dict(prevent_simultaneous_flow=True, dV_tank_w_in_refill=0.0),
        dict(tank_always_full=False, dV_tank_w_in_refill=-1e-4),
    ],
)
def test_delayed_makeup_requires_positive_refill_rate(kw):
    """Exclusive-flow and level-band modes cannot refill without a positive rate."""
    with pytest.raises(ValueError, match="dV_tank_w_in_refill"):
        boiler(**kw)


def test_withdrawal_limited_to_inventory_and_unmet_demand_reported():
    """An exclusive-flow tank stops at its minimum level and reports the service shortfall."""
    model = boiler(prevent_simultaneous_flow=True, dV_tank_w_in_refill=1e-4, heater_capacity=0.0)
    df = run(model, 3, 300, [("00:00", "02:00", 1.0)], T_init=60.0)
    assert df["tank_level [-]"].min() >= model.tank_level_min - 1e-12
    assert df["tank_level [-]"].min() == pytest.approx(model.tank_level_min)
    served = flow(df, "dV_mix_w_out [m3/s]")
    unmet = flow(df, "dV_mix_w_out_unmet [m3/s]")
    np.testing.assert_allclose(served + unmet, df["dV_mix_w_out_req [m3/s]"].to_numpy(), atol=1e-15)
    assert unmet.max() > 0
    q_unmet = df["Q_mix_w_out_unmet [W]"].to_numpy()
    assert (q_unmet >= 0).all() and q_unmet.max() > 0
    # Draining a well-mixed tank without heat leaves its temperature unchanged.
    assert df["T_tank_w [°C]"].max() <= 60.0 + 1e-9
    assert_closed(df, model)


def test_partial_refill_returns_tank_to_full():
    """A refill larger than the missing volume tops the tank up within the step."""
    model = boiler(prevent_simultaneous_flow=True, dV_tank_w_in_refill=1e-4)
    df = run(model, 0.5, 60, [("00:00", "00:01", 1.0)], T_init=58.0)
    assert df["tank_level [-]"].iloc[0] < 1.0
    assert df["tank_level [-]"].iloc[-1] == pytest.approx(1.0, abs=1e-12)
    assert flow(df, "dV_tank_w_in [m3/s]").max() <= 1e-4 + 1e-18
    assert_closed(df, model)


def test_level_band_refills_with_hysteresis():
    """A level-band tank refills from below the lower bound up to the upper bound."""
    model = boiler(tank_always_full=False, dV_tank_w_in_refill=5e-5, tank_level_lower_bound=0.5)
    df = run(model, 3, 300, [("00:00", "01:30", 1.0)], T_init=60.0, tank_level_init=0.8)
    level = df["tank_level [-]"].to_numpy()
    assert level.min() >= model.tank_level_min - 1e-12
    assert level.max() <= model.tank_level_upper_bound + 1e-12
    assert flow(df, "dV_tank_w_in [m3/s]").max() > 0
    assert_closed(df, model)


def test_level_band_refills_when_drained_to_lower_bound():
    """A band whose lower bound equals the minimum level still refills once drained to it."""
    model = boiler(tank_always_full=False, dV_tank_w_in_refill=5e-5, tank_level_lower_bound=0.05)
    df = run(model, 4, 300, [("00:00", "01:00", 1.0)], T_init=60.0, tank_level_init=0.8)
    level = df["tank_level [-]"].to_numpy()
    assert level.min() == pytest.approx(model.tank_level_min)
    assert level[-1] == pytest.approx(model.tank_level_upper_bound)
    assert_closed(df, model)


def test_level_band_below_minimum_level_rejected():
    """A refill trigger the withdrawal limit can never reach is rejected at construction."""
    with pytest.raises(ValueError, match="tank_level_min"):
        boiler(tank_always_full=False, dV_tank_w_in_refill=5e-5, tank_level_lower_bound=0.02)


def test_solver_residual_failure_raises(monkeypatch):
    """A root that does not close the unscaled energy balance stops the run."""

    def bad_root(f, a, b, **kw):
        return (a, type("R", (), {"converged": True})())

    def unrefined(inputs, Q_source, lo, hi, tol_e):
        return dynamic_context._tank_residual(lo, inputs, Q_source), None

    monkeypatch.setattr(dynamic_context, "brentq", bad_root)
    monkeypatch.setattr(dynamic_context, "_refine_temperature", unrefined)
    with pytest.raises(RuntimeError, match="energy"):
        run(boiler(), 1, 600, [("00:00", "01:00", 1.0)])


# ------------------------------------------------- A2 one state per row, rerun


@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(prevent_simultaneous_flow=True, dV_tank_w_in_refill=1e-4),
        dict(tank_always_full=False, dV_tank_w_in_refill=5e-5, tank_level_lower_bound=0.5),
        dict(UA_tank=3.0, C_tank_empty=20_000.0),
    ],
)
def test_rows_close_mass_energy_and_valve(kw):
    """Every row's flows, level and temperatures come from one solved state."""
    model = boiler(**kw)
    df = run(model, 6, 300, [("00:30", "01:30", 1.0), ("03:00", "03:20", 0.5)], T_init=48.0)
    assert df["solver_converged [-]"].all()
    assert_closed(df, model)


def test_same_instance_rerun_is_identical():
    """Run-local state is reset, so a repeated run reproduces the first."""
    model = boiler(prevent_simultaneous_flow=True, dV_tank_w_in_refill=1e-4, UA_tank=2.0)
    first = run(model, 4, 300, [("00:00", "01:00", 1.0)], T_init=52.0)
    second = run(model, 4, 300, [("00:00", "01:00", 1.0)], T_init=52.0)
    pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------------------------- A3 storage


def test_stored_exergy_equals_inventory_difference_including_first_step():
    """Xst is the endpoint inventory change, also for the first step of a charge."""
    model = boiler(heater_capacity=3000.0, UA_tank=0.0)
    df = run(model, 1, 60, [("00:00", "00:00", 0.0)], T_init=45.0, T0=20.0)
    assert df["Xst_tank [W]"].iloc[0] > 0
    np.testing.assert_allclose(df["Xst_tank [W]"], stored_exergy_rate(df, model), rtol=1e-12, atol=1e-9)
    # Charging 3 kW for 60 s from 45 °C at T0 = 20 °C stores about 237 W of exergy.
    assert df["Xst_tank [W]"].iloc[0] == pytest.approx(236.67, abs=0.5)


def test_stored_exergy_follows_level_change():
    """Draining at constant temperature removes inventory exergy with the water."""
    model = boiler(prevent_simultaneous_flow=True, dV_tank_w_in_refill=1e-4, heater_capacity=0.0)
    df = run(model, 0.25, 60, [("00:00", "00:15", 1.0)], T_init=65.0, T0=20.0)
    np.testing.assert_allclose(df["Xst_tank [W]"], stored_exergy_rate(df, model), rtol=1e-12, atol=1e-9)
    assert df["Xst_tank [W]"].iloc[1] < -100.0


# ------------------------------------------------ exergy boundary and 2nd law


def electric_boundary(df: pd.DataFrame) -> Array:
    """Boundary exergy balance [W] of the electric boiler from reported columns."""
    inputs = df["X_tot [W]"] + df["X_tank_w_in [W]"] + df["X_mix_sup_w_in [W]"]
    outputs = df["X_mix_w_out [W]"] + df["X_tank_loss [W]"] + df["Xst_tank [W]"]
    return (inputs - outputs).to_numpy()


@settings(max_examples=12, derandomize=True, deadline=None)
@given(
    T0=st.floats(min_value=-10.0, max_value=35.0),
    T_init=st.floats(min_value=40.0, max_value=60.0),
    frac=st.floats(min_value=0.0, max_value=1.0),
    psf=st.booleans(),
)
def test_destructions_close_boundary_and_are_nonnegative(T0, T_init, frac, psf):
    """Component destructions sum to the boundary balance and none is negative."""
    kw = dict(UA_tank=2.0, C_tank_empty=10_000.0, prevent_simultaneous_flow=psf, dV_tank_w_in_refill=1e-4)
    model = boiler(**kw)
    df = run(model, 2, 300, [("00:00", "01:00", frac)], T_init=T_init, T0=T0)
    total = (df["Xc_tank [W]"] + df["Xc_mix [W]"]).to_numpy()
    np.testing.assert_allclose(total, electric_boundary(df), atol=1e-6)
    assert df["Xc_tank [W]"].min() >= -1e-6
    assert df["Xc_mix [W]"].min() >= -1e-6


# ---------------------------------------------------------- A5 UV coupling


@pytest.mark.parametrize("fraction", [0.9, 0.0, 1.0])
def test_uv_lamp_heats_the_tank_with_its_in_tank_share(fraction):
    """A 100 W lamp buys 100 W; ``heat_to_water_fraction`` of it heats the tank, the rest leaves and is destroyed.

    Independent energy balance of a closed, lossless tank without draws:
    ``C · ΔT = fraction · 100 W · 1 h`` (TMHP's lamp: 90, 0 and 100 W).
    """
    uv = UVLamp(
        lamp_watts=100.0, exposure_sec=3 * HOUR, num_switching=1, period_sec=3 * HOUR, heat_to_water_fraction=fraction
    )
    model = boiler(heater_capacity=0.0, UA_tank=0.0, subsystems={"uv": uv})
    df = run(model, 1, 600, [("00:00", "00:00", 0.0)], T_init=50.0, T0=20.0)
    gain = model.C_tank * (df["T_tank_w [°C]"].iloc[-1] - 50.0) / HOUR
    assert gain == pytest.approx(100.0 * fraction, rel=1e-9, abs=1e-9)
    np.testing.assert_allclose(df["E_tot [W]"], 100.0)
    np.testing.assert_allclose(df["X_tot [W]"], 100.0)
    np.testing.assert_allclose(df["Q_sub_tank [W]"], 100.0 * fraction)
    np.testing.assert_allclose(df["Q_uv_tank [W]"], 100.0 * fraction)
    np.testing.assert_allclose(df["Xc_uv [W]"], 100.0 * (1.0 - fraction), atol=1e-12)
    assert_closed(df, model)


@pytest.mark.parametrize("fraction", [-0.1, 1.1, float("nan"), True, "0.9"])
def test_uv_lamp_fraction_is_checked_at_every_run(fraction):
    """The fraction is re-read at every run: a value set after construction outside [0, 1] or not real fails."""
    uv = UVLamp(lamp_watts=100.0, exposure_sec=60.0, num_switching=1, period_sec=3600.0)
    model = boiler(heater_capacity=0.0, subsystems={"uv": uv})
    uv.heat_to_water_fraction = fraction
    with pytest.raises(ValueError, match="heat_to_water_fraction"):
        run(model, 1, 600, [("00:00", "00:00", 0.0)])


# ------------------------------------------------------- A6 multi-day draws


def test_daily_draw_repeats_every_day():
    """The daily schedule applies on every simulated day."""
    model = boiler()
    df = run(model, 72, 1800, [("07:00", "08:00", 1.0)])
    vol = flow(df, "dV_mix_w_out [m3/s]") * 1800
    per_day = vol.reshape(3, -1).sum(axis=1)
    assert per_day[0] > 0
    np.testing.assert_allclose(per_day, per_day[0], rtol=1e-12)


# --------------------------------------------------------- A10 wall capacity


def test_wall_capacity_not_scaled_by_level_and_isothermal_draw():
    """Draining a passive tank with a wall leaves its temperature unchanged."""
    model = boiler(
        heater_capacity=0.0,
        C_tank_empty=15_000.0,
        prevent_simultaneous_flow=True,
        dV_tank_w_in_refill=1e-4,
    )
    assert model.C_tank_wall == 15_000.0
    assert model.C_tank == pytest.approx(15_000.0 + RHO_C * 0.2)
    df = run(model, 0.25, 60, [("00:00", "00:05", 1.0)], T_init=65.0, T0=65.0)
    draining = df["dV_tank_w_in [m3/s]"].eq(0.0) & df["dV_tank_w_out [m3/s]"].gt(0.0)
    assert draining.sum() == 5
    np.testing.assert_allclose(df.loc[draining, "T_tank_w [°C]"], 65.0, atol=1e-9)


def test_wall_mass_needs_wall_specific_heat():
    """A wall mass alone is not multiplied by the water specific heat."""
    with pytest.raises(ValueError, match="c_tank_wall"):
        boiler(M_tank_empty=30.0)
    model = boiler(M_tank_empty=30.0, c_tank_wall=500.0)
    assert model.C_tank_wall == pytest.approx(15_000.0)


# ------------------------------------------------------------ A11 inputs


@pytest.mark.usefixtures("whole_step_pieces")
def test_supply_schedule_is_honored():
    """The per-step mains temperature feeds both the bypass and the makeup inlet."""
    temps = {}
    for t_sup in (10.0, 25.0):
        model = boiler(T_tank_w_upper_bound_C=70.0)
        df = run(model, 0.5, 300, [("00:00", "00:30", 1.0)], T_init=65.0, T_sup_w_schedule=np.full(6, t_sup))
        assert df["T_sup_w [°C]"].eq(t_sup).all()
        assert df["T_tank_w_in [°C]"].eq(t_sup).all()
        temps[t_sup] = df["T_tank_w [°C]"].iloc[-1]
    assert temps[25.0] > temps[10.0] + 1.0


def test_period_must_be_divisible_by_step():
    """A partial last step is rejected instead of being integrated over a full step."""
    with pytest.raises(ValueError, match="divisible"):
        boiler().analyze_dynamic(100, 60, 45.0, [], np.full(2, 20.0))


def test_specific_exergy_helper_is_zero_at_dead_state():
    """Sanity check for the shared reconstruction helper."""
    assert specific_exergy(np.array([300.0]), np.array([300.0]))[0] == 0.0
    assert k(pd.Series([0.0]))[0] == 273.15
