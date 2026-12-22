"""A step longer than ``MAX_PIECE_S`` is solved in shorter pieces, so its result does not depend on the step width."""

from __future__ import annotations

import numpy as np
import pytest

from enex_analysis import dynamic_context as dc
from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.solar_site import Site
from enex_analysis.tmhp.constants import c_w, rho_w
from enex_analysis.tmhp.subsystems import PhotovoltaicSystem

HOUR = 3600
TANK = dict(
    V_tank_full=0.2,
    T_sup_w_C=10.0,
    T_tank_w_in_C=10.0,
    T_mix_w_out_C=45.0,
    T_tank_w_lower_bound_C=50.0,
    T_tank_w_upper_bound_C=60.0,
)
HOUR_DRAW = [("00:00", "01:00", 1.0)]


def relay_tank(T_start: float, power: float, draw: float, dt: float = 0.1) -> tuple[float, float, float]:
    """One hour of a lossless mixed tank with an ideal on/off thermostat, integrated explicitly in 0.1 s steps.

    Returns the heater energy, the heat of the served water above the mains [kWh] and the end temperature [°C].
    """
    C, G = rho_w * c_w * TANK["V_tank_full"], rho_w * c_w * draw
    T_cold, T_target = TANK["T_sup_w_C"], TANK["T_mix_w_out_C"]
    T_on, T_off = TANK["T_tank_w_lower_bound_C"], TANK["T_tank_w_upper_bound_C"]
    temp, on, heater, served = T_start, False, 0.0, 0.0
    for _ in range(round(HOUR / dt)):
        if temp <= T_on:
            on = True
        elif temp >= T_off:
            on = False
        Q_out = G * (min(temp, T_target) - T_cold)  # the valve holds the target while the tank is hotter
        Q_in = power if on else 0.0
        temp += (Q_in - Q_out) / C * dt
        heater += Q_in * dt / 3.6e6
        served += Q_out * dt / 3.6e6
    return heater, served, temp


@pytest.mark.parametrize("dt", [60, 900, HOUR])
@pytest.mark.parametrize(
    ("T_init", "power", "draw"),
    [
        pytest.param(60.0, 3000.0, 6e-5, id="cools through the lower bound"),
        pytest.param(50.0, 6000.0, 1e-5, id="heats up to the upper bound"),
    ],
)
def test_a_long_step_follows_the_thermostat(T_init, power, draw, dt):
    """The tank crosses a thermostat bound within the hour.

    Solved in one piece, the hour used 0 kWh instead of 2.21 in the first case and 3.79 instead of 3.08 in the second.
    """
    model = ElectricBoiler(**TANK, heater_capacity=power, dV_mix_w_out_max=draw)
    df = model.analyze_dynamic(HOUR, dt, T_init, HOUR_DRAW, [20.0] * (HOUR // dt))
    heater, served, T_end = relay_tank(T_init, power, draw)
    assert df["E_heater [W]"].mean() / 1000 == pytest.approx(heater, rel=0.005)
    assert df["Q_tank_w_out [W]"].mean() / 1000 == pytest.approx(served, rel=0.005)
    assert df["T_tank_w [°C]"].iloc[-1] == pytest.approx(T_end, abs=0.1)


@pytest.mark.parametrize("source", ["electric", "gas"])
@pytest.mark.parametrize("refill", [{}, {"prevent_simultaneous_flow": True, "dV_tank_w_in_refill": 1e-4}])
def test_an_hour_is_the_average_of_its_minutes(source, refill):
    """The heat source stops at 02:59:30, between two minutes: the other pieces must not move."""
    window = [(0.0, 2.0 + 59.5 / 60.0), (4.0, 24.0)]

    def run(dt: int):
        if source == "electric":
            model = ElectricBoiler(
                **TANK, heater_capacity=3000.0, dV_mix_w_out_max=6e-5, on_schedule={"winter": window}, **refill
            )
        else:
            model = GasBoilerTank(burner_capacity=9000.0, dV_mix_w_out_max=6e-5, on_schedule=window, **refill)
        df = model.analyze_dynamic(6 * HOUR, dt, 55.0, [("01:00", "03:30", 0.7)], [15.0] * (6 * HOUR // dt))
        return df, model.pieces

    (hours, hour_pieces), (minutes, minute_pieces) = run(HOUR), run(60)
    assert hours["n_pieces [-]"].tolist() == [60, 60, 61, 60, 60, 60]
    np.testing.assert_allclose(hour_pieces["dt [s]"], minute_pieces["dt [s]"], rtol=1e-9)
    of_hour = np.repeat(np.arange(6), 60)
    for column in ("E_tot [W]", "X_tot [W]", "Q_tank_w_out [W]", "Q_tank_loss [W]", "Xc_tank [W]", "Xst_tank [W]"):
        np.testing.assert_allclose(hours[column], minutes[column].groupby(of_hour).mean(), rtol=1e-9, atol=1e-6)
    for column in ("T_tank_w [°C]", "tank_level [-]"):
        np.testing.assert_allclose(hours[column], minutes[column].iloc[59::60], rtol=1e-12)


def test_a_sunny_hour_is_close_to_its_minutes():
    """The mean irradiance of a step is converted to the plane once, so only the sun's path within the hour differs."""

    def run(dt: int):
        n = HOUR // dt
        model = EB_PV_ESS(
            pv=PhotovoltaicSystem(),
            site=Site(37.57, 126.98, 9.0),
            start_time="2026-06-21 00:00",
            **TANK,
            heater_capacity=3000.0,
            dV_mix_w_out_max=6e-5,
        )
        sun = [0.0] * (9 * n) + [750.0] * n
        return model.analyze_dynamic(10 * HOUR, dt, 60.0, [("09:00", "10:00", 1.0)], [20.0] * (10 * n), sun).iloc[-n:]

    hour, minutes = run(HOUR), run(60)
    assert hour["E_heater [W]"].iloc[0] == pytest.approx(minutes["E_heater [W]"].mean(), rel=1e-9)
    assert hour["E_pv_out [W]"].iloc[0] == pytest.approx(minutes["E_pv_out [W]"].mean(), rel=1e-3)


def test_pieces_end_at_every_schedule_change_and_at_every_minute():
    model = ElectricBoiler(**TANK, heater_capacity=3000.0, dV_mix_w_out_max=6e-5)
    draw = dc.PeriodicSchedule.from_windows([(250.0, 300.0, 1.0)], 86400.0)
    assert model._breakpoints(draw, 0.0, 600.0) == [60, 120, 180, 240, 250, 300, 360, 420, 480, 540]
    assert model._breakpoints(draw, 600.0, 660.0) == []
    assert model._breakpoints(draw, 600.0, 700.0) == [660.0]


def test_steps_shorter_than_a_minute_are_cut_at_the_minutes_they_cross():
    model = ElectricBoiler(**TANK, heater_capacity=3000.0, dV_mix_w_out_max=6e-5)
    df = model.analyze_dynamic(HOUR, 45, 60.0, HOUR_DRAW, [20.0] * (HOUR // 45))
    assert df["n_pieces [-]"].tolist() == [1, 2, 2, 1] * 20
    assert model.pieces["dt [s]"].iloc[:6].tolist() == [45.0, 15.0, 30.0, 30.0, 15.0, 45.0]


def test_rounding_makes_no_extra_piece():
    """A minute from 4.4 s rounds to more than 60 s, and a step that ends 1e-14 s after a whole minute ends at it."""
    window = {"winter": [(4.4 / HOUR, 64.4 / HOUR)]}
    model = ElectricBoiler(**TANK, heater_capacity=3000.0, dV_mix_w_out_max=6e-5, on_schedule=window)
    none = dc.dhw_schedule([])
    assert model._breakpoints(none, 0.0, 70.0) == pytest.approx([4.4, 60.0, 64.4])
    end = 0.1 * 1801 + 59.9
    assert end > 240.0
    assert model._breakpoints(none, 180.0, end) == []
