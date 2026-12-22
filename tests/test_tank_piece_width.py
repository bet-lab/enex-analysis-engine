"""A step longer than ``MAX_PIECE_S`` is solved in shorter pieces, so its result does not depend on the step width."""

from __future__ import annotations

import numpy as np
import pytest

from enex_analysis import dynamic_context as dc
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.tmhp.constants import c_w, rho_w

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
    def run(dt: int):
        if source == "electric":
            model = ElectricBoiler(**TANK, heater_capacity=3000.0, dV_mix_w_out_max=6e-5, **refill)
        else:
            model = GasBoilerTank(burner_capacity=9000.0, dV_mix_w_out_max=6e-5, **refill)
        return model.analyze_dynamic(6 * HOUR, dt, 55.0, [("01:00", "03:30", 0.7)], [15.0] * (6 * HOUR // dt))

    hours, minutes = run(HOUR), run(60)
    of_hour = np.repeat(np.arange(6), 60)
    assert (hours["n_pieces [-]"] == 60).all()
    for column in ("E_tot [W]", "X_tot [W]", "Q_tank_w_out [W]", "Q_tank_loss [W]", "Xc_tank [W]", "Xst_tank [W]"):
        np.testing.assert_allclose(hours[column], minutes[column].groupby(of_hour).mean(), rtol=1e-9, atol=1e-6)
    for column in ("T_tank_w [°C]", "tank_level [-]"):
        np.testing.assert_allclose(hours[column], minutes[column].iloc[59::60], rtol=1e-12)


def test_pieces_end_at_every_schedule_change_and_are_no_longer_than_the_limit():
    """A 600 s step with a draw between 250 s and 300 s: three intervals, each divided into equal pieces."""
    model = ElectricBoiler(**TANK, heater_capacity=3000.0, dV_mix_w_out_max=6e-5)
    draw = dc.PeriodicSchedule.from_windows([(250.0, 300.0, 1.0)], 86400.0)
    bounds = model._piece_bounds(draw, 0.0, 600.0)
    assert bounds == pytest.approx([0, 50, 100, 150, 200, 250, 300, 360, 420, 480, 540, 600])
    assert model._piece_bounds(draw, 600.0, 660.0) == [600.0, 660.0]
    assert model._piece_bounds(draw, 600.0, 700.0) == [600.0, 650.0, 700.0]
