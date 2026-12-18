"""Regression contracts for the fourth review of the storage-tank engine (PR #20).

U6 the mixing-valve root just below the target.
"""

from __future__ import annotations

import pytest
from test_tank_review_fixes import one_step, preheat
from test_tank_solar_pv import BASE, assert_closed

from enex_analysis.electric_boiler import ElectricBoiler

HOUR = 3600


# ------------------------------------------------ U6 valve root below target


@pytest.mark.parametrize("mains", [39.99, 39.999, 39.999999, 39.9999999, 39.99999999])
@pytest.mark.parametrize("T_init", [10.0, 12.0, 15.0, 25.0, 35.0, 38.5])
def test_hot_makeup_with_mains_just_below_the_target_converges(mains, T_init):
    """60 °C makeup and 39.99 °C mains stopped at −0.3654 J against a 0.2412 J tolerance."""
    model = ElectricBoiler(**{**BASE, "T_sup_w_C": mains, "T_tank_w_in_C": 60.0, "heater_capacity": 0.0})
    df = model.analyze_dynamic(HOUR, HOUR, T_init, [("00:00", "01:00", 1.0)], [20.0])
    assert df["solver_converged [-]"].all()
    tol = 1e-9 * model.C_tank * (T_init + 273.15) + 1e-6
    assert abs(df["r_energy_tank [J]"].iloc[0]) <= tol
    assert_closed(df, model)


@pytest.mark.parametrize("mains", [39.999999, 39.9999999, 39.99999999])
@pytest.mark.parametrize("T_init", [39.4, 39.5])
def test_preheated_makeup_with_mains_just_below_the_target_converges(mains, T_init):
    """The collector sweep stopped at 3.8, 76 and −3.1 J (tolerance 0.26 J) a microkelvin below target."""
    model = preheat(dV_stc_w=1e-4, preheat_end_hour=24)
    r = one_step(model, T_init=T_init, T_sup=mains, dt=120)
    assert r["solver_converged [-]"]
    assert abs(r["r_energy_tank [J]"]) <= 1e-9 * model.C_tank * (T_init + 273.15) + 1e-6
    assert_closed(r.to_frame().T.infer_objects(), model)
