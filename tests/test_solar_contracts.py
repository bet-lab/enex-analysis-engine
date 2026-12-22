"""Solar collector, PV and UV lamp contracts: operating windows, step irradiance, clocks and edge cases.

Each expected value comes from an independent source: a closed form of the
device equations, TMHP's own function at the same state, or the
unrestricted run the case must equal.
"""

from __future__ import annotations

import copy
import datetime
import math
import re
import threading
import warnings
from collections.abc import Callable
from functools import partial
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from tank_checks import noon_sun_clock, solar_clock
from test_tank_solar_pv import BASE

from enex_analysis.dynamic_context import SolarCollectorMainsPreheat, SolarCollectorTankLoop
from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.enex_functions import calc_stc_performance
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.solar_assisted_gas_boiler import SolarAssistedGasBoiler
from enex_analysis.tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem, SolarThermalCollector

HOUR = 3600


def one_minute(model) -> pd.Series:
    """One 60 s step with a draw, 800 W/m² direct-normal and 20 °C outdoors; the result row."""
    return model.analyze_dynamic(60, 60, 45.0, [("00:00", "24:00", 0.5)], [20.0], I_DN_schedule=[800.0]).iloc[0]


# ----------------------------------------------------------- operating windows


def gas_collector(mode: str, schedule, **stc) -> GasBoilerTank:
    return GasBoilerTank(
        stc=SolarThermalCollector(**stc),
        stc_mode=mode,
        stc_schedule=schedule,
        dV_mix_w_out_max=1e-4,
        **noon_sun_clock(),
    )


@pytest.mark.parametrize("mode", ["tank_circuit", "mains_preheat"])
def test_an_empty_operating_schedule_never_runs_the_collector(mode):
    """``[]`` permits no hour: the collector stays off, as an all-day window would let it run."""
    off = one_minute(gas_collector(mode, []))
    on = one_minute(gas_collector(mode, [(0.0, 24.0)], preheat_start_hour=0.0))
    assert not off["stc_active [-]"] and off["stc_duty [-]"] == 0.0
    assert off["Q_sol_stc [W]"] == 0.0 and off["E_stc_pump [W]"] == 0.0 and off["Q_sub_tank [W]"] == 0.0
    assert on["stc_active [-]"] and on["Q_sol_stc [W]"] > 0.0


def test_an_omitted_tank_loop_schedule_leaves_the_loop_to_its_controller():
    """``None`` is unrestricted in the tank loop: the same row as an all-day window."""
    pd.testing.assert_series_equal(
        one_minute(gas_collector("tank_circuit", None)), one_minute(gas_collector("tank_circuit", [(0.0, 24.0)]))
    )


def test_an_omitted_preheat_schedule_uses_the_collectors_preheat_window():
    """``None`` in the preheat is the collector's own window: 06–18 h is closed at hour 0, 0–24 h is all day."""
    default = one_minute(gas_collector("mains_preheat", None))
    whole_day = one_minute(gas_collector("mains_preheat", None, preheat_start_hour=0.0, preheat_end_hour=24.0))
    assert not default["stc_active [-]"]
    pd.testing.assert_series_equal(
        whole_day, one_minute(gas_collector("mains_preheat", [(0.0, 24.0)], preheat_start_hour=0.0))
    )
    assert whole_day["stc_active [-]"]


@pytest.mark.parametrize(
    "hours", [(18.0, 6.0), (6.0, 18.0), (0.0, 24.0), (6.0, 6.0)], ids=lambda h: f"{h[0]:g}-{h[1]:g}"
)
def test_an_omitted_preheat_schedule_opens_where_tmhps_preheat_controller_does(hours):
    """Without a schedule the preheat window is TMHP's ``STCPreheat`` flag at the hour: 18–06 h is closed at 0 h.

    TMHP tests ``start <= hour < end`` (no wrap over midnight); the
    midnight draw runs in line exactly when that flag is set.
    """
    from types import SimpleNamespace

    from enex_analysis.tmhp._stc_scenarios import STCPreheat

    start, end = hours
    stc_kw = dict(preheat_start_hour=start, preheat_end_hour=end)
    tmhp_flag = STCPreheat._get_activation_flags(SimpleNamespace(_stc=SolarThermalCollector(**stc_kw)), 0.0)["stc"]
    row = one_minute(gas_collector("mains_preheat", None, **stc_kw))
    assert bool(row["stc_active [-]"]) is tmhp_flag
    assert bool(row["Q_sol_stc [W]"] > 0.0) is tmhp_flag
    if hours == (18.0, 6.0):
        assert not tmhp_flag and row["T_tank_w_in [°C]"] == 10.0  # the mains, bypassing the collector


def test_an_explicit_overnight_preheat_schedule_still_runs_over_midnight():
    """``stc_schedule=[(18, 6)]`` is an enex daily window: open at 0 h, whatever the collector's own hours say."""
    row = one_minute(gas_collector("mains_preheat", [(18.0, 6.0)], preheat_start_hour=18.0, preheat_end_hour=6.0))
    assert row["stc_active [-]"] and row["Q_sol_stc [W]"] > 0.0


@pytest.mark.parametrize(
    ("schedule", "hours", "expected_h"),
    [
        (None, (18.0, 6.0), []),
        (None, (6.0, 18.0), [6.0, 18.0]),
        (None, (0.0, 24.0), []),
        ([(18.0, 6.0)], (18.0, 6.0), [6.0, 18.0]),
    ],
    ids=["implicit-18-06", "implicit-06-18", "implicit-00-24", "explicit-18-06"],
)
def test_the_preheat_window_breakpoints_follow_the_window_in_force(schedule, hours, expected_h):
    """Over one day the implicit 18–06 h window never opens (no breakpoint); an explicit one opens at 18 h."""
    from enex_analysis.dynamic_context import SolarCollectorMainsPreheat

    stc = SolarThermalCollector(preheat_start_hour=hours[0], preheat_end_hour=hours[1])
    adapter = SolarCollectorMainsPreheat(stc, schedule)
    assert adapter.breakpoints(0.0, 24 * HOUR) == [h * HOUR for h in expected_h]


def collector_fields(stc: SolarThermalCollector) -> dict:
    """Every instance field of a collector with its exact type and value."""
    return {name: (type(value), repr(value)) for name, value in vars(stc).items()}


@pytest.mark.parametrize("mode", ["tank_circuit", "mains_preheat"])
def test_the_users_collector_is_left_as_given_after_construction_and_a_run(mode):
    """NumPy float32 hours and coefficients stay float32 on the user's collector; the model computes with a copy.

    The run equals the one with the same values given as Python floats, so
    the copy holds their floats.
    """
    numbers = dict(preheat_start_hour=0.0, preheat_end_hour=24.0, A_stc=2.5, a1_stc=3.5, T_stc_tank_max=80.0)
    stc = SolarThermalCollector(**{k: np.float32(v) for k, v in numbers.items()})
    before = collector_fields(stc)
    model = GasBoilerTank(stc=stc, stc_mode=mode, dV_mix_w_out_max=1e-4, **noon_sun_clock())
    assert collector_fields(stc) == before
    row = one_minute(model)
    assert collector_fields(stc) == before
    assert type(stc.preheat_start_hour) is np.float32 and stc.preheat_end_hour == np.float32(24.0)
    reference = SolarThermalCollector(**{k: float(np.float32(v)) for k, v in numbers.items()})
    expected = one_minute(GasBoilerTank(stc=reference, stc_mode=mode, dV_mix_w_out_max=1e-4, **noon_sun_clock()))
    pd.testing.assert_series_equal(row, expected, check_exact=True)
    assert row["stc_active [-]"]


def test_an_empty_electric_preheat_window_never_runs():
    """The explicit adapter's ``schedule=[]`` closes an electric preheat too."""
    from enex_analysis import dynamic_context as dc
    from enex_analysis.electric_boiler import ElectricBoiler

    stc = SolarThermalCollector(preheat_start_hour=0.0)
    row = one_minute(ElectricBoiler(subsystems={"stc": dc.SolarCollectorMainsPreheat(stc, schedule=[])}, **BASE))
    assert not row["stc_active [-]"] and row["dV_stc [m3/s]"] == 0.0


# ------------------------------------------------------- in-step protection flags


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize(
    "limits, flag, value",
    [
        ({"T_stc_tank_max": 61.0}, "stc_limit_hold [-]", "T_tank_w [°C]"),
        ({"T_stc_boil": 66.0, "T_stc_tank_max": 65.0}, "stc_boil_protected [-]", "T_stc_pump_w_out [°C]"),
    ],
    ids=["storage-limit", "boiling"],
)
def test_a_protection_that_stops_the_tank_loop_within_the_piece_is_flagged(limits, flag, value):
    """Started below the limit, the loop runs until the tank (outlet) passes it within the 30-minute piece.

    TMHP's ramp gives the share ``1 − (T − T_limit)/0.05 K`` from the reported
    temperature; it is below 1, so the protection acted and its flag is set.
    """
    from enex_analysis.eb_stc_tank import EB_STC_tank

    model = EB_STC_tank(
        stc=SolarThermalCollector(A_stc=8.0, **limits), **(BASE | {"heater_capacity": 0.0, "UA_tank": 0.0})
    )
    row = model.analyze_dynamic(1800, 1800, 60.0, [], [20.0], I_DN_schedule=[800.0]).iloc[0]
    limit = limits["T_stc_tank_max"] if flag == "stc_limit_hold [-]" else limits["T_stc_boil"]
    share = 1.0 - (row[value] - limit) / 0.05
    assert 0.0 < share < 1.0
    assert row["stc_duty [-]"] == pytest.approx(share, abs=1e-9)
    assert row[flag]


@pytest.mark.usefixtures("whole_step_pieces")
def test_the_boiling_share_applies_to_the_outlet_after_the_pump():
    """65 °C storage limit, 66 °C boiling: the tank stays below 65 °C, the outlet after the pump passes 66 °C.

    The outlet before the pump (ISO 9806 closed form at the reported tank
    temperature) stays below 66 °C and would give full duty; the duty is the
    boiling ramp of the post-pump outlet ``T_out + E_pump / (ρ c V̇)``, as in
    TMHP's ``_boil_share``.
    """
    from tank_checks import RHO_C, iso9806_outlet_K

    from enex_analysis.eb_stc_tank import EB_STC_tank

    stc = SolarThermalCollector(A_stc=8.0, T_stc_boil=66.0, T_stc_tank_max=65.0)
    model = EB_STC_tank(stc=stc, **(BASE | {"heater_capacity": 0.0, "UA_tank": 0.0}))
    row = model.analyze_dynamic(1800, 1800, 60.0, [], [20.0], I_DN_schedule=[800.0]).iloc[0]
    dV = stc.loop_flow
    T_out_K = iso9806_outlet_K(stc, absorbed_noon_irradiance(stc, 1800.0), row["T_tank_w [°C]"] + 273.15, 293.15, dV)
    T_pump_C = T_out_K - 273.15 + stc.E_stc_pump / (RHO_C * dV)
    assert row["T_tank_w [°C]"] < 65.0 and T_out_K - 273.15 < 66.0 < T_pump_C
    assert row["stc_duty [-]"] == pytest.approx(1.0 - (T_pump_C - 66.0) / 0.05, abs=1e-9)
    assert 0.0 < row["stc_duty [-]"] < 1.0 and row["stc_boil_protected [-]"]


# ------------------------------------------------------- tank loop at its switching point

#: Horizontal collector in diffuse light, linear losses and a 1 W pump: with
#: ``K_d = 1`` it absorbs ``η0 I_dH`` = 82 W/m², so its gain is zero where the
#: water enters at ``T0 + η0 I_dH / a1`` = 40.5 °C (outdoor 20 °C).
SWITCH_COLLECTOR = dict(
    stc_tilt=0,
    sky_model="isotropic",
    K_d_stc=1.0,
    eta0_stc=0.8,
    a1_stc=4.0,
    a2_stc=0.0,
    dT_stc_on=0.4,
    dT_stc_off=0.01,
    E_stc_pump=1.0,
)
SWITCH_I_DH = 102.5
SWITCH_T_C = 20.0 + 0.8 * SWITCH_I_DH / 4.0


def switch_tank(**tank):
    from enex_analysis.eb_stc_tank import EB_STC_tank

    return EB_STC_tank(stc=SolarThermalCollector(**SWITCH_COLLECTOR), **(BASE | {"heater_capacity": 0.0} | tank))


def test_the_tank_loop_heat_is_tmhps_at_the_solved_tank_temperature():
    """A tank 0.5 K below the switching point warms for a minute: TMHP's ``_tank_loop_heat`` at the same end temperature.

    TMHP's own function gives the heat and the share at the temperature enex
    solved; the share is 1, so the pump is still running for the next piece.
    """
    from types import SimpleNamespace

    from tank_checks import MIDNIGHT, NOON_SUN_SITE_ARGS

    from enex_analysis.solar_site import Site, SolarClock
    from enex_analysis.tmhp._stc_scenarios import STCScenario

    model = switch_tank(UA_tank=0.0)
    row = model.analyze_dynamic(60, 60, 40.0, [], [20.0], I_dH_schedule=[SWITCH_I_DH]).iloc[0]

    tmhp = STCScenario()
    tmhp._stc = SolarClock.require(Site(*NOON_SUN_SITE_ARGS), MIDNIGHT, "test").place(
        SolarThermalCollector(**SWITCH_COLLECTOR), "collector"
    )
    ctx = SimpleNamespace(I_DN=0.0, I_dH=SWITCH_I_DH, T0_K=293.15, T_tank_w_K=313.15, current_time_s=0.0)
    state = tmhp._tank_loop_state(ctx, 60.0)
    heat, share, _ = tmhp._tank_loop_heat(ctx, state, row["T_tank_w [°C]"] + 273.15)

    assert state["stc_active"] and row["stc_active [-]"]
    assert share == 1.0 and row["stc_duty [-]"] == 1.0
    assert row["Q_sub_stc [W]"] == pytest.approx(heat, rel=1e-9)
    assert row["Q_sub_stc [W]"] == pytest.approx(4.9039, abs=1e-4)
    assert row["E_stc_pump [W]"] == 1.0
    assert model._subsystems["stc"]._controller["pump_on"]


@pytest.mark.usefixtures("whole_step_pieces")
def test_a_tank_whose_end_temperature_lies_on_the_pump_heat_drop_slides_on_it():
    """Running, the 1 W pump heat alone overshoots the switching point; stopped, the tank cools below it.

    Under TMHP's rule the heat drops by the pump power where the gain reaches
    zero, so the backward-Euler balance has no root.  The piece stays at the
    switching point ``T*`` and runs the share ``d`` of the loop that closes
    the balance:

        ρ c V (T* − T_start) = dt [d E_pump − UA (T* − T_out)].

    Each term is checked on its own; with ``d < 1`` the pump is stopped for
    the next piece.
    """
    from tank_checks import RHO_C

    V, UA, dt, T_start = 0.002, 0.01, 7200.0, 40.0
    model = switch_tank(UA_tank=UA, V_tank_full=V)
    row = model.analyze_dynamic(dt, dt, T_start, [], [20.0], I_dH_schedule=[SWITCH_I_DH]).iloc[0]

    C = RHO_C * V
    loss = UA * (SWITCH_T_C - 20.0)
    d = (C * (SWITCH_T_C - T_start) + dt * loss) / (dt * SWITCH_COLLECTOR["E_stc_pump"])
    assert 0.0 < d < 1.0
    assert row["T_tank_w [°C]"] == pytest.approx(SWITCH_T_C, abs=1e-6)
    assert row["stc_duty [-]"] == pytest.approx(d, rel=1e-6)
    assert row["E_stc_pump [W]"] == pytest.approx(d * SWITCH_COLLECTOR["E_stc_pump"], rel=1e-6)
    assert row["Q_sub_stc [W]"] == pytest.approx(d * SWITCH_COLLECTOR["E_stc_pump"], rel=1e-6)
    assert row["Q_tank_loss [W]"] == pytest.approx(UA * (row["T_tank_w [°C]"] - 20.0), rel=1e-12)
    stored = C * (row["T_tank_w [°C]"] - T_start)
    supplied = dt * (row["Q_sub_stc [W]"] - row["Q_tank_loss [W]"])
    assert abs(stored - supplied) <= 1e-9 * C * (T_start + 273.15) + 1e-6
    assert not model._subsystems["stc"]._controller["pump_on"]


# ------------------------------------------------------- tank loop on its storage-limit ramp

#: Horizontal 8 m² collector in 800 W/m² diffuse light with a 39 °C storage
#: limit, on an insulated tank at 38 °C without draw or heater: the loop
#: ends the step on the 0.05 K storage-limit ramp, whose heat falls by
#: about 87 kW/K, much faster than the tank's heat capacity rises.
RAMP_CAP_C = 39.0
RAMP_I_DH = 800.0


def ramp_tank(V: float, area: float = 8.0, target: float = 40.0):
    from enex_analysis.eb_stc_tank import EB_STC_tank

    stc = SolarThermalCollector(A_stc=area, stc_tilt=0, sky_model="isotropic", K_d_stc=1.0, T_stc_tank_max=RAMP_CAP_C)
    return EB_STC_tank(
        stc=stc, **(BASE | {"heater_capacity": 0.0, "UA_tank": 0.0, "V_tank_full": V, "T_mix_w_out_C": target})
    )


def ramp_heat(T_K: float, area: float = 8.0) -> float:
    """Loop heat [W] into a tank at ``T_K``: storage-ramp share × (ISO 9806 gain + pump power), written apart."""
    from tank_checks import RHO_C, iso9806_outlet_K

    from enex_analysis.tmhp.constants import rho_w

    stc = SolarThermalCollector(A_stc=area)
    dV = 0.02 * area / rho_w  # ISO test flow 0.02 kg/(s·m²)
    gain = RHO_C * dV * (iso9806_outlet_K(stc, stc.eta0_stc * RAMP_I_DH, T_K, 293.15, dV) - T_K)
    share = min(1.0, max(0.0, 1.0 - (T_K - 273.15 - RAMP_CAP_C) / 0.05))
    heat: float = share * (gain + float(stc.E_stc_pump))
    return heat


def ramp_end_K(V: float, dt: float, area: float = 8.0, T_start_C: float = 38.0) -> float:
    """End temperature [K] of ``ρcV (T − T_start) = dt Q(T)`` solved to 1e-14 K."""
    from scipy.optimize import brentq
    from tank_checks import RHO_C

    def balance(T_K: float) -> float:
        residual: float = RHO_C * V * (T_K - T_start_C - 273.15) - dt * ramp_heat(T_K, area)
        return residual

    lo = RAMP_CAP_C + 273.15
    return float(brentq(balance, lo, lo + 0.05, xtol=1e-14, rtol=4 * np.finfo(float).eps))


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize(
    "V, dt, target, T_end_C",
    [(0.02, 3600.0, 40.0, 39.049718866), (0.05, 7200.0, 40.0, 39.049648607), (0.05, 7200.0, 35.0, 39.049648607)],
    ids=["20L-1h", "50L-2h-target40", "50L-2h-target35"],
)
def test_a_tank_on_the_storage_ramp_ends_at_the_root_of_its_continuous_balance(V, dt, target, T_end_C):
    """The steep ramp is continuous: the step ends at its root, on the ramp share, with one heat ledger.

    The end temperature is the root of a separately written balance solved
    to 1e-14 K; the duty is the ramp share at the reported temperature (no
    sliding share), the tank heat is that balance's heat there, and it is
    the loop's return minus draw, as on every other piece.  The service
    target, unused without a draw, does not matter.
    """
    row = ramp_tank(V, target=target).analyze_dynamic(dt, dt, 38.0, [], [20.0], I_dH_schedule=[RAMP_I_DH]).iloc[0]
    end_K = row["T_tank_w [°C]"] + 273.15
    T_ref_K = ramp_end_K(V, dt)
    assert T_ref_K - 273.15 == pytest.approx(T_end_C, abs=1e-9)
    assert end_K == pytest.approx(T_ref_K, abs=1e-9)
    assert row["stc_duty [-]"] == pytest.approx(1.0 - (end_K - 273.15 - RAMP_CAP_C) / 0.05, abs=1e-12)
    assert row["Q_sub_stc [W]"] == pytest.approx(ramp_heat(end_K), rel=1e-9)
    assert row["Q_sub_stc [W]"] == pytest.approx(row["Q_stc_pump_w_out [W]"] - row["Q_stc_w_in [W]"], rel=1e-12)
    assert row["E_stc_pump [W]"] == pytest.approx(row["stc_duty [-]"] * 50.0, rel=1e-12)


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize("V", [0.01, 0.02, 0.05, 0.1])
def test_storage_ramps_of_small_tanks_solve_on_the_ramp_share(V):
    """2–32 m² collectors over 0.5–6 h steps: every run solves, and the duty is the ramp share at its end."""
    for area in (2.0, 8.0, 16.0, 32.0):
        for dt in (1800.0, 3600.0, 7200.0, 10800.0, 21600.0):
            row = ramp_tank(V, area).analyze_dynamic(dt, dt, 38.0, [], [20.0], I_dH_schedule=[RAMP_I_DH]).iloc[0]
            share = min(1.0, max(0.0, 1.0 - (row["T_tank_w [°C]"] - RAMP_CAP_C) / 0.05))
            assert row["stc_duty [-]"] == pytest.approx(share, abs=1e-9), (area, dt)
            assert row["Q_sub_stc [W]"] == pytest.approx(
                row["Q_stc_pump_w_out [W]"] - row["Q_stc_w_in [W]"], rel=1e-12, abs=1e-12
            ), (area, dt)


@pytest.mark.usefixtures("whole_step_pieces")
def test_refinement_alone_closes_a_brent_end_point_beyond_the_tolerance(monkeypatch):
    """50 L, 2 h: Brent's end point leaves more than the energy tolerance; refining in temperature closes it.

    The valve rescue and the sliding share are disabled, so the run can
    succeed only through the refinement.
    """
    from enex_analysis import dynamic_context as dc

    seen = []
    refine = dc._refine_temperature

    def recording(inputs, Q_source, lo, hi, tol_e):
        state, bracket = refine(inputs, Q_source, lo, hi, tol_e)
        seen.append((abs(state.r_energy), tol_e, bracket))
        return state, bracket

    monkeypatch.setattr(dc, "_refine_temperature", recording)
    monkeypatch.setattr(dc, "_solve_on_valve_fraction", lambda *a, **k: None)
    monkeypatch.setattr(dc, "_solve_sliding", lambda *a, **k: pytest.fail("no jump to slide on"))
    row = ramp_tank(0.05).analyze_dynamic(7200, 7200, 38.0, [], [20.0], I_dH_schedule=[RAMP_I_DH]).iloc[0]
    refined, tol, bracket = seen[-1]
    assert refined <= tol and bracket is None
    assert row["T_tank_w [°C]"] + 273.15 == pytest.approx(ramp_end_K(0.05, 7200.0), abs=1e-9)


@pytest.mark.usefixtures("whole_step_pieces")
def test_a_steep_ramp_within_float64_resolution_solves():
    """32 m² on 2 L over 6 h: ``dt·|dQ/dT|·ulp(T)`` is below the tolerance, and the step ends at the root."""
    V, area, dt = 0.002, 32.0, 21600.0
    row = ramp_tank(V, area).analyze_dynamic(dt, dt, 38.0, [], [20.0], I_dH_schedule=[RAMP_I_DH]).iloc[0]
    end_K = row["T_tank_w [°C]"] + 273.15
    assert end_K == pytest.approx(ramp_end_K(V, dt, area), abs=1e-9)
    assert row["stc_duty [-]"] == pytest.approx(1.0 - (end_K - 273.15 - RAMP_CAP_C) / 0.05, abs=1e-12)


# ------------------------------------------------------- mains preheat at the makeup flow


def absorbed_noon_irradiance(stc: SolarThermalCollector, dt: float) -> float:
    """Absorbed irradiance S [W/m²] of 800 W/m² beam over ``[0, dt)`` on the noon-sun clock (TMHP's own functions)."""
    from tank_checks import MIDNIGHT, NOON_SUN_SITE_ARGS

    from enex_analysis.solar_site import Site, SolarClock

    placed = SolarClock.require(Site(*NOON_SUN_SITE_ARGS), MIDNIGHT, "test").place(stc, "collector")
    return float(placed.absorbed_irradiance(placed.plane_irradiance(800.0, 0.0, 0.0, dt)))


def flow_exergy_W(dV: float, T_C: float, T0_C: float) -> float:
    """Exergy flow of water [W]: ``ρ c V̇ [(T − T0) − T0 ln(T/T0)]``."""
    from tank_checks import RHO_C

    T, T0 = T_C + 273.15, T0_C + 273.15
    return float(RHO_C * dV * ((T - T0) - T0 * np.log(T / T0)))


def test_a_draw_above_the_former_rated_flow_runs_in_line_below_a_low_storage_limit():
    """A 1e-4 m³/s makeup (2.5 × the ISO test flow of the 2 m² collector) leaves at the closed-form outlet,
    below a 20 °C storage limit: in line for the whole minute, the feed is that outlet."""
    from tank_checks import iso9806_outlet_K

    from enex_analysis.eb_stc_preheat import EB_STC_preheat

    stc = SolarThermalCollector(preheat_start_hour=0.0, T_stc_tank_max=20.0)
    model = EB_STC_preheat(stc=stc, **(BASE | {"heater_capacity": 0.0}))
    r = model.analyze_dynamic(60, 60, 40.0, [("00:00", "24:00", 1.0)], [20.0], I_DN_schedule=[800.0]).iloc[0]
    dV = r["dV_tank_w_in [m3/s]"]
    assert dV == pytest.approx(1e-4, rel=1e-12) and dV > 0.02 * stc.A_stc / 1000.0
    T_out = iso9806_outlet_K(stc, absorbed_noon_irradiance(stc, 60.0), 288.15, 293.15, dV) - 273.15
    assert 15.0 < T_out < 20.0
    assert r["stc_active [-]"] and r["stc_duty [-]"] == 1.0 and not r["stc_limit_hold [-]"]
    assert r["T_stc_w_out [°C]"] == pytest.approx(T_out, abs=1e-9)
    assert r["T_tank_w_in [°C]"] == pytest.approx(T_out, abs=1e-9)


@pytest.mark.usefixtures("whole_step_pieces")
def test_the_mixing_of_a_partial_bypass_is_the_exergy_the_collector_ledger_adds():
    """Bypassed for part of the step (the makeup falls within it), the collector outlet mixes with mains water.

    The mixing destruction ``X(G_stc, T_out) + X(G_in − G_stc, T_mains) − X(G_in, T_in)`` from the reported
    flows and temperatures is the part of ``Xc_stc`` beyond the collector's own ledger, and ``Xc_stc`` closes
    the boundary of collector and bypass: ``X_sol − X_l + X(G_in, T_mains) − X(G_in, T_in)``.
    """
    from enex_analysis.eb_stc_preheat import EB_STC_preheat

    model = EB_STC_preheat(stc=SolarThermalCollector(preheat_start_hour=0.0), **(BASE | {"heater_capacity": 6000.0}))
    r = model.analyze_dynamic(
        HOUR, HOUR, 45.0, [("00:00", "24:00", 0.05695)], [20.0], I_DN_schedule=[800.0], T_sup_w_schedule=[15.0]
    ).iloc[0]
    s = r["stc_duty [-]"]
    assert 0.0 < s < 1.0
    dV_in, dV_stc, T0 = r["dV_tank_w_in [m3/s]"], r["dV_stc [m3/s]"], r["T0 [°C]"]
    mixing = (
        flow_exergy_W(dV_stc, r["T_stc_w_out [°C]"], T0)
        + flow_exergy_W(dV_in - dV_stc, 15.0, T0)
        - flow_exergy_W(dV_in, r["T_tank_w_in [°C]"], T0)
    )
    assert mixing > 0.0
    own = r["X_sol_stc [W]"] + r["X_stc_w_in [W]"] - r["X_stc_pump_w_out [W]"] - r["X_l_stc [W]"]
    assert r["X_stc_w_in [W]"] == pytest.approx(flow_exergy_W(dV_stc, 15.0, T0), rel=1e-12)
    assert r["Xc_stc [W]"] - own == pytest.approx(mixing, rel=1e-9)
    boundary = (
        r["X_sol_stc [W]"]
        - r["X_l_stc [W]"]
        + flow_exergy_W(dV_in, 15.0, T0)
        - flow_exergy_W(dV_in, r["T_tank_w_in [°C]"], T0)
    )
    assert r["Xc_stc [W]"] == pytest.approx(boundary, rel=1e-9)


# ------------------------------------------------------------ stagnation temperature


def placed_models():
    from enex_analysis.eb_stc_preheat import EB_STC_preheat
    from enex_analysis.eb_stc_tank import EB_STC_tank

    return {"tank-loop": EB_STC_tank, "preheat": EB_STC_preheat}


@pytest.mark.parametrize("name", ["tank-loop", "preheat"])
def test_a_quadratic_loss_law_without_radiation_stagnates_at_the_outdoor_temperature(name):
    """``a1 = 0``, ``a2 > 0`` and no radiation: the loss law ``a2 y|y| = 0`` has the root ``y = 0``, so the idle
    collector is at −10 °C outdoors and the 4 °C freeze protection drains it."""
    model = placed_models()[name](stc=SolarThermalCollector(a1_stc=0.0, a2_stc=0.015), **BASE)
    r = model.analyze_dynamic(60, 60, 40.0, [], [-10.0], I_DN_schedule=[0.0]).iloc[0]
    assert r["T_stc_stag [°C]"] == pytest.approx(-10.0, abs=1e-12)
    assert r["stc_freeze_protected [-]"] and not r["stc_active [-]"]


@pytest.mark.parametrize("name", ["tank-loop", "preheat"])
def test_a_quadratic_loss_law_in_sunshine_stagnates_at_its_closed_form(name):
    """``a1 = 0``: ``S = a2 y²`` gives ``T_stag = T0 + √(S/a2)`` with TMHP's absorbed irradiance ``S``."""
    stc = SolarThermalCollector(a1_stc=0.0, a2_stc=0.015)
    model = placed_models()[name](stc=stc, **BASE)
    r = model.analyze_dynamic(60, 60, 40.0, [], [-10.0], I_DN_schedule=[800.0]).iloc[0]
    S = absorbed_noon_irradiance(stc, 60.0)
    assert r["T_stc_stag [°C]"] == pytest.approx(-10.0 + np.sqrt(S / 0.015), rel=1e-12)


@pytest.mark.parametrize("name", ["tank-loop", "preheat"])
def test_a_lossless_collector_is_rejected(name):
    """``a1 = a2 = 0`` has no finite stagnation temperature: rejected by name instead of an infinite reading."""
    with pytest.raises(ValueError, match="a1_stc = a2_stc = 0 describes a lossless collector"):
        placed_models()[name](stc=SolarThermalCollector(a1_stc=0.0, a2_stc=0.0), **BASE)


# ------------------------------------------------------------------- clocks


def pv_minute(pv_start_time, start_time="2026-06-21 00:00") -> pd.Series:
    from enex_analysis.eb_pv_ess import EB_PV_ESS
    from enex_analysis.tmhp.subsystems import PhotovoltaicSystem

    model = EB_PV_ESS(pv=PhotovoltaicSystem(start_time=pv_start_time), **(BASE | {"start_time": start_time}))
    return model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0]).iloc[0]


@pytest.mark.parametrize(
    "pv_start_time",
    ["2026-06-21 00:00", "2026-06-21 03:00Z", "2026-06-21 00:00-03:00", pd.Timestamp("2026-06-21 03:00", tz="UTC")],
    ids=["naive", "utc-text", "offset-text", "utc-timestamp"],
)
def test_a_device_clock_at_the_same_instant_matches_the_model_clock(pv_start_time):
    """Midnight at UTC−3 (the noon-sun clock) is 03:00 UTC: every spelling of that instant is the model's clock."""
    pd.testing.assert_series_equal(pv_minute(pv_start_time), pv_minute(None))


def test_a_device_clock_a_year_apart_is_a_conflict():
    with pytest.raises(ValueError, match="pv start_time = '2025-06-21 00:00' differs from the model's start_time"):
        pv_minute("2025-06-21 00:00")


def test_a_reused_tank_loop_runs_on_the_clock_set_for_its_next_run():
    """Host and collector moved to the next day between runs: the second run is the fresh pair on that day."""
    from enex_analysis import dynamic_context as dc
    from enex_analysis.electric_boiler import ElectricBoiler

    def run(model) -> pd.Series:
        return model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0]).iloc[0]

    collector = SolarThermalCollector(start_time="2026-06-21 00:00")
    model = ElectricBoiler(subsystems={"stc": dc.SolarCollectorTankLoop(collector)}, **BASE)
    first = run(model)
    model.start_time = collector.start_time = "2026-06-22 00:00"
    second = run(model)
    fresh = run(
        ElectricBoiler(
            subsystems={"stc": dc.SolarCollectorTankLoop(SolarThermalCollector(start_time="2026-06-22 00:00"))},
            **(BASE | {"start_time": "2026-06-22 00:00"}),
        )
    )
    pd.testing.assert_series_equal(second, fresh)
    assert second["I_sol_stc [W/m2]"] != first["I_sol_stc [W/m2]"]


# ------------------------------------------------------------ step irradiance

SUNRISE_SITE_ARGS = (37.57, 126.98, 4.0)
"""Seoul's position on a UTC+4 clock: local midnight is 05:00 KST, so the first hour is the sunrise hour."""


def east_wall_pv():
    from enex_analysis.tmhp.subsystems import PhotovoltaicSystem

    return PhotovoltaicSystem(pv_tilt=90, pv_azimuth=90, sky_model="isotropic")


def sunrise_hour(model, draw=(), dni: float = 300.0) -> tuple[pd.Series, list]:
    """One 3600 s step of the sunrise hour; its row and the beam warnings."""
    import warnings

    from enex_analysis.solar_site import BeamBelowHorizonWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        row = model.analyze_dynamic(3600, 3600, 50.0, list(draw), [20.0], I_DN_schedule=[dni]).iloc[0]
    return row, [w for w in caught if issubclass(w.category, BeamBelowHorizonWarning)]


def whole_step_plane(device, start_time: str = "2026-06-21 00:00") -> dict:
    """TMHP ``plane_irradiance`` of the whole sunrise hour at the device placed on the sunrise clock."""
    from enex_analysis.solar_site import Site, SolarClock

    placed = SolarClock.require(Site(*SUNRISE_SITE_ARGS), start_time, "test").place(device, "test")
    plane: dict = placed.plane_irradiance(300.0, 0.0, 0.0, 3600.0)
    return plane


def sunrise_pv(**options):
    from enex_analysis.eb_pv_ess import EB_PV_ESS
    from enex_analysis.solar_site import Site

    clock = {"site": Site(*SUNRISE_SITE_ARGS), "start_time": "2026-06-21 00:00"}
    return EB_PV_ESS(pv=east_wall_pv(), **(BASE | clock | {"heater_capacity": 0.0} | options))


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize(
    ("options", "draw"),
    [({}, ()), ({"on_schedule": {"winter": [(1 / 3, 2 / 3)]}}, ()), ({}, [("00:20", "00:40", 0.5)])],
    ids=["one-piece", "heater-window", "draw-boundary"],
)
def test_pieces_of_a_sunrise_step_keep_the_step_irradiance(options, draw):
    """A zero-capacity heater window or a draw boundary splits the step but not its solar input.

    The expected plane irradiance is TMHP's ``plane_irradiance`` over the
    whole hour (the review measured 269.708 W/m² there and 179.806 W/m² when
    the pieces each sampled their own part of the sunrise).
    """
    expected = whole_step_plane(east_wall_pv())
    model = sunrise_pv(**options)
    row, warned = sunrise_hour(model, draw)
    assert len(model.pieces) == (1 if not options and not draw else 3)
    assert row["I_sol_pv [W/m2]"] == pytest.approx(expected["total"], rel=1e-12)
    assert row["I_sol_pv [W/m2]"] == pytest.approx(269.708453, rel=1e-8)
    assert row["E_pv_out [W]"] == pytest.approx(sunrise_hour(sunrise_pv())[0]["E_pv_out [W]"], rel=1e-12)
    assert not warned


@pytest.mark.parametrize("mode", ["tank_circuit", "mains_preheat"])
def test_pieces_of_a_sunrise_step_keep_the_collector_plane_irradiance(mode):
    """The collector's plane irradiance and absorbed irradiance of a split sunrise hour are the whole hour's."""
    from enex_analysis.solar_site import Site

    stc = SolarThermalCollector(stc_tilt=90, stc_azimuth=90, preheat_start_hour=0.0)
    expected = whole_step_plane(stc)
    clock = {"site": Site(*SUNRISE_SITE_ARGS), "start_time": "2026-06-21 00:00"}
    for draw in ((), [("00:20", "00:40", 0.5)]):
        model = GasBoilerTank(stc=stc, stc_mode=mode, dV_mix_w_out_max=1e-4, **clock)
        row, warned = sunrise_hour(model, draw)
        assert row["I_sol_stc [W/m2]"] == pytest.approx(expected["total"], rel=1e-12)
        assert not warned


def test_a_dark_step_with_beam_warns_once_at_its_start():
    """Beam at local midnight in Seoul: one dark step, reported once at its start, however many pieces."""
    from enex_analysis.solar_site import Site

    clock = {"site": Site(37.57, 126.98, 9.0)}
    for options in ({}, {"on_schedule": {"winter": [(1 / 3, 2 / 3)]}}):
        model = sunrise_pv(**(clock | options))
        row, warned = sunrise_hour(model)
        assert row["I_sol_pv [W/m2]"] == 0.0
        assert len(warned) == 1
        assert "in 1 step(s), the first starting at 0 s" in str(warned[0].message)


def test_a_beam_warning_raised_as_an_error_keeps_the_previous_run(tmp_path):
    """The warning is part of the run: promoted to an error, it leaves the results and CSV of the last run (and, as
    every run, the battery as given)."""
    import warnings

    from enex_analysis.solar_site import BeamBelowHorizonWarning, Site

    model = sunrise_pv()
    csv = tmp_path / "steps.csv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BeamBelowHorizonWarning)
        first = model.analyze_dynamic(3600, 3600, 50.0, [], [20.0], I_DN_schedule=[300.0], result_save_csv_path=csv)
    soc, pieces, written = model.ess.SOC_ess, model.pieces.copy(), csv.read_text()
    assert soc == model.ess.SOC_init != first["SOC_ess [-]"].iat[-1]  # the run charged the model's own copy

    model.site = Site(37.57, 126.98, 9.0)  # midnight in Seoul: the beam arrives in the dark
    with warnings.catch_warnings():
        warnings.simplefilter("error", BeamBelowHorizonWarning)
        with pytest.raises(BeamBelowHorizonWarning):
            model.analyze_dynamic(3600, 3600, 50.0, [], [20.0], I_DN_schedule=[300.0], result_save_csv_path=csv)
    assert model.ess.SOC_ess == soc
    pd.testing.assert_frame_equal(model.pieces, pieces)
    assert csv.read_text() == written
    assert len(first) == 1


# ------------------------------------------------------- live collector values


@pytest.mark.parametrize(("name", "value"), [("alpha_stc", 0.1), ("a1_stc", "3.5"), ("a2_stc", float("nan"))])
def test_the_collector_helper_checks_live_values_like_the_models(name, value):
    """A value set after construction that a model rejects is rejected by ``calc_stc_performance`` too."""
    from tank_checks import MIDNIGHT, SITE_ARGS

    from enex_analysis.enex_functions import calc_stc_performance
    from enex_analysis.solar_site import Site

    collector = SolarThermalCollector()
    setattr(collector, name, value)
    with pytest.raises(ValueError, match=name) as helper:
        calc_stc_performance(
            800.0, 0.0, 313.15, 293.15, collector=collector, site=Site(*SITE_ARGS), start_time=MIDNIGHT, time_s=0.0
        )
    with pytest.raises(ValueError, match=name) as model:
        one_minute(GasBoilerTank(stc=collector, dV_mix_w_out_max=1e-4, **noon_sun_clock()))
    assert str(model.value) in (str(helper.value), f"subsystem 'stc': {helper.value}")


@pytest.mark.parametrize("active", [True, False], ids=["active", "idle"])
def test_the_collector_helper_reports_the_outdoor_temperature_as_stagnation_in_the_dark(active):
    """No irradiance, a quadratic-only loss law: the idle absorber is at T0 (the loss law's only root).

    TMHP's stagnation formula divides 0/0 there; the helper answers T0 like
    the models' adapters, finite and without a numerical warning.
    """
    import warnings

    from enex_analysis.enex_functions import calc_stc_performance

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = calc_stc_performance(
            0.0,
            0.0,
            313.15,
            263.15,
            collector=SolarThermalCollector(a1_stc=0.0, a2_stc=0.015),
            **solar_clock(),
            time_s=0.0,
            dt_s=3600.0,
            is_active=active,
        )
    assert result["T_stc_stag_K"] == 263.15


@pytest.mark.parametrize("active", [True, False], ids=["active", "idle"])
@pytest.mark.parametrize("diffuse", [0.0, 800.0], ids=["dark", "lit"])
@pytest.mark.parametrize("ambient", [float("nan"), float("inf"), -float("inf"), 0.0], ids=["nan", "inf", "-inf", "0K"])
def test_the_collector_helper_rejects_an_ambient_temperature_that_is_not_a_finite_absolute_one(
    active, diffuse, ambient
):
    """In the dark and in sunshine alike: an ambient temperature that is no finite value above 0 K is named.

    The dark branch would otherwise copy it into the stagnation temperature
    (NaN or infinite) and the lit branch fail on the stagnation result.
    """
    from enex_analysis.enex_functions import calc_stc_performance

    def call(T0_K: float) -> dict:
        result: dict = calc_stc_performance(
            0.0,
            diffuse,
            313.15,
            T0_K,
            collector=SolarThermalCollector(),
            **noon_sun_clock(),
            time_s=0.0,
            dt_s=60.0,
            is_active=active,
        )
        return result
        return result

    assert (call(293.15)["I_sol_stc"] > 0.0) == (diffuse > 0.0)  # the branch the case names
    with pytest.raises(ValueError, match="T0_K must be finite and above 0 K"):
        call(ambient)


SOLSTICE = pd.Timestamp("2026-06-21")


@pytest.mark.parametrize(
    ("start_time", "expected"),
    [
        ("2026-06-21", SOLSTICE),
        (" 2026-06-21 00:00 ", SOLSTICE),
        ("2026-06-21T00:00:00", SOLSTICE),
        ("20260621", SOLSTICE),
        ("2026-06-20 15:00Z", SOLSTICE),  # aware: read at the site's 9 h
        ("2026-06-21 00:00+09:00", SOLSTICE),
        (datetime.date(2026, 6, 21), SOLSTICE),
        (datetime.datetime(2026, 6, 21), SOLSTICE),
        (datetime.datetime(2026, 6, 20, 15, tzinfo=ZoneInfo("UTC")), SOLSTICE),
        (np.datetime64("2026-06-21"), SOLSTICE),
        (np.datetime64("2026-06-21T00:00", "ns"), SOLSTICE),
        (np.datetime64("2026-06-21T00:00", ("m", 15)), SOLSTICE),
        (SOLSTICE, SOLSTICE),
        (pd.Timestamp("2026-06-21", tz="Asia/Seoul"), SOLSTICE),
    ],
    ids=repr,
)
def test_an_iso_string_or_a_date_time_object_is_a_start_time(start_time, expected):
    """Each is local standard midnight on 21 June 2026 at UTC+9."""
    from enex_analysis.solar_site import local_midnight

    got = local_midnight(start_time, 9.0)
    assert got == expected and got.tzinfo is None


@pytest.mark.parametrize(
    "start_time",
    [0, 1.5, True, np.int64(12345678), np.timedelta64(1, "D"), None, pd.NaT, np.datetime64("NaT", "ns"), ["2026-06-21"]]
    + ["", "now", "21", "2026-06", "06/21/2026", "21.06.2026", "June 21, 2026", "2026-02-30", "2026-06-21 25:00"],
    ids=repr,
)
def test_a_number_or_a_string_that_is_not_iso_is_no_start_time(start_time):
    """pandas reads a number as nanoseconds after 1970, and guesses which of 06/21 and 21.06 is the month."""
    from enex_analysis.solar_site import local_midnight

    with pytest.raises(ValueError, match="start_time must be a calendar time .*ISO 8601"):
        local_midnight(start_time, 9.0)


def test_an_aware_start_time_needs_the_sites_offset():
    from enex_analysis.solar_site import local_midnight

    with pytest.raises(ValueError, match="carries a time zone"):
        local_midnight("2026-06-21T00:00+09:00", None)


def test_another_devices_jump_is_not_closed_by_a_stopped_collectors_sliding_share():
    """A thermostat-like device drops 0.05 W at 40 °C while a sliding device is off there: no sliding share.

    The 2 L tank 0.01 K below 40 °C has no root (−96 J below, +84 J above
    the jump of the other device, whose 180 J drop over the hour exceeds the
    tolerance).  The device that offers ``"slide"`` gives no heat on either
    side, so the jump is not its own: closing the balance with its running
    side (1 kW) would put heat into the tank that nothing delivers.  The
    solve reports the missing root instead.
    """
    from enex_analysis import dynamic_context as dc

    switch_K = 313.15

    def jumper(tank_K: float, _dV: float) -> float:
        return 0.05 if tank_K < switch_K else 0.0

    inputs = dc.TankStepInputs(
        tank=dc.TankProperties(0.002, 0.0, 0.0, 0.05),
        T_start_K=switch_K - 0.01,
        level_start=1.0,
        dt=3600.0,
        plan=dc.MakeupPlan("match_outflow"),
        dV_mix_req=0.0,
        T_sup_K=283.15,
        T_makeup_K=283.15,
        T_mix_target_K=313.15,
        T_amb_K=293.15,
        sub_states={
            "thermostat": {"Q_contribution": jumper, "E_subsystem": 0.0},
            "loop": {"Q_contribution": 0.0, "E_subsystem": 0.0, "slide": lambda T, dV: (1000.0, 10.0)},
        },
    )
    C = inputs.tank.heat_capacity(1.0)
    tol = 1e-9 * C * inputs.T_start_K + 1e-6
    _, bracket = dc._refine_temperature(inputs, 0.0, 280.0, 400.0, tol)
    assert bracket is not None
    lower, upper = bracket
    assert lower.T_end_K < switch_K <= upper.T_end_K == np.nextafter(lower.T_end_K, np.inf)
    assert dc._solve_sliding(inputs, 0.0, bracket, tol) is None
    with pytest.raises(RuntimeError, match="tank energy residual"):
        dc.solve_tank_step(inputs, 0.0, None)


# ------------------------------------------------------- device site fields and Site numbers

LONDON = (51.5, 0.0, 0.0)


def london_clock() -> dict:
    from enex_analysis.solar_site import Site

    return {"site": Site(*LONDON), "start_time": "2026-06-21"}


def place_device(kind: str, device) -> None:
    """Place ``device`` the way ``kind`` does: a model run (collectors), a model build (PV) or the helper."""
    from enex_analysis.eb_pv_ess import EB_PV_ESS
    from enex_analysis.enex_functions import calc_stc_performance

    if kind == "pv":
        EB_PV_ESS(pv=device, **(BASE | london_clock()))
    elif kind == "helper":
        calc_stc_performance(0.0, 0.0, 313.15, 293.15, collector=device, **london_clock(), time_s=0.0)
    else:
        model = GasBoilerTank(stc=device, stc_mode=kind, dV_mix_w_out_max=1e-4, **london_clock())
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])


# (field, value, conflicts): a value other than TMHP's default and the site; the site's own value;
# TMHP's default (utc_offset_h 9 h, which every float type holds exactly).
DEVICE_SITE_CASES = [("longitude", 127.0, True), ("longitude", 0.0, False), ("utc_offset_h", 9.0, False)]


@pytest.mark.parametrize("cast", [float, np.float16, np.float32], ids=lambda t: t.__name__)
@pytest.mark.parametrize(("field", "value", "conflicts"), DEVICE_SITE_CASES, ids=["127E", "site", "default"])
@pytest.mark.parametrize("kind", ["tank_circuit", "mains_preheat", "pv", "helper"])
def test_a_device_site_field_is_compared_as_its_python_float(kind, field, value, conflicts, cast):
    """A NumPy device coordinate gives the outcome of its Python float, and the device keeps the value given.

    ``np.float16(127.0)`` equals TMHP's default longitude 126.98 at float16
    precision; compared as 127.0 it conflicts with a model site at 0° E,
    as the Python value does.
    """
    from enex_analysis.tmhp.subsystems import PhotovoltaicSystem

    make = PhotovoltaicSystem if kind == "pv" else SolarThermalCollector
    device = make(**{field: cast(value)})
    before = {
        name: (type(v), repr(v))
        for name, v in vars(device).items()
        if name in ("latitude", "longitude", "utc_offset_h")
    }
    if conflicts:
        with pytest.raises(ValueError, match=rf"{field} = .* differs from the model's site\.{field}"):
            place_device(kind, device)
    else:
        place_device(kind, device)
    after = {
        name: (type(v), repr(v))
        for name, v in vars(device).items()
        if name in ("latitude", "longitude", "utc_offset_h")
    }
    assert after == before


@pytest.mark.parametrize("field", ["latitude", "longitude", "utc_offset_h"])
@pytest.mark.parametrize(
    "value",
    [
        np.timedelta64(9, "ns"),
        np.timedelta64(9, "h"),
        np.datetime64("2026-06-21"),
        datetime.timedelta(hours=9),
        datetime.datetime(2026, 6, 21),
        10**400,
    ],
    ids=["ns", "hours", "datetime64", "timedelta", "datetime", "10**400"],
)
def test_a_site_number_is_no_duration_date_or_out_of_range_integer(field, value):
    """Each site field rejects temporal values and integers beyond float64 with a ValueError naming it."""
    from enex_analysis.solar_site import Site

    numbers = dict(zip(("latitude", "longitude", "utc_offset_h"), LONDON, strict=True)) | {field: value}
    with pytest.raises(ValueError, match=rf"site {field} must be a real number"):
        Site(**numbers)


@pytest.mark.parametrize("field", ["latitude", "longitude", "utc_offset_h"])
@pytest.mark.parametrize("kind", ["tank_circuit", "mains_preheat", "pv", "helper"])
def test_a_device_site_field_set_beyond_float64_after_construction_is_a_named_value_error(kind, field):
    """A coordinate set to ``10**400`` on a valid device after the model is built is rejected by name.

    TMHP's own constructor checks convert the coordinates with ``float()``,
    whose ``OverflowError`` names no field; the shared real-number check runs
    first on every placement, and the user's device keeps the value set.
    """
    from enex_analysis.eb_pv_ess import EB_PV_ESS
    from enex_analysis.enex_functions import calc_stc_performance
    from enex_analysis.tmhp.subsystems import PhotovoltaicSystem

    device = PhotovoltaicSystem() if kind == "pv" else SolarThermalCollector()
    run: Callable[[], object]
    if kind == "pv":
        run = partial(EB_PV_ESS(pv=device, **(BASE | london_clock())).analyze_dynamic, 3600, 600, 55.0, [], [20.0] * 6)
    elif kind == "helper":
        run = partial(calc_stc_performance, 0.0, 0.0, 313.15, 293.15, collector=device, **london_clock(), time_s=0.0)
    else:
        model = GasBoilerTank(stc=device, stc_mode=kind, dV_mix_w_out_max=1e-4, **london_clock())
        run = partial(model.analyze_dynamic, 60, 60, 45.0, [], [20.0])
    setattr(device, field, 10**400)
    prefix = "pv" if kind == "pv" else "collector"
    with pytest.raises(ValueError, match=rf"{prefix} {field} must be a real number within the float range"):
        run()
    assert getattr(device, field) == 10**400 and type(getattr(device, field)) is int


# ------------------------------------------------- implicit preheat window resolution


def preheat_run(start_h: float, end_h: float, period: float, dt: float) -> tuple[SolarThermalCollector, pd.DataFrame]:
    """An implicit-window mains preheat with a constant draw and beam; the collector and the run's pieces."""
    stc = SolarThermalCollector(preheat_start_hour=start_h, preheat_end_hour=end_h)
    model = GasBoilerTank(stc=stc, stc_mode="mains_preheat", dV_mix_w_out_max=1e-4, **noon_sun_clock())
    n = round(period / dt)
    model.analyze_dynamic(period, dt, 45.0, [("00:00", "24:00", 0.5)], [20.0] * n, I_DN_schedule=[800.0] * n)
    return stc, model.pieces


def test_an_implicit_window_on_whole_seconds_is_tmhps_predicate_at_every_piece_midpoint():
    """0.5–1.25 h with 700 s steps: the pieces split at 1,800 s and 4,500 s and each is in line as TMHP says."""
    stc, pieces = preheat_run(0.5, 1.25, 7000.0, 700.0)
    assert {1800.0, 4500.0} <= set(pieces["time [s]"])
    midpoints_h = (pieces["time [s]"] + pieces["dt [s]"] / 2) / HOUR
    expected = [stc.is_preheat_on(h) for h in midpoints_h]
    assert any(expected) and not all(expected)
    assert [bool(active) for active in pieces["stc_active [-]"]] == expected


def test_a_rounded_opening_can_put_a_piece_in_line_where_tmhps_predicate_is_off():
    """0.4 µs opening, one 0.6 µs step: the edge rounds to midnight, so the piece is in line.

    TMHP's ``is_preheat_on`` with the unrounded 0.4 µs edge is off at the
    piece midpoint 0.3 µs, because 0.3 µs < 0.4 µs: enex reads the predicate
    on the rounded edges, and here the rounding moves the edge across the
    midpoint.
    """
    stc, pieces = preheat_run(4e-7 / HOUR, 3600.0 / HOUR, 6e-7, 6e-7)
    assert list(pieces["dt [s]"]) == [6e-7]
    assert bool(pieces["stc_active [-]"].iloc[0])
    assert not stc.is_preheat_on(3e-7 / HOUR)


def seconds_oracle(start_h: float, end_h: float, pieces: pd.DataFrame) -> list[bool]:
    """The documented rule: each piece midpoint in seconds against the edges rounded to the microsecond."""
    start_s, end_s = round(3600 * start_h, 6), round(3600 * end_h, 6)
    midpoints_s = pieces["time [s]"] + 0.5 * pieces["dt [s]"]
    return [bool(start_s <= mid < end_s) for mid in midpoints_s]


@pytest.mark.parametrize(
    ("start_s", "end_s", "period", "dt"),
    [(1e-6, 3e-6, 4.8e-6, 6e-7), (0.0, 2e-6, 60.0, 60.0), (2.000001, 2.000003, 60.0, 60.0)],
    ids=["1-3us-in-0.6us-steps", "0-2us-in-a-60s-step", "2.000001-2.000003s-in-a-60s-step"],
)
def test_an_implicit_window_compares_each_piece_midpoint_in_seconds_with_the_rounded_edges(start_s, end_s, period, dt):
    """Each piece is in line exactly where its midpoint in seconds lies in the rounded window.

    In these examples ``is_preheat_on`` at the midpoint hour agrees as well.
    In 0.6 µs steps the 1 µs opening lies within 1 µs of its step's edges
    and does not split it: that step (0.6–1.2 µs, midpoint 0.9 µs) stays off
    and the next (midpoint 1.5 µs) is on.
    """
    stc, pieces = preheat_run(start_s / HOUR, end_s / HOUR, period, dt)
    expected = seconds_oracle(start_s / HOUR, end_s / HOUR, pieces)
    assert any(expected) and not all(expected)
    assert [bool(active) for active in pieces["stc_active [-]"]] == expected
    midpoints_h = (pieces["time [s]"] + 0.5 * pieces["dt [s]"]) / HOUR
    assert [stc.is_preheat_on(h) for h in midpoints_h] == expected


def test_a_midpoint_converted_to_hours_can_land_on_an_edge_the_seconds_comparison_leaves_closed():
    """55 µs opening, 2 µs steps: the 54–56 µs piece is off, as in seconds, while ``is_preheat_on`` is on.

    Both edges are whole microseconds, so the rounding moves no edge.  The
    piece midpoint 54e-6 + 0.5 * 2e-6 is 5.4999999999999995e-05 s, below
    55 µs; divided by 3600 it equals the opening hour 55e-6 / 3600.
    """
    start_h = 55e-6 / HOUR
    assert round(3600 * start_h, 6) == 55e-6
    stc, pieces = preheat_run(start_h, 1.0, 32 * 2e-6, 2e-6)
    piece = pieces[pieces["time [s]"] == 54e-6].iloc[0]
    mid_s = piece["time [s]"] + 0.5 * piece["dt [s]"]
    assert mid_s == 5.4999999999999995e-05 < 55e-6 and mid_s / HOUR == start_h
    assert not bool(piece["stc_active [-]"])
    assert stc.is_preheat_on(mid_s / HOUR)
    assert [bool(active) for active in pieces["stc_active [-]"]] == seconds_oracle(start_h, 1.0, pieces)


@pytest.mark.parametrize(
    ("start_s", "end_s", "dt", "cuts", "on"),
    [
        (4e-7, 3600.0, 6e-7, [], [True]),
        (8e-7, 3600.0, 6e-7, [], [False]),
        (0.0, 1e-6, 60.0, [], [False]),
        (0.0, 2e-6, 60.0, [2e-6], [True, False]),
        (2.0000001, 2.0000009, 60.0, [2.0, 2.000001], [False, True, False]),
        (1.0000001, 1.0000009, 60.0, [1.0], [False, False]),
    ],
    ids=["0.4us-opening", "0.8us-opening", "0-1us", "0-2us", "2.0000001-2.0000009s", "1.0000001-1.0000009s"],
)
def test_an_implicit_window_near_a_microsecond_follows_the_documented_rule(start_s, end_s, dt, cuts, on):
    """Each edge rounds to the nearest microsecond; a cut needs more than 1 µs (float) from the step edges and the last cut.

    The documented examples: 0.4 µs rounds to midnight and turns a 0.6 µs
    step on, 0.8 µs rounds to 1 µs and leaves it off; in a 60 s step a cut
    exactly 1 µs after the start is dropped (0–1 µs unseen, 0–2 µs on for
    2 µs); 2.0000001–2.0000009 s rounds to 2.0–2.000001 s, a float difference
    above 1 µs, and is on for that difference, while 1.0000001–1.0000009 s
    rounds to 1.0–1.000001 s, whose float difference 1.000001 − 1.0 is not
    above 1 µs, so the closing cut is dropped and every piece is off.
    """
    assert (2.000001 - 2.0 > 1e-6, 1.000001 - 1.0 > 1e-6) == (True, False)
    _, pieces = preheat_run(start_s / HOUR, end_s / HOUR, dt, dt)
    edges = [0.0, *cuts, dt]
    assert list(pieces["time [s]"]) == edges[:-1]
    assert list(pieces["dt [s]"]) == [b - a for a, b in zip(edges[:-1], edges[1:], strict=True)]
    assert [bool(active) for active in pieces["stc_active [-]"]] == on


# ------------------------------------------------- a collector clock changed after construction


def collector_runs(stc: SolarThermalCollector) -> dict[str, Callable[[], object]]:
    """A run of each collector placement and a ``calc_stc_performance`` call that read ``stc`` live."""
    from enex_analysis.eb_stc_preheat import EB_STC_preheat
    from enex_analysis.eb_stc_tank import EB_STC_tank
    from enex_analysis.enex_functions import calc_stc_performance

    tank, preheat = EB_STC_tank(stc=stc, **BASE), EB_STC_preheat(stc=stc, **BASE)
    clock = {"site": BASE["site"], "start_time": BASE["start_time"]}
    return {
        "tank_circuit": partial(tank.analyze_dynamic, 60, 60, 45.0, [], [20.0]),
        "mains_preheat": partial(preheat.analyze_dynamic, 60, 60, 45.0, [], [20.0]),
        "calc_stc_performance": partial(
            calc_stc_performance, 800.0, 100.0, 313.0, 293.15, collector=stc, time_s=0.0, **clock
        ),
    }


@pytest.mark.parametrize(
    "start_time",
    [0.0, np.float16(313), np.float32(313), np.True_, np.timedelta64(1, "D")],
    ids=["float", "float16", "float32", "numpy-bool", "timedelta64"],
)
@pytest.mark.parametrize("path", ["tank_circuit", "mains_preheat", "calc_stc_performance"])
def test_a_collector_start_time_set_to_a_count_after_construction_is_a_named_value_error(path, start_time):
    """A number or time span set on the live collector is rejected by name before TMHP's checks read it.

    pandas reads a number as nanoseconds after 1970, so it is not a calendar
    time; before this check a float16 overflowed inside pandas and a NumPy
    Boolean or ``timedelta64`` escaped as pandas' ``TypeError``.  The device
    keeps every attribute it had.
    """
    stc = SolarThermalCollector()
    run = collector_runs(stc)[path]
    stc.start_time = start_time
    before = dict(vars(stc))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="collector start_time must be a calendar time"):
            run()
    after = vars(stc)
    assert after.keys() == before.keys() and all(after[k] is before[k] for k in before)


@pytest.mark.parametrize("path", ["tank_circuit", "mains_preheat", "calc_stc_performance"])
def test_a_collector_start_time_changed_to_a_calendar_time_is_still_compared_with_the_models_clock(path):
    """Another local midnight is rejected as a different clock; the model's instant written in UTC is accepted.

    The model starts at 2026-06-21 00:00 at UTC−3, which is 03:00 UTC.
    """
    stc = SolarThermalCollector()
    run = collector_runs(stc)[path]
    stc.start_time = "2026-06-22 00:00"
    with pytest.raises(
        ValueError, match="collector start_time = '2026-06-22 00:00' differs from the model's start_time"
    ):
        run()
    stc.start_time = "2026-06-21 03:00+00:00"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run()


# ------------------------------------------------- flows of a split preheat step


@pytest.mark.usefixtures("whole_step_pieces")
def test_a_split_preheat_step_lacks_collector_flow_by_the_time_average_of_the_bypassed_makeup():
    """The step's makeup minus collector flow is the piece time average of ``(1 − stc_duty) × dV_tank_w_in``.

    Window and draw end at 00:45 in a one-hour step: the first 2,700 s run at
    a partial duty (the storage ramp bypasses part of the makeup) and the
    last 900 s carry no makeup at all, yet the step's collector flow is below
    its makeup flow.
    """
    from enex_analysis.eb_stc_preheat import EB_STC_preheat

    model = EB_STC_preheat(
        stc=SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=0.75), **(BASE | {"heater_capacity": 6000.0})
    )
    step = model.analyze_dynamic(
        3600, 3600, 45.0, [("00:00", "00:45", 0.05695)], [20.0], I_DN_schedule=[800.0], T_sup_w_schedule=[15.0]
    ).iloc[0]
    pieces = model.pieces
    dt, duty = pieces["dt [s]"], pieces["stc_duty [-]"]
    makeup = pieces["dV_tank_w_in [m3/s]"]
    assert list(dt) == [2700.0, 900.0]
    assert 0.0 < duty.iloc[0] < 1.0 and duty.iloc[1] == 0.0 and makeup.iloc[1] == 0.0
    bypassed = float(((1.0 - duty) * makeup * dt).sum() / 3600.0)
    assert bypassed > 0.0
    assert step["dV_tank_w_in [m3/s]"] - step["dV_stc [m3/s]"] == pytest.approx(bypassed, rel=1e-12)
    assert step["dV_stc [m3/s]"] == pytest.approx(float((duty * makeup * dt).sum() / 3600.0), rel=1e-12)
    assert step["dV_tank_w_in [m3/s]"] == pytest.approx(float((makeup * dt).sum() / 3600.0), rel=1e-12)


# ------------------------------------------------- the two midpoint comparisons


def test_a_midpoint_on_an_edge_in_seconds_can_divide_to_just_below_it_in_hours():
    """21 µs opening (the hour just above 21e-6 / 3600), 2 µs steps: the 20–22 µs piece is on, ``is_preheat_on`` off.

    The midpoint 21e-6 s equals both ``3600 * start_h`` and the rounded
    edge, so the seconds comparison opens the piece; divided by 3600 it lies
    just below ``start_h``.
    """
    start_h = math.nextafter(21e-6 / HOUR, math.inf)
    assert 3600 * start_h == round(3600 * start_h, 6) == 21e-6
    stc, pieces = preheat_run(start_h, 1.0, 32 * 2e-6, 2e-6)
    midpoints = pieces["time [s]"] + 0.5 * pieces["dt [s]"]
    piece = pieces[midpoints == 21e-6].iloc[0]
    assert start_h > 21e-6 / HOUR
    assert bool(piece["stc_active [-]"])
    assert not stc.is_preheat_on(21e-6 / HOUR)
    assert [bool(active) for active in pieces["stc_active [-]"]] == seconds_oracle(start_h, 1.0, pieces)


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize(("cast", "bits"), [(np.float16, 13), (np.float32, 26)], ids=["float16", "float32"])
def test_a_numpy_hour_field_is_compared_at_its_own_precision_by_tmhp_but_as_a_python_float_by_enex(cast, bits):
    """Opening at a NumPy 1 h: the piece just before 3,600 s is off in enex, on in the device's ``is_preheat_on``.

    Two steps of ``3600 − 7200 · 2**−bits`` s put the middle piece's midpoint
    an exact number of hours just below 1 h.  Compared with the NumPy field,
    that Python-float hour rounds to 1 h at the field's precision; the
    checked copy's Python-float hours leave it below.
    """
    from enex_analysis.dynamic_context import SolarCollectorMainsPreheat

    start = cast(1.0)
    dt = 3600.0 - 7200 * 2.0**-bits
    stc, pieces = preheat_run(start, 2.0, 2 * dt, dt)
    piece = pieces.iloc[1]
    mid_h = (float(piece["time [s]"]) + 0.5 * float(piece["dt [s]"])) / HOUR
    assert mid_h < 1.0 and (mid_h * HOUR) / HOUR == mid_h
    checked = SolarCollectorMainsPreheat(stc).checked
    assert type(checked.preheat_start_hour) is float and type(stc.preheat_start_hour) is cast
    assert not bool(piece["stc_active [-]"])
    assert not checked.is_preheat_on(mid_h)
    assert stc.is_preheat_on(mid_h)
    assert [bool(active) for active in pieces["stc_active [-]"]] == seconds_oracle(float(start), 2.0, pieces)


# ------------------------------------------------- how a start_time is read


def tank_loop_model(start_time: Any) -> EB_STC_tank:
    """An electric tank with a collector loop on the noon-sun site, starting at ``start_time``."""
    return EB_STC_tank(stc=SolarThermalCollector(), **(BASE | {"start_time": start_time}))


def one_sunny_minute(model: Any) -> pd.DataFrame:
    """One 60 s step with a draw, 800 W/m² direct-normal and 100 W/m² diffuse; the whole frame."""
    return model.analyze_dynamic(
        60, 60, 45.0, [("00:00", "24:00", 0.5)], [20.0], I_DN_schedule=[800.0], I_dH_schedule=[100.0]
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("eta0_stc", 2.0, "eta0_stc must be"), ("sky_model", "bad", "sky_model must be")],
    ids=["rating", "sky-model"],
)
def test_tmhps_constructor_checks_are_its_errors(field, value, message):
    """A value set on a built collector outside TMHP's own checks is TMHP's error, in both placements and the helper."""
    from enex_analysis.enex_functions import calc_stc_performance

    clock = noon_sun_clock()
    collector = SolarThermalCollector()
    setattr(collector, field, value)
    for build in (
        lambda: GasBoilerTank(stc=collector, stc_mode="tank_circuit", **clock),
        lambda: GasBoilerTank(stc=collector, stc_mode="mains_preheat", **clock),
        lambda: calc_stc_performance(800.0, 100.0, 313.0, 293.15, collector=collector, time_s=0.0, **clock),
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            build()


class OwnCollector(SolarThermalCollector):
    """A collector subclass: the models take TMHP's own class only."""


class OwnPV(PhotovoltaicSystem):
    """A PV array subclass: the models take TMHP's own class only."""


def subclass_message(name: str, kind: str, own: str) -> str:
    """The pattern of the TypeError for an instance of ``own``, a subclass of the TMHP class ``kind``."""
    return re.escape(f"{name} must be TMHP's {kind} itself, got an instance of its subclass {own};")


#: Every path that takes a collector: ``(build, argument name)``.
COLLECTOR_PATHS = {
    "EB_STC_tank": (lambda stc: EB_STC_tank(stc=stc, **BASE), "stc"),
    "EB_STC_preheat": (lambda stc: EB_STC_preheat(stc=stc, **BASE), "stc"),
    "gas-loop": (lambda stc: GasBoilerTank(stc=stc, dV_mix_w_out_max=1e-4, **noon_sun_clock()), "stc"),
    "gas-preheat": (
        lambda stc: GasBoilerTank(stc=stc, stc_mode="mains_preheat", dV_mix_w_out_max=1e-4, **noon_sun_clock()),
        "stc",
    ),
    "solar-gas": (lambda stc: SolarAssistedGasBoiler(stc=stc, dV_mix_w_out_max=1e-4, **noon_sun_clock()), "stc"),
    "subsystem": (lambda stc: ElectricBoiler(subsystems={"solar": stc}, **BASE), "subsystem 'solar'"),
    "tank-loop-adapter": (lambda stc: SolarCollectorTankLoop(stc), "stc"),
    "preheat-adapter": (lambda stc: SolarCollectorMainsPreheat(stc), "stc"),
    "helper": (
        lambda stc: calc_stc_performance(800.0, 100.0, 313.0, 293.15, collector=stc, time_s=0.0, **noon_sun_clock()),
        "collector",
    ),
}


@pytest.mark.parametrize("path", list(COLLECTOR_PATHS))
def test_a_collector_subclass_is_a_named_type_error_in_every_path(path):
    """Every model, adapter and the helper take TMHP's own collector class."""
    build, name = COLLECTOR_PATHS[path]
    with pytest.raises(TypeError, match=subclass_message(name, "SolarThermalCollector", "OwnCollector")):
        build(OwnCollector())
    build(SolarThermalCollector())


def test_a_collector_subclass_with_its_own_step_is_no_custom_device():
    """A ``step`` on a collector subclass does not take it past the class check."""

    class Roof(OwnCollector):
        def step(self, *args):
            return {"Q_contribution": 100.0, "E_subsystem": 0.0, "T_tank_w_in_override_K": None}

    with pytest.raises(TypeError, match=subclass_message("subsystem 'roof'", "SolarThermalCollector", "Roof")):
        ElectricBoiler(subsystems={"roof": Roof()}, **BASE)


def test_a_collector_subclass_in_a_subsystem_mapping_is_named_by_its_key():
    """A subclass given beside a valid collector, or as a gas model's ``uv``, names its own entry."""
    for make in (EB_STC_tank, EB_STC_preheat):
        with pytest.raises(
            TypeError, match=subclass_message("subsystem 'roof'", "SolarThermalCollector", "OwnCollector")
        ):
            make(stc=SolarThermalCollector(), subsystems={"roof": OwnCollector()}, **BASE)
    for gas in (GasBoilerTank, SolarAssistedGasBoiler):
        with pytest.raises(
            TypeError, match=subclass_message("subsystem 'uv'", "SolarThermalCollector", "OwnCollector")
        ):
            gas(uv=OwnCollector(), dV_mix_w_out_max=1e-4, **noon_sun_clock())


@pytest.mark.parametrize("mode", ["tank_circuit", "mains_preheat"])
def test_the_collector_factory_takes_its_name_by_keyword_only(mode):
    """A fourth positional argument (once the outlet limit ``T_max_C``) is a TypeError, never a name."""
    from enex_analysis.dynamic_context import make_solar_subsystem

    with pytest.raises(TypeError, match="positional argument"):
        make_solar_subsystem(SolarThermalCollector(), mode, None, 46.0)  # type: ignore[misc]
    with pytest.raises(TypeError, match=subclass_message("roof", "SolarThermalCollector", "OwnCollector")):
        make_solar_subsystem(OwnCollector(), mode, name="roof")


@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_given_collector_adapter_is_named_by_its_current_key(adapter):
    """A model names the collector of an adapter it was given by its own key; alone, the adapter keeps its name."""
    built = adapter(SolarThermalCollector(), name="south")
    model = ElectricBoiler(subsystems={"roof": built}, **BASE)
    model.subsystems = {"east": built}
    built.collector = OwnCollector()

    def named(key: str) -> str:
        return subclass_message(key, "SolarThermalCollector", "OwnCollector")

    for check in (
        model.validate_configuration,
        lambda: model.analyze_steady(45.0, 20.0, 1000.0),
        lambda: model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0]),
    ):
        with pytest.raises(TypeError, match=named("subsystem 'east'")):
            check()
    with pytest.raises(TypeError, match=named("subsystem 'roof'")):
        EB_STC_tank(stc=SolarThermalCollector(), subsystems={"roof": built}, **BASE)
    for gas in (GasBoilerTank, SolarAssistedGasBoiler):
        for argument in ("stc", "uv"):
            with pytest.raises(TypeError, match=named(f"subsystem '{argument}'")):
                gas(**{argument: built}, dV_mix_w_out_max=1e-4, **noon_sun_clock())
    with pytest.raises(TypeError, match=named("south")):
        built.check_ratings()


@pytest.mark.parametrize("method", ["discharge", "charge", "reset", "calc_performance"])
def test_a_pv_array_or_battery_with_its_own_method_over_its_class_is_rejected(method):
    """A PV array or battery holding a method of its own over its class's, such as a saved bound method set back
    after instrumenting it, is rejected before any check: the model's copy would share it, and charging or
    computing through it would act on the device given.  The device is unchanged; without it the model runs."""
    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    name = "pv" if method == "calc_performance" else "ess"
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), **BASE)
    device = getattr(model, name)
    saved = getattr(device, method)
    setattr(device, method, saved)
    before = dict(vars(device))
    with pytest.raises(TypeError, match=f"^{name} holds {method} itself over what its class "):
        one_sunny_minute(model)
    assert vars(device) == before
    delattr(device, method)
    one_sunny_minute(model)
    assert device.SOC_ess == 0.5 if name == "ess" else True


def same_result(got: object, expected: object) -> bool:
    """Whether two results of a check (``None``), a steady snapshot (a dict or a frame) or a run are the same."""
    if isinstance(got, pd.DataFrame) and isinstance(expected, pd.DataFrame):
        return bool(got.equals(expected))
    if isinstance(got, dict) and isinstance(expected, dict):
        return bool(pd.Series(got, dtype=object).equals(pd.Series(expected, dtype=object)))
    return got is None and expected is None


@pytest.mark.parametrize("method", ["plane_irradiance", "absorbed_irradiance", "calc_performance"])
@pytest.mark.parametrize(
    "route", ["subsystem", "tank-loop", "mains-preheat", "tank_circuit", "mains_preheat", "calc_stc_performance"]
)
def test_a_collector_with_its_own_method_over_its_class_is_rejected(route, method):
    """A collector holding a method of its own over its class's, such as a saved bound method set back, is rejected
    on every route, naming the method: the model's copies would share it and compute with the clock and ratings of
    the collector given.  The collector is unchanged; without the method it runs."""
    stc = SolarThermalCollector()
    setattr(stc, method, getattr(stc, method))
    before = dict(vars(stc))

    def build() -> Callable[[], object]:
        adapters = {"tank-loop": SolarCollectorTankLoop, "mains-preheat": SolarCollectorMainsPreheat}
        if route in adapters:
            model = ElectricBoiler(subsystems={"east": adapters[route](stc)}, **BASE)
            return partial(one_sunny_minute, model)
        if route == "subsystem":
            model = ElectricBoiler(subsystems={"east": stc}, **BASE)
            return partial(one_sunny_minute, model)
        return collector_runs(stc)[route]

    with pytest.raises(TypeError, match=f"holds {method} itself over what its class SolarThermalCollector defines "):
        build()()
    assert vars(stc) == before
    delattr(stc, method)
    build()()


@pytest.mark.parametrize("ends", ["succeeds", "check-fails", "run-fails", "warning-raised"])
def test_a_run_changes_neither_the_pv_array_nor_the_battery_it_was_given(ends, tmp_path):
    """The model checks, places and charges its own copies of ``pv`` and ``ess``: however the run ends, both keep
    every attribute as they were given it, NumPy numbers and the state of charge included, and the battery's state
    of charge over the run is the result column alone."""
    from enex_analysis.solar_site import BeamBelowHorizonWarning, Site
    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    pv = PhotovoltaicSystem(eta_pv=np.float32(0.2), A_pv=np.float64(5.0))
    ess = EnergyStorageSystem(SOC_init=np.float64(0.5), C_ess_max=np.float32(6.0e4))
    model = EB_PV_ESS(pv=pv, ess=ess, **BASE)
    if ends == "check-fails":
        pv.latitude = 10.0  # neither TMHP's default nor the model's site: the placement, after the number checks
    elif ends == "warning-raised":
        model.site = Site(37.57, 126.98, 9.0)  # midnight in Seoul: the beam arrives in the dark
    given = [(device, dict(vars(device))) for device in (pv, ess)]
    run = partial(
        model.analyze_dynamic,
        60,
        60,
        45.0,
        [("00:00", "24:00", 0.5)],
        [20.0],
        I_DN_schedule=[800.0],
        I_dH_schedule=[100.0],
        result_save_csv_path=tmp_path if ends == "run-fails" else None,
    )
    error = {"check-fails": ValueError, "run-fails": OSError, "warning-raised": BeamBelowHorizonWarning}.get(ends)
    with warnings.catch_warnings():
        warnings.simplefilter("error", BeamBelowHorizonWarning)
        if error is None:
            assert run()["SOC_ess [-]"].iat[-1] != 0.5
        else:
            with pytest.raises(error):
                run()
    for device, attributes in given:
        assert vars(device).keys() == attributes.keys()
        assert all(getattr(device, name) is value for name, value in attributes.items())


def test_a_pv_subclass_is_a_named_type_error():
    """EB_PV_ESS takes TMHP's own PV class: a subclass is named at construction and at the next run."""
    with pytest.raises(TypeError, match=subclass_message("pv", "PhotovoltaicSystem", "OwnPV")):
        EB_PV_ESS(pv=OwnPV(), **BASE)
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), **BASE)
    model.pv = OwnPV()
    with pytest.raises(TypeError, match=subclass_message("pv", "PhotovoltaicSystem", "OwnPV")):
        model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0])


@pytest.mark.parametrize("make", [EB_STC_tank, EB_STC_preheat], ids=["EB_STC_tank", "EB_STC_preheat"])
def test_a_collector_subclass_set_after_construction_is_named_at_the_next_run(make):
    """The collector's type is checked at every run, as its values are."""
    model = make(stc=SolarThermalCollector(), **BASE)
    model.stc = OwnCollector()
    with pytest.raises(TypeError, match=subclass_message("stc", "SolarThermalCollector", "OwnCollector")):
        model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0])


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("0.9", "x must be a real number, got '0.9' (str)"),
        (True, "x must be a real number, got True (bool)"),
        (None, "x must be a real number, got None (NoneType)"),
        (np.timedelta64(5, "ns"), "x must be a real number, got np.timedelta64(5,'ns') (timedelta64)"),
        (10**400, f"x must be a real number within the float range, got {10**400}"),
    ],
    ids=["str", "bool", "None", "timedelta64", "10**400"],
)
def test_the_shared_real_number_check_keeps_its_message_for_a_value_that_can_be_written(value, message):
    """Every caller of ``real_number`` sees ``repr`` and the type name, as before, for a value ``repr`` can write."""
    from enex_analysis.dynamic_context import real_number

    with pytest.raises(ValueError) as err:
        real_number("x", value)
    assert str(err.value) == message


#: A site at UTC+12, where a run starting 24 h off is still at midnight (Auckland's longitude).
UTC_PLUS_12 = (-36.85, 174.76, 12.0)


def utc_plus_12_run(start_time: str) -> tuple[float, float, float]:
    """Day of year, the helper's noon plane irradiance and a tank run's 12-13 h plane irradiance [W/m²] at UTC+12."""
    from enex_analysis.eb_stc_tank import EB_STC_tank
    from enex_analysis.enex_functions import calc_stc_performance
    from enex_analysis.solar_site import Site, SolarClock

    site = Site(*UTC_PLUS_12)
    clock = SolarClock.require(site, start_time, "stc")
    model = EB_STC_tank(stc=SolarThermalCollector(), **(BASE | {"site": site, "start_time": start_time}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = model.analyze_dynamic(
            13 * HOUR,
            HOUR,
            45.0,
            [("12:00", "13:00", 0.4)],
            [20.0] * 13,
            I_DN_schedule=[0.0] * 12 + [800.0],
            I_dH_schedule=[0.0] * 12 + [100.0],
        ).iloc[-1]
    helper = calc_stc_performance(
        800.0,
        100.0,
        313.0,
        293.15,
        collector=SolarThermalCollector(),
        site=site,
        start_time=start_time,
        time_s=12 * HOUR,
    )
    return clock.day_of_year, float(helper["I_sol_stc"]), float(row["I_sol_stc [W/m2]"])


@pytest.mark.parametrize("text", ["2026-03-01 00:00+12:00", "2026-02-28T12:00Z"])
def test_a_midnight_offset_at_utc_plus_12_runs_the_local_day_it_names(text):
    """Midnight +12:00 at a UTC+12 site is local March 1 (day 60), the run of the naive local date.

    The reference values are 442.44600 W/m² for the noon helper and
    444.18868 W/m² for the 12-13 h tank step on March 1, 437.51849 and
    439.24452 W/m² on March 2.
    """
    day, helper, tank = utc_plus_12_run(text)
    assert day == 60.0
    assert (round(helper, 5), round(tank, 5)) == (442.44600, 444.18868)
    assert (day, helper, tank) == utc_plus_12_run("2026-03-01")
    next_day, next_helper, next_tank = utc_plus_12_run("2026-03-02")
    assert (next_day, round(next_helper, 5), round(next_tank, 5)) == (61.0, 437.51849, 439.24452)


@pytest.mark.parametrize(
    "start_time",
    [
        "2026-06-21 03:00Z",
        "2026-06-21T00:00:00-03:00",
        datetime.datetime(2026, 6, 21, 3, tzinfo=ZoneInfo("UTC")),
        datetime.datetime(2026, 6, 21, tzinfo=ZoneInfo("America/Sao_Paulo")),
        pd.Timestamp("2026-06-21 12:00", tz="Asia/Seoul"),
        np.datetime64("2026-06-21"),
    ],
    ids=["Z", "offset", "ZoneInfo-UTC", "ZoneInfo-Sao-Paulo", "Timestamp-Seoul", "datetime64"],
)
def test_every_spelling_of_the_model_clock_gives_the_run_of_the_naive_local_time(start_time):
    """00:00 at UTC−3, written with a zone or as a ``datetime64``, runs the naive frame."""
    pd.testing.assert_frame_equal(
        one_sunny_minute(tank_loop_model(start_time)),
        one_sunny_minute(tank_loop_model("2026-06-21 00:00")),
        check_exact=True,
    )


def test_a_time_half_a_second_after_midnight_is_no_midnight():
    from enex_analysis.solar_site import local_midnight

    match = r"must be local standard midnight .*, which is 00:00:00\.5"
    with pytest.raises(ValueError, match=match):
        local_midnight("2026-06-21 03:00:00.5Z", -3.0)
    with pytest.raises(ValueError, match=match):
        tank_loop_model(pd.Timestamp("2026-06-21 00:00:00.5"))


# ------------------------------------------------- what a model refuses while it works


class Meddler:
    """A 24 W device whose ``step`` first calls ``act`` (each test's own mistake)."""

    def __init__(self) -> None:
        self.act: Callable[[], object] = lambda: None

    def step(self, ctx, ctrl, dt, T_tank_w_in_K) -> dict:
        self.act()
        return {"Q_contribution": 24.0, "E_subsystem": 24.0, "T_tank_w_in_override_K": None}

    def assemble_results(self, ctx, ctrl, step_state, T_solved_K) -> dict:
        return {}


def minute_or_snapshot(model: Any, work: str) -> object:
    """A 60 s run or a steady snapshot of ``model``."""
    if work == "run":
        return model.analyze_dynamic(60, 60, 45.0, [("00:00", "24:00", 0.5)], [20.0])
    return model.analyze_steady(45.0, 20.0, 1000.0)


@pytest.mark.parametrize("how", ["set", "delete", "run", "snapshot", "check"])
def test_a_device_cannot_change_or_rerun_the_model_it_runs_in(how):
    """A device's step that sets or deletes a setting of the running model, or runs or checks it again, is an error
    naming the model; the setting keeps its value and the model runs again afterwards."""
    device = Meddler()
    model = ElectricBoiler(subsystems={"dev": device}, **BASE)
    capacity = model.heater_capacity
    device.act = {
        "set": lambda: setattr(model, "heater_capacity", 0.0),
        "delete": lambda: delattr(model, "heater_capacity"),
        "run": lambda: minute_or_snapshot(model, "run"),
        "snapshot": lambda: minute_or_snapshot(model, "snapshot"),
        "check": model.validate_configuration,
    }[how]
    with pytest.raises(RuntimeError, match="ElectricBoiler"):
        minute_or_snapshot(model, "run")
    assert model.heater_capacity == capacity
    device.act = lambda: None
    minute_or_snapshot(model, "run")
    model.heater_capacity = 0.0  # free again


def test_a_device_may_run_another_model():
    """Only the model at work is held: a device whose step runs a model of its own is an ordinary device."""
    inner, device = ElectricBoiler(**BASE), Meddler()
    model = ElectricBoiler(subsystems={"dev": device}, **BASE)
    expected = minute_or_snapshot(model, "run")
    device.act = lambda: minute_or_snapshot(inner, "run")
    pd.testing.assert_frame_equal(minute_or_snapshot(model, "run"), expected)


def test_models_given_the_same_adapter_keep_their_own_sun():
    """Checking a second model, at another site and date, leaves the first one's run as it was."""
    from enex_analysis.solar_site import Site

    adapter, device = SolarCollectorTankLoop(SolarThermalCollector()), Meddler()
    seoul = {"site": Site(37.57, 126.98, 9.0), "start_time": "2026-06-21"}
    west = {"site": Site(37.57, 0.0, 0.0), "start_time": "2026-12-21"}
    model = ElectricBoiler(subsystems={"dev": device, "roof": adapter}, **(BASE | seoul))
    other = ElectricBoiler(subsystems={"roof": adapter}, **(BASE | west))

    def day() -> pd.DataFrame:
        beam = [0.0] * 12 + [800.0] + [0.0] * 11
        return model.analyze_dynamic(86400, 3600, 35.0, [], [20.0] * 24, I_DN_schedule=beam)

    expected = day()
    assert expected["I_sol_stc [W/m2]"].max() > 100.0
    device.act = other.validate_configuration
    pd.testing.assert_frame_equal(day(), expected)


def test_a_second_thread_cannot_use_a_model_at_work():
    """While one thread runs a model, another that runs, checks or sets it gets an error, and the run is unchanged."""
    device, errors = Meddler(), []
    model = ElectricBoiler(subsystems={"dev": device}, **BASE)
    expected = minute_or_snapshot(model, "run")

    def other() -> None:
        for call in (
            lambda: minute_or_snapshot(model, "run"),
            model.validate_configuration,
            lambda: setattr(model, "heater_capacity", 0.0),
        ):
            try:
                call()
            except RuntimeError as err:
                errors.append(str(err))

    def in_another_thread() -> None:
        thread = threading.Thread(target=other)
        thread.start()
        thread.join()

    device.act = in_another_thread
    pd.testing.assert_frame_equal(minute_or_snapshot(model, "run"), expected)
    assert len(errors) == 3 and all("another thread" in text for text in errors)


def test_a_copy_of_a_model_taken_during_its_run_is_free():
    """The copy is its own model: it can be set and run while the first one runs."""
    device, runs = Meddler(), []
    model = ElectricBoiler(subsystems={"dev": device}, **BASE)

    def use_a_copy() -> None:
        twin = copy.copy(model)
        twin.subsystems = {}
        runs.append(minute_or_snapshot(twin, "run"))

    device.act = use_a_copy
    minute_or_snapshot(model, "run")
    assert len(runs) == 1


class _Mixin:
    """A mixin with a check of its own."""

    def validate_configuration(self) -> None:
        super().validate_configuration()  # type: ignore[misc]


@pytest.mark.parametrize("how", ["override", "mixin"])
def test_a_model_class_overriding_its_check_is_refused_when_it_is_made(how):
    """A model class whose ``validate_configuration`` is not the base check, its own or a mixin's ahead of the model
    class, is refused when it is made: every check, run and snapshot runs the base check, and a model's own checks
    go in ``_validate_parameters``."""
    refused = "^Bad overrides validate_configuration, .*_validate_parameters"
    with pytest.raises(TypeError, match=refused):
        if how == "override":

            class Bad(ElectricBoiler):
                def validate_configuration(self) -> None:
                    super().validate_configuration()

        else:

            class Bad(_Mixin, ElectricBoiler):  # type: ignore[no-redef]
                pass


def test_a_battery_subclass_is_rejected_as_a_pv_subclass_is():
    """``ess`` must be TMHP's ``EnergyStorageSystem`` itself, as ``pv`` must be TMHP's ``PhotovoltaicSystem``: a
    subclass is a ``TypeError`` naming it, at construction and when it is set before a run, and the battery given is
    left as it was."""

    class Labelled(EnergyStorageSystem):
        """A battery with a label of its own."""

        label = "roof"

    refused = "^ess must be TMHP's EnergyStorageSystem itself, got an instance of its subclass Labelled; "
    with pytest.raises(TypeError, match=refused):
        EB_PV_ESS(pv=PhotovoltaicSystem(), ess=Labelled(SOC_init=0.5), **BASE)
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), **BASE)
    expected = one_sunny_minute(model)
    labelled = Labelled(SOC_init=0.5)
    model.ess = labelled
    with pytest.raises(TypeError, match=refused):
        one_sunny_minute(model)
    assert labelled.SOC_ess == 0.5
    model.ess = EnergyStorageSystem(SOC_init=0.5)
    assert same_result(one_sunny_minute(model), expected)


@pytest.mark.parametrize(
    ("name", "attr", "value"),
    [
        ("ess", "reset", 5),
        ("stc", "loop_flow", 0.0),
    ],
    ids=["value-over-a-method", "over-a-property"],
)
def test_a_device_value_under_a_name_its_class_defines_is_rejected_whatever_it_is(name, attr, value):
    """A collector, PV array or battery holding a value of its own under a name its class defines other than a
    field is rejected before any check, whatever the value (not only a callable), as the copy would hold it too.
    The device is left as it was; without the value
    it runs, and a value under a name its class does not define stays."""
    stc = SolarThermalCollector()
    if name == "stc":
        model = ElectricBoiler(subsystems={"east": stc}, **BASE)
        device: Any = stc
    else:
        model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), **BASE)
        device = getattr(model, name)
    vars(device)[attr] = value
    before = dict(vars(device))
    label, kind = ("subsystem 'east'" if name == "stc" else name), type(device).__name__
    with pytest.raises(TypeError, match=f"^{label} holds {attr} itself over what its class {kind} defines under "):
        one_sunny_minute(model)
    assert vars(device) == before
    del vars(device)[attr]
    device.label = "roof"
    one_sunny_minute(model)
    assert device.label == "roof"
