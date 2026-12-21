"""Solar collector, PV and UV lamp contracts: operating windows, step irradiance, clocks and edge cases.

Each expected value comes from an independent source: a closed form of the
device equations, TMHP's own function at the same state, or the
unrestricted run the case must equal.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import datetime
import enum
import io
import itertools
import math
import os
import pickle
import re
import struct
import sys
import textwrap
import threading
import time
import warnings
import weakref
from collections.abc import Callable
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from tank_checks import noon_sun_clock, solar_clock
from test_tank_solar_pv import BASE, DAY

from enex_analysis.dynamic_context import SolarCollectorMainsPreheat, SolarCollectorTankLoop, UVLampAdapter
from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.enex_functions import calc_stc_performance
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.solar_assisted_gas_boiler import SolarAssistedGasBoiler
from enex_analysis.tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem, SolarThermalCollector, UVLamp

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


def test_refinement_alone_closes_a_brent_end_point_beyond_the_tolerance(monkeypatch):
    """50 L, 2 h: Brent's end point leaves more than the energy tolerance; refining in temperature closes it.

    The valve rescue and the sliding share are disabled, so the run can
    succeed only through the refinement.
    """
    from enex_analysis import dynamic_context as dc

    seen = []
    refine = dc._refine_temperature

    def recording(inputs, Q_source, T_K, lo, hi, tol_e):
        state, bracket = refine(inputs, Q_source, T_K, lo, hi, tol_e)
        seen.append((abs(dc._tank_residual(T_K, inputs, Q_source).r_energy), abs(state.r_energy), tol_e, bracket))
        return state, bracket

    monkeypatch.setattr(dc, "_refine_temperature", recording)
    monkeypatch.setattr(dc, "_solve_on_valve_fraction", lambda *a, **k: None)
    monkeypatch.setattr(dc, "_solve_sliding", lambda *a, **k: pytest.fail("no jump to slide on"))
    row = ramp_tank(0.05).analyze_dynamic(7200, 7200, 38.0, [], [20.0], I_dH_schedule=[RAMP_I_DH]).iloc[0]
    brent, refined, tol, bracket = seen[-1]
    assert brent > tol >= refined and bracket is None
    assert row["T_tank_w [°C]"] + 273.15 == pytest.approx(ramp_end_K(0.05, 7200.0), abs=1e-9)


def ramp_balance_J(V: float, dt: float, T_K: float, area: float, T_start_C: float = 38.0) -> float:
    """Energy residual [J] ``ρcV (T − T_start) − dt Q(T)`` of the separately written ramp balance."""
    from tank_checks import RHO_C

    residual: float = RHO_C * V * (T_K - T_start_C - 273.15) - dt * ramp_heat(T_K, area)
    return residual


def test_a_ramp_too_steep_for_float64_names_the_adjacent_temperatures():
    """128 m² on 2 L over one day: the balance changes by more than the tolerance across one float64 step.

    The separately written ramp balance gives ``dt·|dQ/dT|·ulp(T)`` above
    twice the tolerance ``1e-9 C T_start + 1e-6`` there, so no float64
    temperature closes it.  The run stops with the two adjacent
    temperatures and their residuals, which are that balance's residuals
    at those temperatures (opposite signs, both beyond the tolerance).
    """
    import math
    import re

    from tank_checks import RHO_C

    V, area, dt = 0.002, 128.0, 86400.0
    tol = 1e-9 * RHO_C * V * (38.0 + 273.15) + 1e-6
    root_K = ramp_end_K(V, dt, area)
    slope = (ramp_heat(root_K + 1e-10, area) - ramp_heat(root_K - 1e-10, area)) / 2e-10
    assert dt * abs(slope) * math.ulp(root_K) > 2.0 * tol
    with pytest.raises(RuntimeError, match="cannot be resolved finer than one float64 temperature step") as err:
        ramp_tank(V, area).analyze_dynamic(dt, dt, 38.0, [], [20.0], I_dH_schedule=[RAMP_I_DH])
    found = re.search(
        r"changes from (\S+) J at T = (\S+) K to (\S+) J at the adjacent float64 temperature (\S+) K", str(err.value)
    )
    assert found is not None and "tank energy residual" in str(err.value)
    r_lo, T_lo, r_hi, T_hi = (float(x) for x in found.groups())
    assert T_hi == np.nextafter(T_lo, np.inf)
    assert r_lo < -tol and r_hi > tol
    assert r_lo == pytest.approx(ramp_balance_J(V, dt, T_lo, area), rel=2e-3)
    assert r_hi == pytest.approx(ramp_balance_J(V, dt, T_hi, area), rel=2e-3)
    assert "no float64 temperature within 16 steps outward from either end meets the tolerance" in str(err.value)
    below, above = T_lo, T_hi
    for _ in range(16):  # the separately written balance grows outward: no scanned neighbour closes it
        below, above = np.nextafter(below, -np.inf), np.nextafter(above, np.inf)
        assert ramp_balance_J(V, dt, below, area) < -tol and ramp_balance_J(V, dt, above, area) > tol


def boiling_tank():
    """2 L insulated tank under 132 m² at 800 W/m² diffuse, 98 °C storage and 100 °C boiling limits."""
    from enex_analysis.eb_stc_tank import EB_STC_tank

    stc = SolarThermalCollector(
        A_stc=132.0, stc_tilt=0, sky_model="isotropic", K_d_stc=1.0, T_stc_tank_max=98.0, T_stc_boil=100.0
    )
    return EB_STC_tank(stc=stc, **(BASE | {"heater_capacity": 0.0, "UA_tank": 0.0, "V_tank_full": 0.002}))


def boiling_balance_J(model, T_K: float, dt: float = 86400.0, T_start_C: float = 96.0) -> float:
    """``ρcV (T − T_start) − dt f (gain + E_pump)`` with TMHP's collector and the boiling share on its post-pump outlet."""
    from tank_checks import RHO_C

    from enex_analysis.solar_site import SolarClock

    placed = SolarClock.require(model.site, model.start_time, "test").place(model.stc, "collector")
    plane = placed.plane_irradiance(0.0, RAMP_I_DH, 0.0, dt)
    perf = placed.calc_performance(0.0, RAMP_I_DH, T_K, 293.15, plane=plane)
    out_C = perf["T_stc_pump_w_out_K"] - 273.15
    share = min(1.0, max(0.0, 1.0 - (out_C - 100.0) / 0.05), max(0.0, 1.0 - (T_K - 273.15 - 98.0) / 0.05))
    heat = share * (perf["Q_stc_w_out"] - perf["Q_stc_w_in"] + float(placed.E_stc_pump))
    residual: float = RHO_C * 0.002 * (T_K - T_start_C - 273.15) - dt * heat
    return residual


def test_a_ramp_whose_closed_bracket_misses_the_tolerance_ends_at_an_in_tolerance_neighbour(monkeypatch):
    """132 m² on 2 L, one day on the boiling ramp: bisection closes on two temperatures that both miss the tolerance.

    Rounding of the post-pump outlet makes the computed balance step by
    more than the tolerance across one ulp although its derivative ratio
    is below 1.  A float64 neighbour just outside the bracket meets it; the
    run ends there.  The separately written balance (TMHP's collector, the
    boiling share on its post-pump outlet) misses the tolerance at both
    bracket ends and meets it at the returned temperature.
    """
    from tank_checks import RHO_C

    from enex_analysis import dynamic_context as dc

    tol = 1e-9 * RHO_C * 0.002 * (96.0 + 273.15) + 1e-6
    seen = []
    scan = dc._in_tolerance_neighbour

    def recording(inputs, Q_source, bracket_K, *args):
        state = scan(inputs, Q_source, bracket_K, *args)
        seen.append((bracket_K, state))
        return state

    monkeypatch.setattr(dc, "_in_tolerance_neighbour", recording)
    model = boiling_tank()
    row = model.analyze_dynamic(86400, 86400, 96.0, [], [20.0], I_dH_schedule=[RAMP_I_DH]).iloc[0]
    assert len(seen) == 1
    (lo_K, hi_K), state = seen[0]
    assert state is not None and hi_K == np.nextafter(lo_K, np.inf)
    end_K = state.T_end_K
    steps = [np.nextafter(lo_K, -np.inf), np.nextafter(hi_K, np.inf)]
    for _ in range(15):
        steps += [np.nextafter(steps[-2], -np.inf), np.nextafter(steps[-1], np.inf)]
    assert end_K in steps
    assert abs(boiling_balance_J(model, lo_K)) > tol and abs(boiling_balance_J(model, hi_K)) > tol
    assert abs(boiling_balance_J(model, end_K)) <= tol
    assert row["r_energy_tank [J]"] == state.r_energy
    assert row["r_energy_tank [J]"] == pytest.approx(boiling_balance_J(model, end_K), abs=1e-6)


def test_a_steep_ramp_within_float64_resolution_solves():
    """32 m² on 2 L over 6 h: ``dt·|dQ/dT|·ulp(T)`` is below the tolerance, and the step ends at the root."""
    V, area, dt = 0.002, 32.0, 21600.0
    row = ramp_tank(V, area).analyze_dynamic(dt, dt, 38.0, [], [20.0], I_dH_schedule=[RAMP_I_DH]).iloc[0]
    end_K = row["T_tank_w [°C]"] + 273.15
    assert end_K == pytest.approx(ramp_end_K(V, dt, area), abs=1e-9)
    assert row["stc_duty [-]"] == pytest.approx(1.0 - (end_K - 273.15 - RAMP_CAP_C) / 0.05, abs=1e-12)


@pytest.mark.parametrize("offset_K", [9e-8, 1.1e-7, 1.27e-7], ids=["90nK", "110nK", "127nK"])
def test_refinement_looks_for_the_sign_change_no_farther_than_its_reach(monkeypatch, offset_K):
    """A converged Brent end point ``offset_K`` above the root: refined within 100 nK, reported beyond it.

    The root is the separately written ramp balance's (20 L, 8 m², 1 h).
    Doubling from 1 nK would probe 128 nK after 64 nK; the search stops at
    :data:`REFINE_REACH_K`, so a sign change 110 or 127 nK away is not
    reached and the run reports the end point's residual.
    """
    from types import SimpleNamespace

    from enex_analysis import dynamic_context as dc

    root_K = ramp_end_K(0.02, 3600.0)
    monkeypatch.setattr(dc, "brentq", lambda *a, **k: (root_K + offset_K, SimpleNamespace(converged=True)))
    model = ramp_tank(0.02)
    run = lambda: model.analyze_dynamic(3600, 3600, 38.0, [], [20.0], I_dH_schedule=[RAMP_I_DH]).iloc[0]  # noqa: E731
    assert dc.REFINE_REACH_K == 1e-7
    if offset_K < dc.REFINE_REACH_K:
        assert run()["T_tank_w [°C]"] + 273.15 == pytest.approx(root_K, abs=1e-9)
    else:
        with pytest.raises(RuntimeError, match="tank energy residual") as err:
            run()
        assert "float64" not in str(err.value)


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
    assert str(helper.value) == str(model.value)


@pytest.mark.parametrize("active", [True, False], ids=["active", "idle"])
def test_the_collector_helper_reports_the_outdoor_temperature_as_stagnation_in_the_dark(active):
    """No irradiance, a quadratic-only loss law: the idle absorber is at T0 (the loss law's only root).

    TMHP's stagnation formula divides 0/0 there; the helper answers T0 like
    the models' adapters, finite and without a numerical warning.
    """
    import warnings

    from tank_checks import solar_clock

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


@pytest.mark.parametrize(
    "start_time",
    [0, 1.5, True, np.int64(12345678), np.float64(0.0), np.bool_(False), np.uint8(3)],
    ids=lambda v: type(v).__name__,
)
def test_a_number_is_no_start_time(start_time):
    """pandas reads a number as nanoseconds after 1970; Python and NumPy numbers are rejected alike."""
    from enex_analysis.solar_site import local_midnight

    with pytest.raises(ValueError, match="start_time must be a calendar time"):
        local_midnight(start_time, 9.0)


@pytest.mark.parametrize(
    "start_time",
    ["2026-06-21", np.datetime64("2026-06-21T00:00"), pd.Timestamp("2026-06-21")],
    ids=["text", "datetime64", "timestamp"],
)
def test_date_time_types_are_start_times(start_time):
    from enex_analysis.solar_site import local_midnight

    expected = pd.Timestamp("2026-06-21")
    assert local_midnight(start_time, 9.0) == expected
    assert local_midnight(datetime.date(2026, 6, 21), 9.0) == expected
    assert local_midnight(datetime.datetime(2026, 6, 21), 9.0) == expected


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
    _, bracket = dc._refine_temperature(inputs, 0.0, switch_K, 280.0, 400.0, tol)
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


# ------------------------------------------------- direct collector adapter calls

#: A piece at noon in Seoul on the June solstice (seconds after local standard midnight).
NOON_CTX = dict(current_time_s=43210.0, dt_s=600.0, T_tank_w_K=313.3, T0_K=293.15, I_DN=800.0, I_dH=100.0)


def adapter_call(kind: str, ctx_over: dict, T_mains: float = 288.3, flow: float = 4e-5) -> tuple:
    """``(plane irradiance, in line, heat)`` of a direct ``step`` call on a fresh adapter of ``kind``.

    The heat is the tank loop's heat into a 313.3 K tank, or the preheat
    inlet at a 5e-5 m³/s makeup flow; ``None`` when the collector is idle.
    """
    from enex_analysis.dynamic_context import (
        ControlState,
        SolarCollectorMainsPreheat,
        SolarCollectorTankLoop,
        StepContext,
    )
    from enex_analysis.solar_site import Site, SolarClock

    cls = SolarCollectorTankLoop if kind == "tank_circuit" else SolarCollectorMainsPreheat
    adapter = cls(SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0))
    adapter.bind_clock(SolarClock.require(Site(37.57, 126.98, 9.0), "2026-06-21", "test"))
    fields = NOON_CTX | ctx_over
    ctx = StepContext(
        0,
        fields.pop("current_time_s"),
        12.0,
        12.0,
        20.0,
        fields.pop("T0_K"),
        {},
        fields.pop("T_tank_w_K"),
        1.0,
        4e-5,
        **fields,
    )
    ctrl = ControlState(False, 0.0, None, dV_tank_w_in_start=flow)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        state = adapter.step(ctx, ctrl, 600.0, T_mains)
        heat = None
        if state["stc_active"]:
            heat = (
                state["Q_contribution"](313.3, 0.0)
                if kind == "tank_circuit"
                else state["T_tank_w_in_override_K"](313.3, 5e-5)
            )
    return float(state["plane"]["total"]), bool(state["stc_active"]), heat


ADAPTER_INPUTS = [
    ("dt_s", 600.0),
    ("dt_s", 7200.0),
    ("step_dt_s", 600.0),
    ("step_dt_s", 7200.0),
    ("current_time_s", 43210.0),
    ("step_time_s", 43210.0),
    ("T_tank_w_K", 313.3),
    ("T_mains", 288.3),
    ("flow", 4e-5),
]


@pytest.mark.parametrize("cast", [np.float16, np.float32], ids=lambda t: t.__name__)
@pytest.mark.parametrize(("name", "value"), ADAPTER_INPUTS, ids=[f"{n}={v:g}" for n, v in ADAPTER_INPUTS])
@pytest.mark.parametrize("kind", ["tank_circuit", "mains_preheat"])
def test_a_numpy_scalar_on_a_direct_adapter_call_gives_the_result_of_its_python_float(kind, name, value, cast):
    """Context, mains and start-of-piece flow values are used as their exact ``float(x)`` by both adapters.

    Before the adapters read these through checked Python floats, a float16
    interval width dropped the noon plane irradiance to 92.766 W/m² (858.209
    with a Python float) and a 7,200 s one raised a NaN conversion; a float16
    tank temperature switched the loop off and a float16 makeup flow gave the
    preheat balance an infinite heat flow.  ``step_dt_s`` is set with its
    ``step_time_s``, the interval the irradiance describes.  Independent of
    the conversion, the noon plane under an 800 W/m² beam exceeds 700 W/m²
    and both placements are in line there.
    """

    def call(x: float) -> tuple:
        if name in ("T_mains", "flow"):
            return adapter_call(kind, {}, **{name: x})
        over = {name: x}
        if name.startswith("step_"):
            over = {"step_time_s": NOON_CTX["current_time_s"], "step_dt_s": NOON_CTX["dt_s"]} | over
        return adapter_call(kind, over)

    x = cast(value)
    given, exact = call(x), call(float(x))
    assert given == exact
    plane, active, heat = given
    assert plane > 700.0 and active and heat is not None


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"dt_s": 0.0}, "StepContext.dt_s must be finite and positive"),
        ({"dt_s": float("nan")}, "StepContext.dt_s must be finite and positive"),
        ({"step_time_s": 43200.0, "step_dt_s": -600.0}, "StepContext.step_dt_s must be finite and positive"),
        ({"current_time_s": float("inf")}, "StepContext.current_time_s must be finite"),
        ({"T_tank_w_K": float("nan")}, "StepContext.T_tank_w_K must be"),
        ({"T0_K": np.timedelta64(293, "s")}, "StepContext.T0_K must be a real number"),
        ({"I_DN": -1.0}, r"StepContext.I_DN must be >= 0 W/m2"),
    ],
    ids=["dt-zero", "dt-nan", "step-dt-negative", "time-inf", "tank-nan", "ambient-timedelta", "beam-negative"],
)
@pytest.mark.parametrize("kind", ["tank_circuit", "mains_preheat"])
def test_an_invalid_context_number_on_a_direct_adapter_call_is_a_named_value_error(kind, over, match):
    """Each context number a collector adapter reads is checked, and the message names it."""
    with pytest.raises(ValueError, match=match):
        adapter_call(kind, over)


@pytest.mark.parametrize(
    ("T_mains", "flow", "match"),
    [
        (float("nan"), 4e-5, "T_tank_w_in_K must be"),
        (288.3, float("inf"), "ControlState.dV_tank_w_in_start must be finite"),
        (288.3, -4e-5, r"ControlState.dV_tank_w_in_start must be >= 0 m3/s"),
    ],
    ids=["mains-nan", "flow-inf", "flow-negative"],
)
def test_an_invalid_mains_temperature_or_start_flow_on_a_direct_preheat_call_is_a_named_value_error(
    T_mains, flow, match
):
    """The preheat adapter checks the mains temperature and the start-of-piece makeup flow it reads."""
    with pytest.raises(ValueError, match=match):
        adapter_call("mains_preheat", {}, T_mains=T_mains, flow=flow)


# ------------------------------------------------- values the solver passes to the collector adapters


def noon_step(kind: str) -> tuple:
    """``(adapter, ctx, ctrl, step state)`` of a fresh adapter of ``kind`` in line at noon (Python-float context)."""
    from enex_analysis.dynamic_context import (
        ControlState,
        SolarCollectorMainsPreheat,
        SolarCollectorTankLoop,
        StepContext,
    )
    from enex_analysis.solar_site import Site, SolarClock

    cls = SolarCollectorTankLoop if kind == "tank_circuit" else SolarCollectorMainsPreheat
    adapter = cls(SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0))
    adapter.bind_clock(SolarClock.require(Site(37.57, 126.98, 9.0), "2026-06-21", "test"))
    ctx = StepContext(0, 43200.0, 12.0, 12.0, 20.0, 293.15, {}, 313.0, 1.0, 4e-5, I_DN=800.0, I_dH=100.0, dt_s=600.0)
    ctrl = ControlState(False, 0.0, None, dV_tank_w_in_start=4e-5)
    state = adapter.step(ctx, ctrl, 600.0, 288.3)
    assert state["stc_active"]
    return adapter, ctx, ctrl, state


def same_row(a: dict, b: dict) -> bool:
    """Equal keys and values, a NaN equal to a NaN."""
    return a.keys() == b.keys() and all(
        x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
        for x, y in ((a[k], b[k]) for k in a)
    )


CASTS = [np.float16, np.float32]


@pytest.mark.parametrize("cast", CASTS, ids=lambda t: t.__name__)
@pytest.mark.parametrize("term", ["Q_contribution", "E_subsystem", "slide"])
def test_a_numpy_trial_temperature_in_a_tank_loop_callable_gives_the_result_of_its_python_float(term, cast):
    """The solver's trial tank temperature is used as its exact ``float(x)``.

    A float16 313 K stopped the loop's heat and pump (0 W instead of about
    1,178 W and the 50 W pump) and made ``slide`` report a negative heat.
    Independent of the conversion, the loop at noon delivers more than 500 W
    into a 313.25 K tank.
    """
    x = cast(313.3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        given = noon_step("tank_circuit")[3][term](x, 0.0)
        exact = noon_step("tank_circuit")[3][term](float(x), 0.0)
    assert given == exact
    heat = exact[0] if term == "slide" else exact
    assert heat > (500.0 if term != "E_subsystem" else 0.0)


def tank_loop_row(T_solved_K: Any, share: Any = None) -> tuple[dict, dict]:
    """``(columns, committed controller state)`` of tank-loop ``assemble_results`` on a fresh adapter."""
    adapter, ctx, ctrl, state = noon_step("tank_circuit")
    if share is not None:
        state = {**state, "slide_share": share}
    row = adapter.assemble_results(ctx, ctrl, state, T_solved_K)
    return row, dict(adapter._controller)


@pytest.mark.parametrize("cast", CASTS, ids=lambda t: t.__name__)
@pytest.mark.parametrize(("T_solved_K", "share"), [(313.3, None), (313.0, 0.7866)], ids=["solved-T", "slide-share"])
def test_numpy_solved_temperature_and_slide_share_in_tank_loop_results_give_those_of_their_python_floats(
    T_solved_K, share, cast
):
    """``assemble_results`` gives the columns and the pump latch of the exact ``float(x)``.

    A float16 313 K solved temperature gave duty 0, a NaN outlet and a
    cleared pump latch; a float16 share was multiplied in float16.  The
    reference runs the whole piece (duty 1, pump latched) or the share.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if share is None:
            x = cast(T_solved_K)
            (row, latch), (ref, ref_latch) = tank_loop_row(x), tank_loop_row(float(x))
        else:
            x = cast(share)
            (row, latch), (ref, ref_latch) = tank_loop_row(T_solved_K, x), tank_loop_row(T_solved_K, float(x))
    assert same_row(row, ref) and latch == ref_latch
    if share is None:
        assert ref["stc_duty [-]"] == 1.0 and ref_latch["pump_on"]
    else:
        assert 0.0 < ref["stc_duty [-]"] == pytest.approx(float(x), rel=1e-12) and not ref_latch["pump_on"]


@pytest.mark.parametrize("cast", CASTS, ids=lambda t: t.__name__)
@pytest.mark.parametrize("flow", [4e-5, 0.0], ids=["4e-5", "zero"])
def test_a_numpy_makeup_flow_in_the_preheat_inlet_gives_the_result_of_its_python_float(flow, cast):
    """The preheat inlet uses the makeup flow as its exact ``float(x)``; a zero flow returns the mains.

    A float16 4e-5 m³/s overflowed the balance and raised on an infinite
    inlet heat flow.  Independent of the conversion, a positive flow at noon
    returns water warmer than the 288.3 K mains.
    """
    x = cast(flow)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        given = noon_step("mains_preheat")[3]["T_tank_w_in_override_K"](313.0, x)
        exact = noon_step("mains_preheat")[3]["T_tank_w_in_override_K"](313.0, float(x))
    assert given == exact
    assert exact > 288.3 if flow else exact == 288.3


@pytest.mark.parametrize("cast", CASTS, ids=lambda t: t.__name__)
def test_a_numpy_solved_makeup_flow_in_preheat_results_gives_the_columns_of_its_python_float(cast):
    """Preheat ``assemble_results`` reads the solved makeup flow as its exact ``float(x)``."""

    def row(flow: Any) -> dict:
        adapter, ctx, ctrl, state = noon_step("mains_preheat")
        columns: dict = adapter.assemble_results(ctx, ctrl, {**state, "solved": {"dV_tank_w_in": flow}}, 313.0)
        return columns

    x = cast(4e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        given, exact = row(x), row(float(x))
    assert same_row(given, exact) and exact["stc_duty [-]"] > 0.0


BAD_TEMPERATURES = [float("nan"), float("inf"), 0.0, -1.0]


@pytest.mark.parametrize("T", BAD_TEMPERATURES, ids=["nan", "inf", "zero", "negative"])
@pytest.mark.parametrize("term", ["Q_contribution", "E_subsystem", "slide"])
def test_an_invalid_trial_temperature_in_a_tank_loop_callable_is_a_named_value_error(term, T):
    """A trial tank temperature that is not finite and above 0 K names ``T_tank_K``."""
    callable_ = noon_step("tank_circuit")[3][term]
    with pytest.raises(ValueError, match="T_tank_K must be finite and above 0 K"):
        callable_(T, 0.0)


@pytest.mark.parametrize("T", BAD_TEMPERATURES, ids=["nan", "inf", "zero", "negative"])
def test_an_invalid_solved_temperature_in_tank_loop_results_is_a_named_value_error(T):
    """A solved tank temperature that is not finite and above 0 K names ``T_solved_K``."""
    with pytest.raises(ValueError, match="T_solved_K must be finite and above 0 K"):
        tank_loop_row(T)


@pytest.mark.parametrize(
    ("share", "match"),
    [
        (float("nan"), "must be finite"),
        (float("inf"), "must be finite"),
        (-0.1, r"must be within \[0, 1\]"),
        (1.5, r"must be within \[0, 1\]"),
    ],
    ids=["nan", "inf", "negative", "above-one"],
)
def test_an_invalid_slide_share_in_tank_loop_results_is_a_named_value_error(share, match):
    """A slide share outside the finite closed interval [0, 1] names ``step_state['slide_share']``."""
    with pytest.raises(ValueError, match=r"step_state\['slide_share'\] " + match):
        tank_loop_row(313.0, share)


BAD_FLOWS = [(float("nan"), "must be finite"), (float("inf"), "must be finite"), (-1e-5, "must be >= 0 m3/s")]


@pytest.mark.parametrize(("flow", "match"), BAD_FLOWS, ids=["nan", "inf", "negative"])
def test_an_invalid_makeup_flow_in_the_preheat_inlet_is_a_named_value_error(flow, match):
    """A makeup flow that is not finite and non-negative names ``dV_in``."""
    inlet = noon_step("mains_preheat")[3]["T_tank_w_in_override_K"]
    with pytest.raises(ValueError, match="dV_in " + match):
        inlet(313.0, flow)


@pytest.mark.parametrize(("flow", "match"), BAD_FLOWS, ids=["nan", "inf", "negative"])
def test_an_invalid_solved_makeup_flow_in_preheat_results_is_a_named_value_error(flow, match):
    """A solved makeup flow that is not finite and non-negative names its ``step_state`` entry."""
    adapter, ctx, ctrl, state = noon_step("mains_preheat")
    with pytest.raises(ValueError, match=r"step_state\['solved'\]\['dV_tank_w_in'\] " + match):
        adapter.assemble_results(ctx, ctrl, {**state, "solved": {"dV_tank_w_in": flow}}, 313.0)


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
        with pytest.raises(ValueError, match=r"collector start_time must be a calendar time \(e\.g\."):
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

#: ``2026-06-21`` in NumPy units with a multiplier, which pandas rejects; ``2D``
#: counts even days from 1970, so it holds the day before (2026-06-21 is an odd count).
DATETIME64_UNITS = ["5m", "15m", "30m", "60m", "2D", "12h", "24h", "3600s", "1000ms", "1000000us", "1000000ns"]

#: Units without a multiplier that hold ``2026-06-21`` exactly: TMHP reads a device's own ``start_time``
#: with pandas when the device is built, so a device can carry its own clock only in such a unit.
PLAIN_DATETIME64_UNITS = ["D", "h", "m", "s", "ms", "us", "ns"]


def iso_of(value: np.datetime64) -> str:
    """The instant a ``datetime64`` holds, written by NumPy itself in whole seconds."""
    return str(np.datetime_as_string(value, unit="s"))


def solar_model(kind: str, start_time: Any, device_start_time: Any = None) -> Any:
    """A collector or PV model on the noon-sun site starting at ``start_time``; the device carries its own clock."""
    from enex_analysis.eb_pv_ess import EB_PV_ESS
    from enex_analysis.eb_stc_preheat import EB_STC_preheat
    from enex_analysis.eb_stc_tank import EB_STC_tank
    from enex_analysis.tmhp.subsystems import PhotovoltaicSystem

    clock = BASE | {"start_time": start_time}
    if kind == "EB_PV_ESS":
        return EB_PV_ESS(pv=PhotovoltaicSystem(start_time=device_start_time), **clock)
    stc = SolarThermalCollector(start_time=device_start_time)
    return (EB_STC_tank if kind == "EB_STC_tank" else EB_STC_preheat)(stc=stc, **clock)


def one_sunny_minute(model: Any) -> pd.DataFrame:
    """One 60 s step with a draw, 800 W/m² direct-normal and 100 W/m² diffuse; the whole frame."""
    return model.analyze_dynamic(
        60, 60, 45.0, [("00:00", "24:00", 0.5)], [20.0], I_DN_schedule=[800.0], I_dH_schedule=[100.0]
    )


@pytest.mark.parametrize("unit", DATETIME64_UNITS)
def test_a_datetime64_start_time_of_any_unit_is_read_as_the_instant_numpy_writes_for_it(unit):
    """``calendar_time``, the day of year and the clock's Timestamp are those of NumPy's ISO string.

    pandas rejects a unit with a multiplier; the model's ``start_time`` reads
    it exactly.
    """
    from enex_analysis.solar_site import SolarClock, calendar_time

    value = np.datetime64("2026-06-21", unit)
    iso = iso_of(value)
    assert iso[:10] == ("2026-06-20" if unit == "2D" else "2026-06-21")
    expected = pd.Timestamp(iso)
    read = calendar_time(value, "start_time")
    assert type(read) is pd.Timestamp and read == expected
    clock = SolarClock.require(BASE["site"], value, "test")
    assert clock.midnight == expected and clock.start_time is value
    assert clock.day_of_year == datetime.date.fromisoformat(iso[:10]).timetuple().tm_yday
    assert clock.day_of_year == (171 if unit == "2D" else 172)


@pytest.mark.parametrize("unit", DATETIME64_UNITS)
@pytest.mark.parametrize("kind", ["EB_STC_tank", "EB_STC_preheat", "EB_PV_ESS"])
def test_a_model_started_at_a_datetime64_gives_the_frame_of_its_iso_string(kind, unit, monkeypatch):
    """The model clock given as ``datetime64`` and as NumPy's ISO string of it run the same frame, bit for bit.

    The device is left at TMHP's default clock, and every plane irradiance
    TMHP evaluates reads the ``pandas.Timestamp`` of NumPy's ISO string from
    the placed copy: pandas would reject the ``datetime64`` itself.
    """
    from enex_analysis.tmhp.subsystems import PhotovoltaicSystem

    value = np.datetime64("2026-06-21", unit)
    expected = pd.Timestamp(iso_of(value))
    device_class = PhotovoltaicSystem if kind == "EB_PV_ESS" else SolarThermalCollector
    plane_irradiance = device_class.plane_irradiance
    read: list[object] = []

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        read.append(self.start_time)
        return plane_irradiance(self, *args, **kwargs)

    model = solar_model(kind, value)
    with monkeypatch.context() as patch, warnings.catch_warnings():
        patch.setattr(device_class, "plane_irradiance", spy)
        warnings.simplefilter("error")
        frame = one_sunny_minute(model)
    assert read and all(type(clock) is pd.Timestamp and clock == expected for clock in read)
    assert (model.pv if kind == "EB_PV_ESS" else model.stc).start_time is None
    pd.testing.assert_frame_equal(frame, one_sunny_minute(solar_model(kind, iso_of(value))), check_exact=True)


@pytest.mark.parametrize("unit", DATETIME64_UNITS)
def test_calc_stc_performance_at_a_datetime64_gives_the_result_of_its_iso_string(unit):
    """The helper reads its ``start_time`` exactly as the models do."""
    from enex_analysis.enex_functions import calc_stc_performance

    value = np.datetime64("2026-06-21", unit)

    def run(start_time: Any) -> dict:
        result: dict = calc_stc_performance(
            800.0,
            100.0,
            313.0,
            293.15,
            collector=SolarThermalCollector(),
            time_s=0.0,
            site=BASE["site"],
            start_time=start_time,
        )
        return result

    assert same_row(run(value), run(iso_of(value)))


@pytest.mark.parametrize("unit", PLAIN_DATETIME64_UNITS)
@pytest.mark.parametrize("kind", ["EB_STC_tank", "EB_STC_preheat", "EB_PV_ESS"])
def test_a_device_whose_own_start_time_is_a_datetime64_agrees_with_the_iso_model_clock(kind, unit):
    """A device clock in a NumPy unit is the model's ISO clock: the run equals the one with the ISO string on both."""
    value = np.datetime64("2026-06-21", unit)
    iso = iso_of(value)
    model = solar_model(kind, iso, value)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = one_sunny_minute(model)
    pd.testing.assert_frame_equal(frame, one_sunny_minute(solar_model(kind, iso, iso)), check_exact=True)
    device = model.pv if kind == "EB_PV_ESS" else model.stc
    assert device.start_time is value


@pytest.mark.parametrize("unit", PLAIN_DATETIME64_UNITS + DATETIME64_UNITS)
@pytest.mark.parametrize("kind", ["collector", "pv"])
def test_a_placed_device_carries_the_local_midnight_of_the_model_clock(kind, unit):
    """The copies a model checks and places hold a ``pandas.Timestamp``, never the ``datetime64`` as given.

    TMHP converts ``start_time`` with ``pandas.Timestamp`` at every plane
    irradiance, and pandas rejects a multiplied unit.  A device carries its
    own clock in a plain unit only (TMHP reads it when the device is built);
    a multiplied unit is the model's clock, the device left at TMHP's
    default.
    """
    from enex_analysis.dynamic_context import adapt_subsystem
    from enex_analysis.solar_site import SolarClock
    from enex_analysis.tmhp.subsystems import PhotovoltaicSystem

    value = np.datetime64("2026-06-21", unit)
    own = value if unit in PLAIN_DATETIME64_UNITS else None
    expected = pd.Timestamp(iso_of(value))
    clock = SolarClock.require(BASE["site"], value, "test")
    if kind == "pv":
        device = PhotovoltaicSystem(start_time=own)
        placed = clock.place(device, "pv")
    else:
        device = SolarThermalCollector(start_time=own)
        adapter = adapt_subsystem(device)
        adapter.check_ratings()
        if own is not None:
            assert type(adapter.checked.start_time) is pd.Timestamp and adapter.checked.start_time == expected
        adapter.bind_clock(clock)
        placed = adapter.placed
    assert type(placed.start_time) is pd.Timestamp and placed.start_time == expected
    assert device.start_time is own


def test_a_picosecond_datetime64_at_midnight_is_accepted_and_one_picosecond_after_is_finer_than_the_clock():
    """Picoseconds hold about ±106 days around 1970, so the cases sit on 1970-01-02."""
    from enex_analysis.solar_site import local_midnight

    midnight = np.datetime64("1970-01-02T00:00:00.000000000000")
    assert np.datetime_data(midnight.dtype)[0] == "ps"
    assert local_midnight(midnight, 9.0) == pd.Timestamp("1970-01-02")
    with pytest.raises(ValueError, match=r"is finer than one nanosecond, the clock's resolution"):
        local_midnight(midnight + np.timedelta64(1, "ps"), 9.0)


#: Multiplied units below a nanosecond whose tick is exactly one nanosecond.
NANOSECOND_TICKS = ["1000ps", "1000000fs", "1000000000as"]


@pytest.mark.parametrize("unit", NANOSECOND_TICKS)
def test_a_nanosecond_tick_below_a_nanosecond_holds_a_2026_midnight_exactly(unit):
    """2026-06-21 in a tick of 1 ns written in ps, fs or as is that midnight, for the helper, the clock and a model.

    NumPy stores the nanosecond count itself and casts it back to
    nanoseconds exactly; only its own conversion through the bare unit
    overflows, so the model reads the count times the multiplier.
    """
    from enex_analysis.enex_functions import calc_stc_performance
    from enex_analysis.solar_site import SolarClock, calendar_time, local_midnight

    ns = np.datetime64("2026-06-21", "ns")
    value = ns.astype(f"datetime64[{unit}]")
    assert int(value.astype(np.int64)) == int(ns.astype(np.int64)) == 1_782_000_000_000_000_000
    assert value.astype("datetime64[ns]") == ns
    midnight = pd.Timestamp(year=2026, month=6, day=21)
    assert calendar_time(value) == midnight
    assert local_midnight(value, 9.0) == midnight
    assert SolarClock.require(BASE["site"], value, "test").midnight == midnight

    def helper(start_time: Any) -> dict:
        result: dict = calc_stc_performance(
            800.0,
            100.0,
            313.0,
            293.15,
            collector=SolarThermalCollector(),
            time_s=0.0,
            site=BASE["site"],
            start_time=start_time,
        )
        return result

    assert same_row(helper(value), helper(ns))
    pd.testing.assert_frame_equal(
        one_sunny_minute(solar_model("EB_STC_tank", value)),
        one_sunny_minute(solar_model("EB_STC_tank", "2026-06-21")),
        check_exact=True,
    )


@pytest.mark.parametrize("unit", ["1000fs", "1000000as"])
def test_a_picosecond_tick_written_in_fs_or_as_is_read_exactly(unit):
    """A 1 ps tick written in fs or as holds 1970-01-02 midnight exactly; one tick after is finer than the clock."""
    from enex_analysis.solar_site import local_midnight

    value = np.datetime64("1970-01-02", "ns").astype(f"datetime64[{unit}]")
    assert int(value.astype(np.int64)) == 86_400 * 10**12
    assert local_midnight(value, 9.0) == pd.Timestamp(year=1970, month=1, day=2)
    after = np.datetime64(86_400 * 10**12 + 1, unit)
    with pytest.raises(ValueError) as err:
        local_midnight(after, 9.0)
    assert str(err.value) == (
        f"start_time = np.datetime64({86_400 * 10**12 + 1}, '{unit}') is finer than one nanosecond, "
        "the clock's resolution"
    )


#: The reason for a value with nanoseconds that pandas cannot hold at nanosecond resolution, and its addition for a
#: string with a nonzero offset.
NANOSECOND_RANGE = (
    "gives nanoseconds, and pandas cannot hold it at nanosecond resolution, which reaches only from "
    "1677-09-21 00:12:43.145224193 to 2262-04-11 23:47:16.854775807 (a coarser resolution, which reaches further, "
    "would drop them)"
)
OFFSET_NEAR_RANGE = (
    "; with an offset, pandas may also refuse a time written past those ends whose UTC instant is within"
)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (
            np.int64(2**62).astype("datetime64[2D]"),
            "start_time = np.datetime64(4611686018427387904, '2D') lies outside the range pandas.Timestamp holds, "
            "even in seconds",
        ),
        (
            np.int64(2**62).astype("datetime64[4000ps]"),
            f"start_time = np.datetime64(4611686018427387904, '4000ps') {NANOSECOND_RANGE}",
        ),
    ],
    ids=["2D", "4000ps"],
)
def test_a_multiplied_datetime64_out_of_range_is_named_from_its_stored_count(value, message):
    """The message shows the stored count and unit: NumPy's own repr of such a value overflows from NumPy 2.5."""
    from enex_analysis.solar_site import local_midnight

    for call in [partial(local_midnight, value, 9.0), partial(solar_model, "EB_STC_tank", value)]:
        with pytest.raises(ValueError) as err:
            call()
        assert type(err.value) is ValueError and str(err.value) == message


def stored(count: int, unit: str) -> np.datetime64:
    """The ``datetime64`` NumPy stores as ``count`` ticks of ``unit``, built without NumPy converting any unit."""
    value: np.datetime64 = np.array(count, dtype=np.int64).view(f"datetime64[{unit}]")[()]
    return value


#: Ticks of each unit in one microsecond: the plain unit and five multiplied spellings of a microsecond or nanosecond.
TICKS_PER_MICROSECOND = {"us": 1, "1000ns": 1, "1000000ps": 1, "1000000000fs": 1, "2000ps": 500, "2ns": 500}

#: Midnights on both sides of the nanosecond range, 1677-09-21 00:12:43 to 2262-04-11 23:47:16, and inside it.
BEYOND_NANOSECONDS = [(2262, 4, 11), (2262, 4, 12), (1600, 1, 1)]


def solar_paths(start_time: Any) -> tuple[pd.Timestamp, pd.DataFrame, dict]:
    """The clock's Timestamp, a tank model's sunny minute and the helper's row for ``start_time``, the sun high at 0 s."""
    from enex_analysis.enex_functions import calc_stc_performance
    from enex_analysis.solar_site import SolarClock

    clock = SolarClock.require(BASE["site"], start_time, "test").midnight
    frame = one_sunny_minute(solar_model("EB_STC_tank", start_time))
    noon: dict = calc_stc_performance(
        800.0,
        100.0,
        313.0,
        293.15,
        collector=SolarThermalCollector(),
        time_s=0.0,
        site=BASE["site"],
        start_time=start_time,
    )
    return clock, frame, noon


@pytest.mark.parametrize("unit", list(TICKS_PER_MICROSECOND))
@pytest.mark.parametrize("ymd", BEYOND_NANOSECONDS, ids=["2262-04-11", "2262-04-12", "1600-01-01"])
def test_a_microsecond_tick_holds_a_midnight_beyond_the_nanosecond_range_exactly(ymd, unit):
    """A midnight in a tick of 1 us or 1 ns, multiplied or not, is that instant for the clock, a model and the helper.

    The count is built from the calendar (days since 1970 times the ticks
    in a day), never by NumPy or pandas converting a unit.  2262-04-12 and
    1600-01-01 lie outside the nanosecond range, so the clock holds them in
    microseconds; the model and the helper give what they give for the ISO
    string of that date.
    """
    days = (datetime.date(*ymd) - datetime.date(1970, 1, 1)).days
    value = stored(days * 86_400 * 10**6 * TICKS_PER_MICROSECOND[unit], unit)
    clock, frame, noon = solar_paths(value)
    expected = at(*ymd)
    assert clock == expected and (clock.year, clock.month, clock.day) == ymd
    assert (clock.hour, clock.minute, clock.second, clock.microsecond, clock.nanosecond) == (0, 0, 0, 0, 0)
    iso_clock, iso_frame, iso_noon = solar_paths(f"{ymd[0]:04d}-{ymd[1]:02d}-{ymd[2]:02d}")
    assert iso_clock == expected
    pd.testing.assert_frame_equal(frame, iso_frame, check_exact=True)
    assert same_row(noon, iso_noon)


#: UTC instants inside the nanosecond range whose local standard midnight lies past one of its ends:
#: ``(instant, site args, local midnight, day of year)``; each site's longitude is 180° from its offset's
#: meridian, so the sun is near solar noon at local midnight.
NANOSECOND_EDGE_MIDNIGHTS = [
    ("2262-04-11 15:00Z", (0.0, -45.0, 9.0), (2262, 4, 12), 102),
    ("1677-09-21 09:00Z", (0.0, 45.0, -9.0), (1677, 9, 21), 264),
]


def edge_paths(site_args: tuple, start_time: Any) -> tuple[Any, pd.DataFrame, dict]:
    """The model clock, a tank model's sunny minute and the helper's noon row at ``site_args`` from ``start_time``."""
    from enex_analysis.eb_stc_tank import EB_STC_tank
    from enex_analysis.enex_functions import calc_stc_performance
    from enex_analysis.solar_site import Site, SolarClock

    site = Site(*site_args)
    clock = SolarClock.require(site, start_time, "test")
    model = EB_STC_tank(stc=SolarThermalCollector(), **(BASE | {"site": site, "start_time": start_time}))
    noon: dict = calc_stc_performance(
        800.0,
        100.0,
        313.0,
        293.15,
        collector=SolarThermalCollector(),
        time_s=0.0,
        site=site,
        start_time=start_time,
    )
    return clock, one_sunny_minute(model), noon


@pytest.mark.parametrize(("instant", "site_args", "ymd", "day"), NANOSECOND_EDGE_MIDNIGHTS, ids=["upper", "lower"])
def test_an_aware_midnight_past_the_nanosecond_range_is_read_in_any_unit_that_holds_the_instant(
    instant, site_args, ymd, day
):
    """The same instant in nanoseconds, in microseconds and as text is one clock for the check, TMHP and the models.

    pandas adds the site's offset in the unit of the input, so the
    nanosecond Timestamp overflowed although both its instant and the
    local midnight it gives are valid: 2262-04-11 15:00Z is 2262-04-12
    00:00 at UTC+9.  The placed device carries that midnight, naive, so
    TMHP never adds the offset again.
    """
    from enex_analysis.solar_site import local_midnight

    stamp = pd.Timestamp(instant)
    expected = at(*ymd)
    runs = []
    for value in (stamp.as_unit("ns"), stamp.as_unit("us"), instant):
        assert local_midnight(value, site_args[2]) == expected
        clock, frame, noon = edge_paths(site_args, value)
        assert clock.midnight == expected and clock.midnight.tzinfo is None and clock.day_of_year == day
        placed = clock.place(SolarThermalCollector(), "collector")
        assert placed.start_time == expected and placed.start_time.tzinfo is None
        runs.append((frame, noon))
    assert runs[0][1]["G_stc_beam"] > 0
    for frame, noon in runs[1:]:
        pd.testing.assert_frame_equal(frame, runs[0][0], check_exact=True)
        assert same_row(noon, runs[0][1])


@pytest.mark.parametrize(
    ("instant", "shown"),
    [("2262-04-11 15:00:00.000000001Z", "00:00:00.000000001"), ("2262-04-11 16:00Z", "01:00:00")],
    ids=["one-nanosecond-after", "one-hour-after"],
)
def test_an_aware_time_past_the_nanosecond_range_at_another_hour_is_no_midnight(instant, shown):
    """The exact local time is shown, as for any time that is not midnight, not a failure to read the input."""
    from enex_analysis.solar_site import local_midnight

    with pytest.raises(ValueError, match=rf"must be local standard midnight .* which is {re.escape(shown)} local"):
        local_midnight(pd.Timestamp(instant).as_unit("ns"), 9.0)


def test_a_device_clock_in_nanoseconds_is_compared_at_a_midnight_past_the_nanosecond_range():
    """A collector built with its own clock in nanoseconds agrees with the model clock at the site's offset.

    At TMHP's default offset (+9) the device's instant is 18:00 on
    1677-09-21; at the site's (-9) it is midnight, before the nanosecond
    range begins, and the run equals the one whose device has no clock.
    """
    from enex_analysis.eb_stc_tank import EB_STC_tank
    from enex_analysis.solar_site import Site

    site_args = NANOSECOND_EDGE_MIDNIGHTS[1][1]
    instant = pd.Timestamp(NANOSECOND_EDGE_MIDNIGHTS[1][0]).as_unit("ns")
    clock = BASE | {"site": Site(*site_args), "start_time": instant}
    own = one_sunny_minute(EB_STC_tank(stc=SolarThermalCollector(start_time=instant), **clock))
    pd.testing.assert_frame_equal(own, one_sunny_minute(EB_STC_tank(stc=SolarThermalCollector(), **clock)))


@pytest.mark.parametrize(("instant", "site_args", "ymd", "day"), NANOSECOND_EDGE_MIDNIGHTS, ids=["upper", "lower"])
def test_a_collector_clock_set_in_nanoseconds_after_construction_is_compared_at_the_site_offset(
    instant, site_args, ymd, day
):
    """A clock set on a built collector is checked by the model, at every run and by the helper, at the site's offset.

    TMHP's own clock check reads the day of year at the collector's offset
    (here the site's), adding it in nanoseconds, which overflowed for these
    valid instants.  The matching clock runs the frame of a collector
    without one, bit for bit, set before the model is built or after; a
    clock a day off is still a conflict; the collector keeps its value.
    """
    from enex_analysis.eb_stc_tank import EB_STC_tank
    from enex_analysis.enex_functions import calc_stc_performance
    from enex_analysis.solar_site import Site

    site = Site(*site_args)
    stamp = pd.Timestamp(instant).as_unit("ns")
    clock = BASE | {"site": site, "start_time": instant}

    def helper(collector: Any) -> dict:
        row: dict = calc_stc_performance(
            800.0, 100.0, 313.0, 293.15, collector=collector, time_s=0.0, site=site, start_time=instant
        )
        return row

    reference = one_sunny_minute(EB_STC_tank(stc=SolarThermalCollector(), **clock))
    before = SolarThermalCollector(utc_offset_h=site_args[2])
    before.start_time = stamp
    pd.testing.assert_frame_equal(one_sunny_minute(EB_STC_tank(stc=before, **clock)), reference, check_exact=True)
    assert same_row(helper(before), helper(SolarThermalCollector()))
    after = SolarThermalCollector(utc_offset_h=site_args[2])
    model = EB_STC_tank(stc=after, **clock)
    after.start_time = stamp
    pd.testing.assert_frame_equal(one_sunny_minute(model), reference, check_exact=True)
    assert after.start_time is stamp
    after.start_time = stamp + pd.Timedelta(days=-1 if site_args[2] > 0 else 1)  # a day inside the range
    with pytest.raises(ValueError, match="collector start_time = .* differs from the model's start_time"):
        one_sunny_minute(model)


#: A collector clock set after construction whose instant pandas cannot shift by the collector's own offset, in
#: the unit it adds in: ``(UTC instant, site and collector utc_offset_h)``.  Each site's longitude is 180° from its
#: offset's meridian, so the sun is near solar noon at local midnight.
LIVE_CLOCK_EDGES = [
    (pd.Timestamp("2262-04-11 14:51:25.714285715Z"), 9 + 1 / 7),  # nanoseconds and offset
    (pd.Timestamp("1677-09-21 09:08:34.285714285Z"), -9 - 1 / 7),
    (pd.Timestamp("2262-04-11 14:59:59.99999999Z"), 9.000000000002778),  # a 10 ns offset part
    (pd.Timestamp(np.datetime64("309999-12-31T15", "s")).tz_localize("UTC"), 9.0),  # seconds past microseconds
]


def gas_sunny_hour(model: Any) -> pd.DataFrame:
    """One hour of a gas tank with a draw, 800 W/m² direct-normal and 100 W/m² diffuse; the whole frame."""
    return model.analyze_dynamic(
        HOUR, HOUR, 45.0, [("00:00", "01:00", 0.5)], [20.0], I_DN_schedule=[800.0], I_dH_schedule=[100.0]
    )


def edge_site(offset: float) -> Any:
    """A site at ``offset`` whose longitude is 180° from the offset's meridian: the sun is up at local midnight."""
    from enex_analysis.solar_site import Site

    return Site(0.0, 15.0 * offset - math.copysign(180.0, offset), offset)


@pytest.mark.parametrize(("stamp", "offset"), LIVE_CLOCK_EDGES, ids=["upper", "lower", "offset-ns", "seconds"])
def test_a_live_collector_clock_pandas_cannot_shift_runs_as_a_collector_without_one(stamp, offset):
    """A matching clock set on a built collector runs both placements and the helper as a collector without one.

    TMHP would read an aware clock by adding the collector's offset in
    pandas, in the finer unit of the two, which overflows for these valid
    midnights (nanoseconds past 2262-04-11 23:47:16.854775807 or before
    1677-09-21 00:12:43.145224193, seconds past the microsecond range).
    TMHP's constructor checks the collector without its clock, and placement
    compares the clock with the model's at the site's offset, exactly; the
    frames and the helper's row are those of a collector without a clock,
    bit for bit, and the collector keeps its value.
    """
    from enex_analysis.dynamic_context import check_live_collector
    from enex_analysis.enex_functions import calc_stc_performance

    site = edge_site(offset)

    def helper(collector: Any) -> dict:
        row: dict = calc_stc_performance(
            800.0, 100.0, 313.0, 293.15, collector=collector, time_s=0.0, site=site, start_time=stamp
        )
        return row

    live = SolarThermalCollector(utc_offset_h=offset)
    for mode in ("tank_circuit", "mains_preheat"):
        clock = {"site": site, "start_time": stamp, "stc_mode": mode, "dV_mix_w_out_max": 1e-4}
        reference = gas_sunny_hour(GasBoilerTank(stc=SolarThermalCollector(), **clock))
        model = GasBoilerTank(stc=live, **clock)
        live.start_time = stamp
        model.validate_configuration()
        pd.testing.assert_frame_equal(gas_sunny_hour(model), reference, check_exact=True)
        live.start_time = None
    live.start_time = stamp
    assert check_live_collector(live).start_time == stamp
    assert same_row(helper(live), helper(SolarThermalCollector()))
    assert live.start_time is stamp and live.utc_offset_h == offset


def test_a_collector_at_tmhps_default_offset_with_the_model_clock_runs_as_one_without_a_clock():
    """The collector keeps TMHP's default offset (9 h), which placement replaces with the site's.

    Its clock is the model's midnight at the site's offset; at 9 h it is
    past the nanosecond range, where pandas cannot add the offset, but the
    clock is compared at the site's offset only.  Both placements and the
    helper run as a collector without a clock, bit for bit.
    """
    from enex_analysis.enex_functions import calc_stc_performance

    stamp, offset = LIVE_CLOCK_EDGES[0]
    site = edge_site(offset)
    other = SolarThermalCollector()
    other.start_time = stamp
    for mode in ("tank_circuit", "mains_preheat"):
        clock = {"site": site, "start_time": stamp, "stc_mode": mode, "dV_mix_w_out_max": 1e-4}
        reference = gas_sunny_hour(GasBoilerTank(stc=SolarThermalCollector(), **clock))
        pd.testing.assert_frame_equal(gas_sunny_hour(GasBoilerTank(stc=other, **clock)), reference, check_exact=True)

    def helper(collector: Any) -> dict:
        row: dict = calc_stc_performance(
            800.0, 100.0, 313.0, 293.15, collector=collector, time_s=0.0, site=site, start_time=stamp
        )
        return row

    assert same_row(helper(other), helper(SolarThermalCollector()))


def test_a_collector_clock_a_nanosecond_after_the_model_midnight_is_no_midnight():
    """1 ns after a local midnight past the nanosecond range: placement reads it at the site's offset and names it."""
    from enex_analysis.dynamic_context import check_live_collector
    from enex_analysis.enex_functions import calc_stc_performance

    site = edge_site(9.0)
    start = "2262-04-11 15:00Z"
    off = SolarThermalCollector()
    off.start_time = pd.Timestamp("2262-04-11 15:00:00.000000001Z")
    check_live_collector(off)
    message = re.escape(
        "collector start_time must be local standard midnight (00:00:00 at utc_offset_h = 9 h), got "
        "Timestamp('2262-04-11 15:00:00.000000001+0000', tz='UTC'), which is 00:00:00.000000001 local standard time"
    )
    for build in (
        lambda: GasBoilerTank(stc=off, site=site, start_time=start, dV_mix_w_out_max=1e-4),
        lambda: GasBoilerTank(stc=off, site=site, start_time=start, stc_mode="mains_preheat"),
        lambda: calc_stc_performance(
            800.0, 100.0, 313.0, 293.15, collector=off, time_s=0.0, site=site, start_time=start
        ),
    ):
        with pytest.raises(ValueError, match=message):
            build()


def zone_read_from_a_stream() -> datetime.tzinfo:
    """UTC as a ``ZoneInfo`` read from a file stream (a minimal TZif file), which cannot be pickled or deep-copied."""
    header = b"TZif" + bytes(16) + struct.pack(">6l", 0, 0, 0, 0, 1, 4)
    return ZoneInfo.from_file(io.BytesIO(header + struct.pack(">lBB", 0, 0, 0) + b"UTC\x00"))


def test_a_device_clock_whose_zone_cannot_be_deep_copied_runs_as_a_device_without_one():
    """The checks and placement copy the device, never its clock: a zone that cannot be deep-copied is no error.

    June 30 at 14:00 UTC is July 1 midnight at UTC+10.  Both placements and
    the helper run as a collector without a clock, and ``EB_PV_ESS`` as a PV
    array without one, bit for bit.
    """
    from enex_analysis.solar_site import Site

    zone = zone_read_from_a_stream()
    with pytest.raises(pickle.PicklingError):
        copy.deepcopy(zone)
    site = Site(0.0, -30.0, 10.0)  # 180° from the offset's meridian: the sun is near solar noon at local midnight
    stamp = datetime.datetime(2026, 6, 30, 14, tzinfo=zone)
    start = "2026-07-01 00:00"
    for mode in ("tank_circuit", "mains_preheat"):
        clock = {"site": site, "start_time": start, "stc_mode": mode, "dV_mix_w_out_max": 1e-4}
        reference = gas_sunny_hour(GasBoilerTank(stc=SolarThermalCollector(), **clock))
        live = SolarThermalCollector(start_time=stamp)
        pd.testing.assert_frame_equal(gas_sunny_hour(GasBoilerTank(stc=live, **clock)), reference, check_exact=True)

    def helper(collector: Any) -> dict:
        row: dict = calc_stc_performance(
            800.0, 100.0, 313.0, 293.15, collector=collector, time_s=0.0, site=site, start_time=start
        )
        return row

    assert same_row(helper(SolarThermalCollector(start_time=stamp)), helper(SolarThermalCollector()))

    def pv_run(pv: PhotovoltaicSystem) -> pd.DataFrame:
        model = EB_PV_ESS(pv=pv, **(BASE | {"site": site, "start_time": start}))
        return model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0], I_dH_schedule=[100.0])

    pd.testing.assert_frame_equal(
        pv_run(PhotovoltaicSystem(start_time=stamp)), pv_run(PhotovoltaicSystem()), check_exact=True
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("utc_offset_h", 15.0, "utc_offset_h must be a finite number in [-14, 14] h, got 15.0"),
        ("utc_offset_h", math.nan, "utc_offset_h must be a finite number in [-14, 14] h, got nan"),
        ("utc_offset_h", 1e100, "utc_offset_h must be a finite number in [-14, 14] h, got 1e+100"),
        ("eta0_stc", 2.0, "eta0_stc must be a finite number in (0, 1], got 2.0"),
        ("sky_model", "bad", "sky_model must be 'isotropic', 'haydavies' or 'perez', got 'bad'"),
    ],
    ids=["offset-15", "offset-nan", "offset-1e100", "rating", "sky-model"],
)
def test_tmhps_constructor_checks_are_its_errors_whatever_the_collector_clock(field, value, message):
    """TMHP's range and sky-model checks name the value, in both placements and the helper, before placement.

    The collector's clock is the model's midnight at the site's offset; at
    the collector's own offset (TMHP's default 9 h, or the invalid one)
    pandas could not shift it, and TMHP's checks run without it.
    """
    from enex_analysis.enex_functions import calc_stc_performance

    stamp, offset = LIVE_CLOCK_EDGES[2]
    site = edge_site(offset)
    collector = SolarThermalCollector()
    setattr(collector, field, value)
    collector.start_time = stamp
    for build in (
        lambda: GasBoilerTank(stc=collector, site=site, start_time=stamp, stc_mode="tank_circuit"),
        lambda: GasBoilerTank(stc=collector, site=site, start_time=stamp, stc_mode="mains_preheat"),
        lambda: calc_stc_performance(
            800.0, 100.0, 313.0, 293.15, collector=collector, time_s=0.0, site=site, start_time=stamp
        ),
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


def unidentified_message(key: str, own: str, error: str) -> str:
    """The pattern of the TypeError for subsystem ``key`` whose class or ``step`` cannot be looked up."""
    return re.escape(
        f"subsystem {key!r} cannot be identified as a device: looking up the class or step() of its {own} raised {error}"
    )


def expired_collector_proxy() -> Any:
    """A weak proxy whose collector no longer exists."""
    return weakref.proxy(SolarThermalCollector())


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


#: The paths that route a collector as a subsystem, with its key: an expired proxy cannot be identified there.
ROUTED_KEYS = {"gas-loop": "stc", "gas-preheat": "stc", "solar-gas": "stc", "subsystem": "solar"}


@pytest.mark.parametrize("path", list(COLLECTOR_PATHS))
def test_a_collector_subclass_or_proxy_is_a_named_type_error_in_every_path(path):
    """Every model, adapter and the helper take TMHP's own collector class: a subclass or a proxy is named.

    An expired proxy is named too: where the models route the value as a
    subsystem, by its key, as a value whose class cannot be looked up.
    """
    build, name = COLLECTOR_PATHS[path]
    with pytest.raises(TypeError, match=subclass_message(name, "SolarThermalCollector", "OwnCollector")):
        build(OwnCollector())
    referent = SolarThermalCollector()
    with pytest.raises(TypeError, match=re.escape(f"{name} must be a SolarThermalCollector, got ProxyType")):
        build(weakref.proxy(referent))
    if path in ROUTED_KEYS:
        expired = unidentified_message(ROUTED_KEYS[path], "ProxyType", "ReferenceError")
    else:
        expired = re.escape(f"{name} must be a SolarThermalCollector, got ProxyType")
    with pytest.raises(TypeError, match=expired):
        build(expired_collector_proxy())
    build(SolarThermalCollector())


class StepNoneCollector(SolarThermalCollector):
    """A collector subclass with a ``step`` that cannot be called: no custom subsystem."""

    step = None


class LampClaimingCollector(SolarThermalCollector):
    """A collector subclass whose ``__class__`` claims TMHP's lamp."""

    __class__ = property(lambda self: UVLamp)  # type: ignore[assignment]


class ClasslessCollector(SolarThermalCollector):
    """A collector subclass whose ``__class__`` raises."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:  # type: ignore[override]
        raise RuntimeError("no class")


@pytest.mark.parametrize(
    "kind",
    [StepNoneCollector, LampClaimingCollector, ClasslessCollector],
    ids=["step-None", "claims-lamp", "classless"],
)
def test_a_collector_subclass_is_named_as_one_whatever_its_step_or_claimed_class(kind):
    """Its own type routes a collector subclass to the placement, which names it: never a lamp or a custom device.

    The subsystem mapping is checked at construction and again at the run
    after an entry is replaced, naming the entry by its key; the gas model
    names its ``stc`` the same way.
    """
    message = subclass_message("subsystem 'solar'", "SolarThermalCollector", kind.__name__)
    with pytest.raises(TypeError, match=message):
        ElectricBoiler(subsystems={"solar": kind()}, **BASE)
    model = ElectricBoiler(subsystems={"solar": SolarThermalCollector()}, **BASE)
    model.subsystems["solar"] = kind()
    with pytest.raises(TypeError, match=message):
        model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0])
    with pytest.raises(TypeError, match=subclass_message("stc", "SolarThermalCollector", kind.__name__)):
        GasBoilerTank(stc=kind(), dV_mix_w_out_max=1e-4, **noon_sun_clock())


def test_a_stock_collector_with_a_step_value_that_cannot_be_called_runs_as_a_collector():
    """Only a callable ``step`` makes a custom subsystem: TMHP's collector with ``step = 1`` is placed as one."""
    stock = SolarThermalCollector()
    stock.step = 1  # type: ignore[attr-defined]

    def run(collector: SolarThermalCollector) -> pd.DataFrame:
        frame: pd.DataFrame = ElectricBoiler(subsystems={"solar": collector}, **BASE).analyze_dynamic(
            600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0]
        )
        return frame

    pd.testing.assert_frame_equal(run(stock), run(SolarThermalCollector()), check_exact=True)


class Classless:
    """No device: its ``__class__`` raises."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:  # type: ignore[override]
        raise RuntimeError("no class")


def test_a_value_whose_class_cannot_be_looked_up_is_named_by_its_key():
    """An expired proxy or a raising ``__class__`` is a TypeError naming the subsystem, also after reassignment."""
    with pytest.raises(TypeError, match=unidentified_message("odd", "Classless", "RuntimeError")):
        ElectricBoiler(subsystems={"odd": Classless()}, **BASE)
    with pytest.raises(TypeError, match=unidentified_message("stc", "Classless", "RuntimeError")):
        GasBoilerTank(stc=Classless(), dV_mix_w_out_max=1e-4, **noon_sun_clock())
    with pytest.raises(TypeError, match=unidentified_message("stc", "ProxyType", "ReferenceError")):
        EB_PV_ESS(pv=PhotovoltaicSystem(), subsystems={"stc": expired_collector_proxy()}, **BASE)
    model = GasBoilerTank(stc=SolarThermalCollector(), dV_mix_w_out_max=1e-4, **noon_sun_clock())
    model.stc = expired_collector_proxy()
    with pytest.raises(TypeError, match=unidentified_message("stc", "ProxyType", "ReferenceError")):
        gas_sunny_hour(model)


class Unshowable:
    """No device: its ``step`` cannot be called and its repr raises."""

    step = None

    def __repr__(self) -> str:
        raise RuntimeError("repr failed")


def test_a_value_without_a_callable_step_is_named_by_its_type_without_its_repr():
    """The ``does not implement step()`` TypeError names the key and the type, never running the value's repr."""
    from enex_analysis.dynamic_context import adapt_subsystem

    with pytest.raises(TypeError, match=re.escape("subsystem of type Unshowable does not implement step()")):
        adapt_subsystem(Unshowable())
    with pytest.raises(TypeError, match=re.escape("subsystem 'odd' of type Unshowable does not implement step()")):
        ElectricBoiler(subsystems={"odd": Unshowable()}, **BASE)
    with pytest.raises(TypeError, match=re.escape("subsystem 'stc' of type Unshowable does not implement step()")):
        GasBoilerTank(stc=Unshowable(), dV_mix_w_out_max=1e-4, **noon_sun_clock())


def test_a_custom_subsystem_behind_a_live_proxy_is_used_as_given():
    """A live proxy to an object with a callable ``step`` stays a custom subsystem."""
    from enex_analysis.dynamic_context import adapt_subsystem

    class Custom:
        def step(self, ctx: Any, ctrl: Any, dt_s: float, T_makeup_K: float) -> dict:
            return {}

    device = Custom()
    proxy = weakref.proxy(device)
    assert adapt_subsystem(proxy) is proxy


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


class Key(str):
    """A valid subsystem name whose own repr raises."""

    def __repr__(self) -> str:
        raise RuntimeError("key repr ran")


class Idle:
    """A custom subsystem that reports nothing."""

    def step(self, *args: Any) -> dict:
        return {}


def idle_lamp() -> UVLamp:
    """A TMHP UV lamp switched on for the first minute of every hour."""
    return UVLamp(lamp_watts=100.0, exposure_sec=60.0, num_switching=1, period_sec=3600.0)


@pytest.mark.parametrize("make", [Idle, idle_lamp, SolarThermalCollector], ids=["custom", "lamp", "collector"])
def test_a_string_key_whose_repr_raises_names_nothing_on_a_working_run(make):
    """A ``str`` subclass key runs its device as a plain key does, at construction and after replacement."""

    def run(key: str) -> pd.DataFrame:
        model = ElectricBoiler(subsystems={key: make()}, **BASE)
        first = model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0])
        model.subsystems = {key: make()}
        again = model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0])
        pd.testing.assert_frame_equal(again, first, check_exact=True)
        return first

    pd.testing.assert_frame_equal(run(Key("roof")), run("roof"), check_exact=True)


class StepCollector(SolarThermalCollector):
    """A collector subclass with its own callable step: a custom subsystem, used as given."""

    def step(self, *args: Any) -> dict:
        return {}


class ClasslessStepCollector(StepCollector):
    """The same, with a ``__class__`` that raises."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:  # type: ignore[override]
        raise RuntimeError("class lookup failed")


def test_a_custom_subsystem_whose_class_cannot_be_looked_up_runs_as_given():
    """The models read their own adapters by type, never a custom device's ``__class__``."""
    from enex_analysis.dynamic_context import adapt_subsystem

    device = ClasslessStepCollector()
    assert adapt_subsystem(device) is device

    def run(make: Callable[[], Any]) -> pd.DataFrame:
        model = ElectricBoiler(subsystems={"own": make()}, **BASE)
        model.subsystems = {"own": make()}
        frame: pd.DataFrame = model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0])
        return frame

    pd.testing.assert_frame_equal(run(ClasslessStepCollector), run(StepCollector), check_exact=True)


@pytest.mark.parametrize(
    "make",
    [lambda: SolarCollectorTankLoop(SolarThermalCollector()), lambda: UVLampAdapter(idle_lamp())],
    ids=["collector-adapter", "lamp-adapter"],
)
def test_an_adapter_behind_a_live_proxy_is_still_an_adapter(make):
    """A weak proxy to one of the models' adapters is checked and bound like the adapter: the same frame."""

    def run(wrap: Callable[[Any], Any]) -> pd.DataFrame:
        adapter = make()
        model = ElectricBoiler(subsystems={"dev": wrap(adapter)}, **BASE)
        frame: pd.DataFrame = model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0])
        return frame

    pd.testing.assert_frame_equal(run(weakref.proxy), run(lambda adapter: adapter), check_exact=True)


def is_adapter(value: Any) -> bool:
    """Whether the models take ``value`` for one of their adapters: by its own class, also behind a weak proxy."""
    from enex_analysis.dynamic_context import _ADAPTERS, _own_type

    return issubclass(_own_type(value), _ADAPTERS)


class AdapterClaiming(Idle):
    """A custom subsystem whose ``__class__`` claims the models' collector adapter."""

    __class__ = property(lambda self: SolarCollectorTankLoop)  # type: ignore[assignment]


def test_a_custom_subsystem_claiming_an_adapter_class_runs_as_given():
    """An object's own type decides: a custom device claiming an adapter's class is not checked as one."""
    assert not is_adapter(AdapterClaiming())

    def run(make: Callable[[], Any]) -> pd.DataFrame:
        frame: pd.DataFrame = ElectricBoiler(subsystems={"own": make()}, **BASE).analyze_dynamic(
            600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0]
        )
        return frame

    pd.testing.assert_frame_equal(run(AdapterClaiming), run(Idle), check_exact=True)


def short_run(device: Any, **clock: Any) -> pd.DataFrame:
    """Ten minutes of an electric tank with ``device`` as subsystem ``"dev"`` (``clock`` replaces the noon sun)."""
    frame: pd.DataFrame = ElectricBoiler(subsystems={"dev": device}, **(BASE | clock)).analyze_dynamic(
        600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0]
    )
    return frame


def steady_lamp() -> UVLamp:
    """A TMHP UV lamp that is on all the time: 100 W."""
    return UVLamp(lamp_watts=100.0, exposure_sec=60.0, num_switching=1, period_sec=60.0)


class HiddenLoop(SolarCollectorTankLoop):
    """The collector adapter, reporting ``object`` as its class."""

    __class__ = property(lambda self: object)  # type: ignore[assignment]


class HiddenLamp(UVLampAdapter):
    """The lamp adapter, reporting ``object`` as its class."""

    __class__ = property(lambda self: object)  # type: ignore[assignment]


def unbind(device: Any, base: type[SolarCollectorTankLoop] | type[UVLampAdapter]) -> None:
    """Replace ``device``'s ``check_ratings`` and ``step`` by partials of ``base``'s: no method bound to it."""
    device.check_ratings = partial(base.check_ratings, device)
    device.step = partial(base.step, device)


class PartialLoop(HiddenLoop):
    """The hidden collector adapter whose ``check_ratings`` and ``step`` are not bound methods."""

    def __init__(self, collector: Any) -> None:
        super().__init__(collector)
        unbind(self, SolarCollectorTankLoop)


class PartialLamp(HiddenLamp):
    """The hidden lamp adapter whose ``check_ratings`` and ``step`` are not bound methods."""

    def __init__(self, lamp: Any) -> None:
        super().__init__(lamp)
        unbind(self, UVLampAdapter)


@pytest.mark.parametrize(
    ("loop", "lamp_adapter"),
    [(HiddenLoop, HiddenLamp), (PartialLoop, PartialLamp)],
    ids=["hidden-class", "hidden-class-unbound-methods"],
)
def test_an_adapter_hiding_its_class_behind_a_live_proxy_is_checked_placed_and_reset(loop, lamp_adapter):
    """A proxy's adapter is known by its own class: placed at the model's clock, its values checked at every run."""
    from enex_analysis.solar_site import BeamBelowHorizonWarning, MissingSolarClockError

    adapter = loop(SolarThermalCollector())
    proxy = weakref.proxy(adapter)
    assert is_adapter(proxy)
    assert short_run(adapter)["E_stc_pump [W]"].iloc[0] > 0.0  # placed under the noon sun
    dark = solar_clock()  # local midnight in Seoul: the sun is down, so the beam is dropped
    with pytest.warns(BeamBelowHorizonWarning):
        through_proxy = short_run(proxy, **dark)
    assert through_proxy["E_stc_pump [W]"].iloc[0] == 0.0
    with pytest.warns(BeamBelowHorizonWarning):
        direct = short_run(adapter, **dark)
    pd.testing.assert_frame_equal(through_proxy, direct, check_exact=True)
    with pytest.raises(MissingSolarClockError, match=re.escape("subsystem 'dev' (a solar collector)")):
        short_run(proxy, site=None, start_time=None)
    adapter.collector.eta0_stc = 2.0
    with pytest.raises(ValueError, match=re.escape("subsystem 'dev': eta0_stc")):
        short_run(proxy)

    lamp = steady_lamp()
    wrapped = lamp_adapter(lamp)
    lamp_proxy = weakref.proxy(wrapped)
    short_run(wrapped)
    lamp.exposure_sec = 30.0
    through_proxy = short_run(lamp_proxy)
    assert through_proxy["E_uv [W]"].iloc[0] == 50.0
    pd.testing.assert_frame_equal(through_proxy, short_run(wrapped), check_exact=True)
    lamp.exposure_sec = -30.0
    with pytest.raises(ValueError, match=re.escape("subsystem 'dev': UV lamp")):
        short_run(lamp_proxy)


class Flickering(HiddenLoop):
    """The hidden collector adapter that its proxy finds only as many times as :meth:`reveal` allows."""

    def reveal(self, times: int) -> None:
        """Hand back ``__sizeof__`` bound to the adapter on the next ``times`` lookups, then hide again."""
        self.shown = times

    def __getattribute__(self, name: str) -> Any:
        value = object.__getattribute__(self, name)
        if name not in ("__sizeof__", "__reduce_ex__", "step", "check_ratings"):
            return value
        state = object.__getattribute__(self, "__dict__")
        if name == "__sizeof__" and state.get("shown", 0) > 0:
            state["shown"] -= 1
            return value
        return partial(value)


def test_a_proxy_is_identified_once_per_build_and_every_decision_of_the_run_uses_it():
    """One lookup per build decides checks, placement, registration and reset, so an answer cannot change midway."""
    from enex_analysis.solar_site import BeamBelowHorizonWarning

    adapter = Flickering(SolarThermalCollector())
    proxy = weakref.proxy(adapter)
    short_run(adapter)  # placed under the noon sun
    dark = solar_clock()
    adapter.reveal(2)  # one lookup for the model's construction, one for its run
    with pytest.warns(BeamBelowHorizonWarning):
        through_proxy = short_run(proxy, **dark)
    with pytest.warns(BeamBelowHorizonWarning):
        direct = short_run(adapter, **dark)
    pd.testing.assert_frame_equal(through_proxy, direct, check_exact=True)
    with pytest.raises(TypeError, match=re.escape("subsystem 'dev' is a weak proxy whose object hands back none")):
        short_run(proxy, **dark)  # hidden from every lookup now


class LampAdapterClaiming(Idle):
    """A custom subsystem whose ``__class__`` claims the models' lamp adapter."""

    __class__ = property(lambda self: UVLampAdapter)  # type: ignore[assignment]


class CallableAdapterClaiming(AdapterClaiming):
    """The same claim by a callable custom subsystem (its proxy is a callable proxy)."""

    def __call__(self) -> None:
        """Nothing: only makes the object callable."""


class BorrowingAdapterClaiming(AdapterClaiming):
    """The same claim, with a ``check_ratings`` bound to another, real adapter."""

    def __init__(self) -> None:
        self.check_ratings = SolarCollectorTankLoop(SolarThermalCollector()).check_ratings


class UnboundAdapterClaiming:
    """The same claim by a custom subsystem whose ``step`` is no bound method."""

    step = staticmethod(lambda *args: {})
    __class__ = property(lambda self: SolarCollectorTankLoop)  # type: ignore[assignment]


@pytest.mark.parametrize(
    "make",
    [AdapterClaiming, LampAdapterClaiming, CallableAdapterClaiming, BorrowingAdapterClaiming, UnboundAdapterClaiming],
    ids=["collector-claim", "lamp-claim", "callable", "borrowed-check", "unbound-step"],
)
def test_a_custom_subsystem_claiming_an_adapter_class_behind_a_live_proxy_runs_as_given(make):
    """Behind a proxy too, the object's own class decides, never a claim or another object's bound method."""
    device = make()
    proxy = weakref.proxy(device)
    assert not is_adapter(proxy)
    pd.testing.assert_frame_equal(short_run(proxy), short_run(Idle()), check_exact=True)


class Elusive:
    """Mixin: hands back every method the models could identify an instance by unbound."""

    def __getattribute__(self, name: str) -> Any:
        value = object.__getattribute__(self, name)
        if name in ("__sizeof__", "__reduce_ex__", "step", "check_ratings"):
            return partial(value)
        return value


class Unidentifiable(Elusive, Idle):
    """A custom subsystem that hands back every method the models could identify it by unbound."""


def test_a_proxy_whose_object_cannot_be_established_is_named():
    """Given directly, the device runs as given; behind a proxy that hides what it refers to, a named TypeError."""
    device = Unidentifiable()
    pd.testing.assert_frame_equal(short_run(device), short_run(Idle()), check_exact=True)
    with pytest.raises(TypeError, match=re.escape("subsystem 'dev' is a weak proxy whose object hands back none")):
        short_run(weakref.proxy(device))


@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_an_adapter_subclass_with_a_read_only_name_runs_as_its_base(adapter):
    """The adapter keeps its diagnostic name privately: a subclass's own ``name`` is left alone."""

    class Named(adapter):  # type: ignore[valid-type, misc]
        @property
        def name(self) -> str:
            return "south"

    pd.testing.assert_frame_equal(
        short_run(Named(SolarThermalCollector())), short_run(adapter(SolarThermalCollector())), check_exact=True
    )


@pytest.mark.parametrize("mode", ["tank_circuit", "mains_preheat"])
def test_the_collector_factory_takes_its_name_by_keyword_only(mode):
    """A fourth positional argument (once the outlet limit ``T_max_C``) is a TypeError, never a name."""
    from enex_analysis.dynamic_context import make_solar_subsystem

    with pytest.raises(TypeError, match="positional argument"):
        make_solar_subsystem(SolarThermalCollector(), mode, None, 46.0)  # type: ignore[misc]
    with pytest.raises(TypeError, match=subclass_message("roof", "SolarThermalCollector", "OwnCollector")):
        make_solar_subsystem(OwnCollector(), mode, name="roof")


@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_given_collector_adapter_is_named_by_its_current_key(adapter, wrap):
    """A model names the collector of an adapter it was given by its own key; alone, the adapter keeps its name."""
    built = adapter(SolarThermalCollector(), name="south")
    value = wrap(built)
    model = ElectricBoiler(subsystems={"roof": value}, **BASE)
    model.subsystems = {"east": value}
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
        EB_STC_tank(stc=SolarThermalCollector(), subsystems={"roof": value}, **BASE)
    for gas in (GasBoilerTank, SolarAssistedGasBoiler):
        for argument in ("stc", "uv"):
            with pytest.raises(TypeError, match=named(f"subsystem '{argument}'")):
                gas(**{argument: value}, dV_mix_w_out_max=1e-4, **noon_sun_clock())
    with pytest.raises(TypeError, match=named("south")):
        built.check_ratings()


@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_run_reads_a_given_adapters_collector_once_and_uses_what_it_read(adapter, wrap):
    """The type check, the ratings and the placement of a run all use one read of the adapter's ``collector``."""

    class Live(adapter):  # type: ignore[valid-type, misc]
        """The adapter, handing out its collector through a property that counts reads and may give samples."""

        reads = 0
        samples: Any = None

        @property  # type: ignore[misc]
        def collector(self) -> Any:
            self.reads += 1
            return next(self.samples) if self.samples is not None else self.raw

        @collector.setter
        def collector(self, raw: Any) -> None:
            self.raw = raw

    built = Live(SolarThermalCollector(), name="south")
    model = ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)

    def run(value: Any) -> pd.DataFrame:
        frame: pd.DataFrame = value.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0])
        return frame

    built.reads = 0
    run(model)
    assert built.reads == 1
    built.samples = iter([SolarThermalCollector(eta0_stc=0.8), SolarThermalCollector(eta0_stc=0.6)])
    expected = run(ElectricBoiler(subsystems={"east": adapter(SolarThermalCollector(eta0_stc=0.8))}, **BASE))
    pd.testing.assert_frame_equal(run(model), expected, check_exact=True)
    invalid = SolarThermalCollector()
    invalid.eta0_stc = 2.0
    built.samples = iter([invalid, SolarThermalCollector()])
    with pytest.raises(ValueError, match=re.escape("subsystem 'east': eta0_stc")):
        run(model)
    built.samples = iter([OwnCollector(), SolarThermalCollector()])
    with pytest.raises(TypeError, match=subclass_message("subsystem 'east'", "SolarThermalCollector", "OwnCollector")):
        run(model)
    built.samples = iter([OwnCollector()])
    with pytest.raises(TypeError, match=subclass_message("south", "SolarThermalCollector", "OwnCollector")):
        built.check_ratings()


@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_model_checks_and_places_a_given_adapters_current_collector_whatever_check_ratings_does(adapter, wrap):
    """An override of ``check_ratings`` that skips the check skips none of the model's checks or its placement."""

    class OnceChecked(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose ``check_ratings`` checks only the first time."""

        def check_ratings(self) -> None:
            if self._checked is None:
                super().check_ratings()

    def run(model: ElectricBoiler) -> pd.DataFrame:
        frame: pd.DataFrame = model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0])
        return frame

    built = OnceChecked(SolarThermalCollector(eta0_stc=0.8))
    model = ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)
    built.collector = SolarThermalCollector(eta0_stc=0.6)
    fresh = ElectricBoiler(subsystems={"east": adapter(SolarThermalCollector(eta0_stc=0.6))}, **BASE)
    pd.testing.assert_frame_equal(run(model), run(fresh), check_exact=True)
    built.collector.eta0_stc = 2.0
    with pytest.raises(ValueError, match=re.escape("subsystem 'east': eta0_stc")):
        run(model)
    built.collector = OwnCollector()
    with pytest.raises(TypeError, match=subclass_message("subsystem 'east'", "SolarThermalCollector", "OwnCollector")):
        run(model)


@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_model_places_the_result_of_its_own_check_whatever_else_checks_the_adapter(adapter, wrap):
    """Another thread checking the adapter between a model's check and its placement changes neither."""

    class Interleaved(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed ``check_ratings`` has another thread check it with another collector."""

        armed = False
        collector: Any

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                given = self.collector
                self.collector = SolarThermalCollector(eta0_stc=0.6)
                worker = threading.Thread(target=self.check_ratings)
                worker.start()
                worker.join()
                self.collector = given

    def run(model: ElectricBoiler) -> pd.DataFrame:
        frame: pd.DataFrame = model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0])
        return frame

    built = Interleaved(SolarThermalCollector(eta0_stc=0.8))
    Interleaved.armed = True
    model = ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)
    assert (built.checked.eta0_stc, built.placed.eta0_stc) == (0.8, 0.8)
    fresh = ElectricBoiler(subsystems={"east": adapter(SolarThermalCollector(eta0_stc=0.8))}, **BASE)
    Interleaved.armed = True
    pd.testing.assert_frame_equal(run(model), run(fresh), check_exact=True)


@pytest.mark.parametrize("binds", ["never", "once", "first-clock", "first-clock-own-offset", "restored"])
@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_model_places_a_given_adapter_at_its_own_clock_whatever_bind_clock_does(adapter, wrap, binds):
    """No override of ``bind_clock`` leaves a run at no clock or at an earlier model's."""

    class Unbound(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose ``bind_clock`` never places, places only the first time, always at the first clock
        it was given, or puts its earlier placement back (a model places the adapter itself)."""

        first_clock: Any = None
        _placed: Any

        def bind_clock(self, clock: Any) -> None:
            if binds == "once" and self._placed is None:
                super().bind_clock(clock)
            elif binds.startswith("first-clock"):
                if self.first_clock is None:
                    self.first_clock = clock
                super().bind_clock(self.first_clock)
            elif binds == "restored":
                earlier = self._placed
                super().bind_clock(clock)
                if earlier is not None:
                    self._placed = earlier

    def run(model: ElectricBoiler) -> pd.DataFrame:
        frame: pd.DataFrame = model.analyze_dynamic(600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0])
        return frame

    def collector() -> SolarThermalCollector:
        device = SolarThermalCollector()
        if binds.endswith("own-offset"):  # the collector's own offset is the second model's, not the first's
            device.utc_offset_h = BASE["site"].utc_offset_h
        return device

    built = Unbound(SolarThermalCollector())
    ElectricBoiler(subsystems={"east": wrap(built)}, **DAY)
    built.collector = collector()
    model = ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)
    fresh = ElectricBoiler(subsystems={"east": adapter(collector())}, **BASE)
    pd.testing.assert_frame_equal(run(model), run(fresh), check_exact=True)


@pytest.mark.parametrize("changes", ["collector", "checked-copy"])
@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_an_adapter_that_checks_or_places_itself_again_in_the_models_check_fails_the_check(adapter, wrap, changes):
    """An override that changes the collector, or the checked copy it was handed, and checks and places the adapter
    again in the model's call is refused: the model's check fails, the adapter keeps the check and placement it had
    from before, and nothing ran with the changed copy."""
    from enex_analysis.solar_site import SolarClock

    class Rechecking(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed ``check_ratings`` changes its collector, or its checked copy in place, then
        checks and places it again."""

        armed = False
        collector: Any
        checked: Any

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                device = self.collector if changes == "collector" else self.checked
                device.eta0_stc = 0.6
                device.preheat_start_hour = 0.0
                if changes == "collector":
                    self.check_ratings()
                self.bind_clock(SolarClock.require(BASE["site"], BASE["start_time"], "test"))

    built = Rechecking(rated_window(0.8, 7.0))
    model = ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)
    state = (built._checked, built._given_start_time, built._placed)
    Rechecking.armed = True
    with pytest.raises(RuntimeError, match=r"cannot be checked or placed while a model \(ElectricBoiler\) checks"):
        midnight_draw(model)
    after = (built._checked, built._given_start_time, built._placed)
    assert all(now is then for now, then in zip(after, state, strict=True))
    for device in (built.checked, built.placed):
        assert (device.eta0_stc, device.preheat_start_hour) == (0.8, 7.0)


@pytest.mark.parametrize("receiver", ["adapter", "given-proxy", "other-proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_the_base_check_through_any_alias_takes_the_models_result(adapter, receiver):
    """During a model's check the base check, called on the adapter or any proxy to it, reads nothing and takes
    the model's result."""
    from enex_analysis.dynamic_context import _SolarCollectorAdapter

    class Delegating(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose collector is a one-shot sample once armed, and whose ``check_ratings`` delegates the
        base check to an alias of itself in the model's call."""

        samples: Any = None
        seen: list[float]
        alias: Any

        @property
        def collector(self) -> Any:
            return self._own if self.samples is None else next(self.samples)

        @collector.setter
        def collector(self, value: Any) -> None:
            self._own = value

        def check_ratings(self) -> None:
            if self.samples is None:
                super().check_ratings()
                return
            _SolarCollectorAdapter.check_ratings(self.alias)
            self.seen.append(self.checked.eta0_stc)

    built = Delegating(SolarThermalCollector())
    given = weakref.proxy(built)
    built.alias = {"adapter": built, "given-proxy": given, "other-proxy": weakref.proxy(built, lambda _: None)}[
        receiver
    ]
    built.seen = []
    built.samples = iter([SolarThermalCollector(eta0_stc=0.8)])
    ElectricBoiler(subsystems={"outer": given}, **BASE)
    assert built.seen == [0.8]
    assert (built.checked.eta0_stc, built.placed.eta0_stc) == (0.8, 0.8)


@pytest.mark.parametrize("during", ["adapter-check", "number-conversion"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_model_built_or_checked_inside_another_models_check_is_refused(adapter, during):
    """Code a model's check runs (an adapter's ``check_ratings``, a number's conversion) cannot build or check a
    model, also one with the same adapter: the outer check fails naming both models (a conversion that raises is
    reported as the number's, with the refusal as its cause), and the adapter keeps its check and placement from
    before."""

    class Nesting(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed ``check_ratings`` builds an inner model with itself."""

        armed = False

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                ElectricBoiler(subsystems={"inner": self}, **BASE)

    class Nested(float):
        """A number whose conversion checks the model again."""

        def __float__(self) -> float:
            model.validate_configuration()
            return super().__float__()

    built = Nesting(rated_window(0.8, 7.0))
    model = ElectricBoiler(subsystems={"east": built}, **BASE)
    state = (built._checked, built._given_start_time, built._placed)
    if during == "adapter-check":
        Nesting.armed = True
    else:
        model.heater_capacity = Nested(model.heater_capacity)
    expected = RuntimeError if during == "adapter-check" else ValueError
    with pytest.raises(expected) as raised:
        model.validate_configuration()
    refusal = raised.value if during == "adapter-check" else raised.value.__cause__
    message = {  # another model, or the model itself, which its check has claimed
        "adapter-check": "ElectricBoiler cannot be checked or run while a model (ElectricBoiler) checks its configuration",
        "number-conversion": "ElectricBoiler cannot be checked or run while it checks its configuration: check or run",
    }[during]
    assert isinstance(refusal, RuntimeError) and str(refusal).startswith(message)
    after = (built._checked, built._given_start_time, built._placed)
    assert all(now is then for now, then in zip(after, state, strict=True))


def rated_window(eta: float, start_hour: float) -> SolarThermalCollector:
    """A collector of efficiency ``eta`` whose preheat window opens at ``start_hour`` and closes at 20 h."""
    return SolarThermalCollector(eta0_stc=eta, preheat_start_hour=start_hour, preheat_end_hour=20.0)


def midnight_draw(model: ElectricBoiler) -> pd.DataFrame:
    """One 600 s step from midnight with a draw, so a window open at 0 h puts the collector in line."""
    frame: pd.DataFrame = model.analyze_dynamic(
        600, 600, 45.0, [("00:00", "24:00", 0.5)], [20.0], I_DN_schedule=[900.0], I_dH_schedule=[100.0]
    )
    return frame


def tried(call: Callable[[], object]) -> str:
    """``"refused"`` if ``call`` raises the error refusing to check or place an adapter while a model checks its
    configuration or runs, else ``"done"``."""
    try:
        call()
    except RuntimeError as error:
        if "cannot be checked or placed while a model" not in str(error):
            raise
        return "refused"
    return "done"


@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_run_reads_the_models_placement_whatever_releasing_the_checks_copy_runs(adapter, wrap):
    """A finalizer of the copy the base check took in the model's call, run when the model lets go of it as it sets
    its result, gives the adapter a new collector and tries to check it: the check is refused, and the run uses the
    model's own check and placement alone."""
    ran: list[str] = []

    class Finalizing(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed ``check_ratings`` checks a new collector when the copy it was handed is freed."""

        armed = False
        collector: Any
        checked: Any

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                weakref.finalize(self.checked, self.refresh)

        def refresh(self) -> None:
            self.collector = rated_window(0.6, 0.0)
            ran.append(tried(self.check_ratings))

    built = Finalizing(rated_window(0.8, 7.0))
    model = ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)
    Finalizing.armed = True
    got = midnight_draw(model)
    assert ran == ["refused"]
    for device in (built.checked, built.placed):  # the finalizer could not replace the model's result
        assert (device.eta0_stc, device.preheat_start_hour) == (0.8, 7.0)
    fresh = ElectricBoiler(subsystems={"east": adapter(rated_window(0.8, 7.0))}, **BASE)
    pd.testing.assert_frame_equal(got, midnight_draw(fresh), check_exact=True)


@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_rejection_whose_message_checks_the_adapter_leaves_it_as_it_was(adapter, wrap):
    """An adapter's own check rejects the model's build with an error whose message, made when the model names the
    subsystem in it, tries to check a new collector through the base method: that check is refused, and the adapter
    still ends with its three objects from before the build, which the model sets back after the message is made."""
    made: list[str] = []

    class Refusal(ValueError):
        """An error whose message checks the adapter."""

        def __str__(self) -> str:
            made.append(tried(partial(adapter.check_ratings, receiver)))
            return "rejected by the adapter's own rule"

    class Rejecting(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed check rejects the build."""

        armed = False

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                raise Refusal()

    built = Rejecting(rated_window(0.6, 7.0))
    receiver = wrap(built)
    state = (built._checked, built._given_start_time, built._placed)
    built.collector = rated_window(0.7, 1.0)
    Rejecting.armed = True
    with pytest.raises(ValueError, match="subsystem 'east': rejected by the adapter's own rule"):
        ElectricBoiler(subsystems={"east": receiver}, **BASE)
    assert made == ["refused"]
    after = (built._checked, built._given_start_time, built._placed)
    assert all(now is then for now, then in zip(after, state, strict=True))
    assert built.checked.eta0_stc == 0.6


@pytest.mark.parametrize("action", ["check", "place"])
@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_an_adapter_that_rejects_the_build_is_set_back_with_every_other(adapter, wrap, action):
    """Two adapters: the first passes its check and sets a finalizer on the copy it was handed, the second rejects
    its own check.  The finalizer, run when the failed build lets go of the first adapter's objects, tries to check
    or place the second adapter and is refused; the second still ends with its three objects from before the build
    (it was never placed, so it stays unplaced)."""
    import gc

    from enex_analysis.solar_site import MissingSolarClockError, SolarClock

    day = SolarClock.require(DAY["site"], DAY["start_time"], "test")
    ran: list[str] = []

    class Earlier(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed check sets a finalizer on the copy it was handed."""

        armed = False
        checked: Any

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                weakref.finalize(self.checked, release)

    class Later(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed check rejects the build."""

        armed = False

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                raise ValueError("rejected by the adapter's own rule")

    def release() -> None:
        call = partial(adapter.check_ratings, target) if action == "check" else partial(adapter.bind_clock, target, day)
        ran.append(tried(call))

    earlier, later = Earlier(rated_window(0.8, 5.0)), Later(rated_window(0.6, 7.0))
    target = wrap(later)
    state = (later._checked, later._given_start_time, later._placed)
    later.collector = rated_window(0.7, 1.0)
    Earlier.armed = Later.armed = True
    with pytest.raises(ValueError, match="subsystem 'west': rejected by the adapter's own rule"):
        ElectricBoiler(subsystems={"east": wrap(earlier), "west": target}, **BASE)
    gc.collect()
    assert ran == ["refused"]
    after = (later._checked, later._given_start_time, later._placed)
    assert all(now is then for now, then in zip(after, state, strict=True))
    assert later.checked.eta0_stc == 0.6
    with pytest.raises(MissingSolarClockError):
        _ = later.placed


@pytest.mark.parametrize("rejects", ["after-check", "after-check-with-finalizer", "reading-collector"])
@pytest.mark.parametrize("before", ["unplaced", "placed"])
@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_build_the_adapter_rejects_leaves_its_check_and_placement_as_they_were(adapter, wrap, before, rejects):
    """A build the adapter's own code rejects leaves its checked copy, given start time and placement as they
    were: an unplaced adapter stays unplaced, a placed one keeps its own placement.  The code may raise after the
    base check in the model's call, also after arranging for the copy it was handed to check the adapter again
    when let go of (a finalizer, which the model then refuses as it sets the adapter back), or when the model reads
    its collector, after trying to check and place the adapter itself (refused too)."""
    from enex_analysis.solar_site import MissingSolarClockError, SolarClock

    day = SolarClock.require(DAY["site"], DAY["start_time"], "test")
    ran: list[str] = []

    class Rejecting(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed code rejects the collector (see the test's ``rejects``)."""

        armed = False
        placed: Any

        @property
        def collector(self) -> Any:
            if type(self).armed and rejects == "reading-collector":
                type(self).armed = False
                ran.extend([tried(self.check_ratings), tried(partial(self.bind_clock, day))])
                raise ValueError("rejected by the adapter's own rule")
            return self._own

        @collector.setter
        def collector(self, value: Any) -> None:
            self._own = value

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed and rejects.startswith("after-check"):
                type(self).armed = False
                if rejects == "after-check-with-finalizer":
                    weakref.finalize(self.checked, self.recheck)
                raise ValueError("rejected by the adapter's own rule")

        def recheck(self) -> None:
            ran.append(tried(self.check_ratings))

    built = Rejecting(SolarThermalCollector(eta0_stc=0.6))
    if before == "placed":
        built.bind_clock(day)
    state = (built._checked, built._given_start_time, built._placed)
    built.collector = SolarThermalCollector(eta0_stc=0.8)
    Rejecting.armed = True
    with pytest.raises(ValueError, match="rejected by the adapter's own rule"):
        ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)
    assert (
        ran
        == {"after-check": [], "after-check-with-finalizer": ["refused"], "reading-collector": ["refused"] * 2}[rejects]
    )
    after = (built._checked, built._given_start_time, built._placed)
    assert all(now is then for now, then in zip(after, state, strict=True))
    if before == "placed":
        assert (built.checked.eta0_stc, built.placed.eta0_stc) == (0.6, 0.6)
        assert built.placed.utc_offset_h == DAY["site"].utc_offset_h
    else:
        with pytest.raises(MissingSolarClockError):
            _ = built.placed


@pytest.mark.parametrize("fails", ["next-device", "second-collector", "same-adapter-twice"])
@pytest.mark.parametrize("before", ["unplaced", "placed"])
@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_build_that_fails_after_a_collector_leaves_every_collector_as_it_was(adapter, wrap, before, fails):
    """A model's build that fails after checking a collector adapter, at a later device or at the registration of
    its names (a second collector, or the same adapter given twice), leaves the checked copy, given start time and
    placement of every collector adapter it checked as they were: an unplaced adapter stays unplaced, a placed one
    keeps its own placement."""
    from enex_analysis.solar_site import MissingSolarClockError, SolarClock

    day = SolarClock.require(DAY["site"], DAY["start_time"], "test")
    built = adapter(SolarThermalCollector(eta0_stc=0.6))
    if before == "placed":
        built.bind_clock(day)
    state = (built._checked, built._given_start_time, built._placed)
    built.collector = SolarThermalCollector(eta0_stc=0.8)
    other = adapter(SolarThermalCollector(eta0_stc=0.7))
    later = {"next-device": object(), "second-collector": wrap(other), "same-adapter-twice": wrap(built)}[fails]
    error, match = (TypeError, "subsystem 'west'") if fails == "next-device" else (ValueError, "are both a")
    with pytest.raises(error, match=match):
        ElectricBoiler(subsystems={"east": wrap(built), "west": later}, **BASE)
    after = (built._checked, built._given_start_time, built._placed)
    assert all(now is then for now, then in zip(after, state, strict=True))
    if before == "placed":
        assert (built.checked.eta0_stc, built.placed.eta0_stc) == (0.6, 0.6)
        assert built.placed.utc_offset_h == DAY["site"].utc_offset_h
    else:
        with pytest.raises(MissingSolarClockError):
            _ = built.placed
    assert other.checked.eta0_stc == 0.7
    with pytest.raises(MissingSolarClockError):
        _ = other.placed


@pytest.mark.parametrize("fails", ["registration", "second-check"])
@pytest.mark.parametrize("before", ["unplaced", "placed"])
@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_an_adapter_given_twice_to_a_failed_build_is_set_back_whatever_its_first_checks_copy_runs(
    adapter, wrap, before, fails
):
    """An adapter given twice to one model is checked twice, and the build fails: the registration rejects the
    second entry, or the adapter's own code rejects its second check.  A finalizer of the copy its first check took,
    which tries to check a new collector and place the adapter when let go of, runs before the model sets the
    adapter back (the model lets go of that copy, which it took as the adapter's state before the second check,
    first) and is refused: the adapter keeps its three objects from before the build."""
    import gc

    from enex_analysis.solar_site import SolarClock

    day = SolarClock.require(DAY["site"], DAY["start_time"], "test")
    ran: list[str] = []

    class Finalizing(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed check sets a finalizer on the copy it was handed."""

        armed = 0
        collector: Any
        checked: Any

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed == 2:
                type(self).armed = 1 if fails == "second-check" else 0
                weakref.finalize(self.checked, self.refresh)
            elif type(self).armed == 1:
                type(self).armed = 0
                raise ValueError("rejected by the adapter's own rule")

        def refresh(self) -> None:
            self.collector = SolarThermalCollector(eta0_stc=0.6)
            ran.append(tried(self.check_and_place))

        def check_and_place(self) -> None:
            self.check_ratings()
            self.bind_clock(day)

    built = Finalizing(SolarThermalCollector(eta0_stc=0.6))
    if before == "placed":
        built.bind_clock(day)
    state = (built._checked, built._given_start_time, built._placed)
    built.collector = SolarThermalCollector(eta0_stc=0.8)
    Finalizing.armed = 2
    with pytest.raises(ValueError, match="are both a" if fails == "registration" else "the adapter's own rule"):
        ElectricBoiler(subsystems={"east": wrap(built), "west": wrap(built)}, **BASE)
    gc.collect()
    assert ran == ["refused"]
    after = (built._checked, built._given_start_time, built._placed)
    assert all(now is then for now, then in zip(after, state, strict=True))


@pytest.mark.parametrize("change", ["hour", "hour-and-efficiency"])
@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_run_keeps_the_models_result_whatever_the_adapter_changes_of_what_it_sees(adapter, wrap, change):
    """What the adapter's own code sees in the model's call (its collector, checked copy and placement), changed
    in place to a window opening at midnight, or also to an efficiency TMHP rejects, changes no object the model
    keeps: the run uses the model's own check and placement."""

    class Changing(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed check changes in place every collector object it can reach."""

        armed = False
        seen: list[Any]
        collector: Any
        checked: Any
        placed: Any

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                self.seen = [self.collector, self.checked, self.placed]
                for device in self.seen:
                    device.preheat_start_hour = 0.0
                    if change == "hour-and-efficiency":
                        device.eta0_stc = 2.0

    built = Changing(rated_window(0.8, 7.0))
    model = ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)
    Changing.armed = True
    got = midnight_draw(model)
    assert all(device.preheat_start_hour == 0.0 for device in built.seen)
    for device in (built.checked, built.placed):
        assert (device.eta0_stc, device.preheat_start_hour) == (0.8, 7.0)
    fresh = ElectricBoiler(subsystems={"east": adapter(rated_window(0.8, 7.0))}, **BASE)
    pd.testing.assert_frame_equal(got, midnight_draw(fresh), check_exact=True)


@pytest.mark.parametrize("tries", ["check", "place"])
@pytest.mark.parametrize("build", ["succeeds", "adapter-rejects", "later-device-fails"])
@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_check_or_placement_tried_while_a_model_sets_the_adapter_is_refused(adapter, wrap, build, tries):
    """Code that letting go of an object runs (a finalizer) while a model sets an adapter's checked copy, given
    start time and placement, to its result or, after a failed build, back to the three from before, cannot check
    or place the adapter.  Each such callback is refused, so none makes a copy whose own finalizer would replace the
    state the model set once it is let go of in turn, and the adapter is checked as usual after the build."""
    from enex_analysis.dynamic_context import _MODEL_WORK
    from enex_analysis.solar_site import MissingSolarClockError, SolarClock

    day = SolarClock.require(DAY["site"], DAY["start_time"], "test")
    outcomes: list[str] = []

    class Rechecking(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed checks each set a finalizer on the copy they were handed; the finalizer gives the
        adapter a new collector and checks it (which would set a further finalizer) or places the adapter.  The
        first armed check may reject the build."""

        remaining = 0
        collector: Any
        checked: Any

        def check_ratings(self) -> None:
            super().check_ratings()
            if self.remaining:
                self.remaining -= 1
                weakref.finalize(self.checked, self.refresh)
                if build == "adapter-rejects" and self.remaining == 1:
                    raise ValueError("rejected by the adapter's own rule")

        def refresh(self) -> None:
            self.collector = rated_window(0.7, 1.0)
            outcomes.append(tried(self.check_ratings if tries == "check" else partial(self.bind_clock, day)))

    built = Rechecking(rated_window(0.6, 7.0))
    state = (built._checked, built._given_start_time, built._placed)
    built.collector = rated_window(0.8, 5.0)
    built.remaining = 2
    subsystems = {"east": wrap(built)} | ({"west": object()} if build == "later-device-fails" else {})
    if build == "succeeds":
        ElectricBoiler(subsystems=subsystems, **BASE)
    else:
        error, match = (ValueError, "the adapter's own rule") if build == "adapter-rejects" else (TypeError, "'west'")
        with pytest.raises(error, match=match):
            ElectricBoiler(subsystems=subsystems, **BASE)
    assert outcomes == ["refused"]
    assert (_MODEL_WORK.checking, _MODEL_WORK.adapter, _MODEL_WORK.constructing) == (None, None, ())
    if build == "succeeds":
        for device in (built.checked, built.placed):
            assert (device.eta0_stc, device.preheat_start_hour) == (0.8, 5.0)
    else:
        after = (built._checked, built._given_start_time, built._placed)
        assert all(now is then for now, then in zip(after, state, strict=True))
        with pytest.raises(MissingSolarClockError):
            _ = built.placed
    built.remaining = 0
    built.check_ratings()
    built.bind_clock(day)
    assert (built.checked.eta0_stc, built.placed.eta0_stc) == (0.7, 0.7)


class CallableAdapters:
    """Callable subclasses of the two collector adapters, whose weak proxies are callable proxies."""

    class TankLoop(SolarCollectorTankLoop):
        def __call__(self) -> None:
            """Nothing: a callable adapter."""

    class MainsPreheat(SolarCollectorMainsPreheat):
        def __call__(self) -> None:
            """Nothing: a callable adapter."""


@pytest.mark.parametrize("proxy", ["proxy", "callable-proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_the_base_check_and_placement_called_on_a_proxy_follow_the_adapter_it_refers_to(adapter, proxy):
    """The base ``check_ratings`` and ``bind_clock`` called with a weak proxy as their receiver (a plain or a
    callable proxy) check and place the adapter it refers to by that adapter's class, as on the adapter itself: a
    mains-preheat placement carries no pump power, and a pump power set on a mains-preheat collector is rejected."""
    from enex_analysis.solar_site import SolarClock

    day = SolarClock.require(DAY["site"], DAY["start_time"], "test")
    mains = adapter is SolarCollectorMainsPreheat
    kind = {"proxy": adapter, "callable-proxy": CallableAdapters.MainsPreheat if mains else CallableAdapters.TankLoop}
    behind, itself = kind[proxy](rated_window(0.8, 7.0)), adapter(rated_window(0.8, 7.0))
    receiver = weakref.proxy(behind)
    assert type(receiver) is (weakref.ProxyType if proxy == "proxy" else weakref.CallableProxyType)
    adapter.bind_clock(receiver, day)
    itself.bind_clock(day)
    assert behind.placed.E_stc_pump == itself.placed.E_stc_pump == (0.0 if mains else 50.0)
    for built in (behind, itself):
        built.collector.E_stc_pump = 70.0
    checks = (partial(adapter.check_ratings, receiver), itself.check_ratings)
    if mains:
        for check in checks:
            with pytest.raises(ValueError, match="E_stc_pump = 70.0 has no effect in the mains-preheat placement"):
                check()
    else:
        for check in checks:
            check()
        assert behind.checked.E_stc_pump == itself.checked.E_stc_pump == 70.0


@pytest.mark.parametrize("method", ["check", "place"])
def test_the_base_check_and_placement_reject_a_proxy_whose_adapter_cannot_be_established(method):
    """Called with a weak proxy whose adapter hands back none of the methods that identify it, the base check and
    placement raise a named ``TypeError`` and leave the adapter as it was, instead of applying the rules of a class
    the proxy only claims."""
    from enex_analysis.dynamic_context import _IDENTIFYING_METHODS
    from enex_analysis.solar_site import SolarClock

    day = SolarClock.require(DAY["site"], DAY["start_time"], "test")

    class Hiding(SolarCollectorMainsPreheat):
        """A mains-preheat adapter that, once hiding, hands back none of the identifying methods."""

        hiding = False

        def __getattribute__(self, name: str) -> Any:
            if type(self).hiding and name in _IDENTIFYING_METHODS:
                raise AttributeError(name)
            return super().__getattribute__(name)

    built = Hiding(rated_window(0.8, 7.0))
    state = (built._checked, built._given_start_time, built._placed)
    receiver = weakref.proxy(built)
    call = (
        partial(SolarCollectorMainsPreheat.check_ratings, receiver)
        if method == "check"
        else partial(SolarCollectorMainsPreheat.bind_clock, receiver, day)
    )
    Hiding.hiding = True
    with pytest.raises(TypeError, match="stc is a weak proxy whose object hands back none of"):
        call()
    Hiding.hiding = False
    after = (built._checked, built._given_start_time, built._placed)
    assert all(now is then for now, then in zip(after, state, strict=True))


@pytest.mark.parametrize("method", ["check", "place"])
@pytest.mark.parametrize("kind", ["plain", "callable"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_the_base_check_and_placement_reject_an_expired_proxy_with_the_named_type_error(adapter, kind, method):
    """Called with a weak proxy whose adapter no longer exists, the base check and placement raise the documented
    ``TypeError``, naming the collector adapter (the proxy can no longer give the adapter's own name), instead of
    the proxy's ``ReferenceError``."""
    import gc

    from enex_analysis.solar_site import SolarClock

    day = SolarClock.require(DAY["site"], DAY["start_time"], "test")

    class CallableAdapter(adapter):  # type: ignore[valid-type, misc]
        """An adapter that can be called, so a weak proxy to it is a callable proxy."""

        def __call__(self) -> None:
            """Do nothing."""

    built = (CallableAdapter if kind == "callable" else adapter)(rated_window(0.8, 7.0))
    receiver = weakref.proxy(built)
    del built
    gc.collect()
    with pytest.raises(ReferenceError):
        _ = receiver.collector
    call = partial(adapter.check_ratings, receiver) if method == "check" else partial(adapter.bind_clock, receiver, day)
    with pytest.raises(TypeError, match="the collector adapter is a weak proxy whose object hands back none of"):
        call()


class FloatKind(type):
    """A metaclass whose classes compare equal to ``float`` without being ``float``."""

    def __eq__(cls, other: object) -> bool:
        return other is float or cls is other

    __hash__ = type.__hash__


class Reading(float, metaclass=FloatKind):
    """A live reading: a ``float`` whose conversion and products follow its ``current`` value."""

    current: float

    def __new__(cls, value: float) -> Reading:
        reading = super().__new__(cls, value)
        reading.current = value
        return reading

    def __float__(self) -> float:
        return self.current

    def __mul__(self, other: Any) -> Any:
        return self.current * other

    def __rmul__(self, other: Any) -> Any:
        return other * self.current


@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_number_whose_type_only_compares_equal_to_float_is_stored_as_its_float(adapter, wrap):
    """A collector number whose type compares equal to ``float`` without being it is stored on the checked copy as
    its Python float, like any number that is not a plain ``float`` or ``int``: the run computes with the value
    checked, even when the user's reading changes after the model's check."""

    class Changing(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed check changes the reading its collector holds."""

        armed = False
        collector: Any

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                self.collector.eta0_stc.current = 0.6

    reading = Reading(0.8)
    assert Reading in (float, int)  # a membership test compares types by equality
    built = Changing(rated_window(reading, 0.0))
    model = ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)
    Changing.armed = True
    got = midnight_draw(model)
    assert built.collector.eta0_stc is reading and reading.current == 0.6
    for device in (built.checked, built.placed):
        assert type(device.eta0_stc) is float and device.eta0_stc == 0.8
    fresh = ElectricBoiler(subsystems={"east": adapter(rated_window(0.8, 0.0))}, **BASE)
    pd.testing.assert_frame_equal(got, midnight_draw(fresh), check_exact=True)
    changed = ElectricBoiler(subsystems={"east": adapter(rated_window(0.6, 0.0))}, **BASE)
    assert not got.equals(midnight_draw(changed))


def refusal_of_setting(raised: pytest.ExceptionInfo[ValueError]) -> str:
    """The refusal to set a model's setting that a number's conversion met, which its ``ValueError`` holds as cause."""
    cause = raised.value.__cause__
    assert isinstance(cause, RuntimeError)
    return str(cause)


@pytest.mark.parametrize("swapped_in", ["PhotovoltaicSystem", "subclass"])
def test_a_pv_array_that_code_the_check_runs_gives_the_model_is_refused(swapped_in):
    """A PV number whose conversion tries to give the model another PV array during the model's check is refused,
    naming ``pv``: the conversion fails (the number's error holds the refusal as its cause) and the model keeps its
    array, which a check with a plain number passes; set outside a check, the other array is checked (a subclass of
    TMHP's class is then rejected)."""

    class Derived(PhotovoltaicSystem):
        """A subclass of TMHP's PV class, which the models reject."""

    first = PhotovoltaicSystem(eta_pv=0.2)
    second = (Derived if swapped_in == "subclass" else PhotovoltaicSystem)(eta_pv=0.1)
    model = EB_PV_ESS(pv=first, **BASE)

    class Swapping(float):
        """A number whose conversion gives the model the second PV array."""

        def __float__(self) -> float:
            model.pv = second
            return super().__float__()

    first.eta_pv = Swapping(0.2)
    with pytest.raises(ValueError, match=r"^pv\.eta_pv must be a real number float\(\) can convert") as raised:
        one_sunny_minute(model)
    assert refusal_of_setting(raised).startswith("EB_PV_ESS.pv cannot be set while the model checks its configuration")
    assert model.pv is first
    first.eta_pv = 0.2
    model.validate_configuration()
    model.pv = second
    if swapped_in == "subclass":
        with pytest.raises(TypeError, match="pv must be TMHP's PhotovoltaicSystem itself"):
            model.validate_configuration()
    else:
        model.validate_configuration()
        assert model._pv_placed.eta_pv == 0.1


def test_a_battery_that_code_the_check_runs_gives_the_model_is_refused():
    """A battery number whose conversion tries to give the model another battery during the model's check is
    refused, naming ``ess``: the conversion fails, the model keeps its battery, and neither battery changes."""
    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    first, second = EnergyStorageSystem(SOC_init=0.5), EnergyStorageSystem(SOC_init=0.9)
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=first, **BASE)

    class Swapping(float):
        """A number whose conversion gives the model the second battery."""

        def __float__(self) -> float:
            model.ess = second
            return super().__float__()

    first.SOC_init = Swapping(0.5)
    before = (first.SOC_ess, second.SOC_ess)
    with pytest.raises(ValueError, match=r"^ess\.SOC_init must be a real number float\(\) can convert") as raised:
        one_sunny_minute(model)
    assert refusal_of_setting(raised).startswith("EB_PV_ESS.ess cannot be set while the model checks its configuration")
    assert model.ess is first and (first.SOC_ess, second.SOC_ess) == before


@pytest.mark.parametrize(
    "again",
    [
        "validate",
        "steady",
        "dynamic",
        "validate-in-another-thread",
        "other-model",
        "own-adapter-check",
        "own-adapter-place",
        "other-adapter-check",
    ],
)
def test_code_a_run_calls_cannot_check_or_run_a_model_or_check_or_place_an_adapter(again):
    """A device's ``step`` that checks or runs the running model again (also from another thread), builds another
    model, or checks or places a collector adapter, the model's own or another, is refused: the run's battery copy
    is not replaced by a new one at the state of charge it started from (which would let the battery supply the
    same energy twice), the run reads one placement, and it computes as a run without the call."""
    from enex_analysis.solar_site import SolarClock
    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    clock = SolarClock.require(BASE["site"], BASE["start_time"], "test")
    outcomes: list[str] = []
    own, other = SolarCollectorTankLoop(rated_window(0.8, 0.0)), SolarCollectorTankLoop(rated_window(0.6, 0.0))

    def validate_in_another_thread() -> None:
        errors: list[RuntimeError] = []

        def check() -> None:
            try:
                model.validate_configuration()
            except RuntimeError as error:
                errors.append(error)

        thread = threading.Thread(target=check)
        thread.start()
        thread.join()
        if errors:
            raise errors[0]

    calls: dict[str, Callable[[], object]] = {
        "validate": lambda: model.validate_configuration(),
        "steady": lambda: model.analyze_steady(45.0, 20.0, 1000.0),
        "dynamic": lambda: run(model),
        "validate-in-another-thread": validate_in_another_thread,
        "other-model": lambda: ElectricBoiler(**BASE),
        "own-adapter-check": own.check_ratings,
        "own-adapter-place": partial(own.bind_clock, clock),
        "other-adapter-check": other.check_ratings,
    }

    class Load:
        """A device drawing 3 kW whose first step from 600 s on makes the call (when ``calling``)."""

        def __init__(self, calling: bool) -> None:
            self.calling = calling

        def step(self, ctx: Any, ctrl: Any, dt: float, T_tank_w_in_K: float) -> dict:
            if self.calling and ctx.current_time_s >= 600 and not outcomes:
                own.collector, other.collector = rated_window(0.5, 0.0), rated_window(0.5, 0.0)
                try:
                    calls[again]()
                except RuntimeError as error:
                    outcomes.append(str(error))
                else:
                    outcomes.append("done")
            return {"E_subsystem": 3000.0, "Q_contribution": 3000.0}

    def built(calling: bool) -> EB_PV_ESS:
        collector = own if calling else SolarCollectorTankLoop(rated_window(0.8, 0.0))
        return EB_PV_ESS(
            pv=PhotovoltaicSystem(),
            ess=EnergyStorageSystem(SOC_init=0.5),
            subsystems={"load": Load(calling), "east": collector},
            **BASE,
        )

    def run(model: EB_PV_ESS) -> pd.DataFrame:
        frame: pd.DataFrame = model.analyze_dynamic(
            1200,
            600,
            55.0,
            [("00:00", "24:00", 0.5)],
            [20.0, 20.0],
            I_DN_schedule=[800.0] * 2,
            I_dH_schedule=[100.0] * 2,
        )
        return frame

    model = built(calling=True)
    got = run(model)
    assert len(outcomes) == 1 and outcomes[0] != "done"
    busy = "it runs" if again in ("validate", "steady", "dynamic", "validate-in-another-thread") else "EB_PV_ESS"
    assert busy in outcomes[0]
    pd.testing.assert_frame_equal(got, run(built(calling=False)), check_exact=True)
    assert (own.checked.eta0_stc, own.placed.eta0_stc, other.checked.eta0_stc) == (0.8, 0.8, 0.6)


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
    with pytest.raises(TypeError, match=f"{name} has its own {method} over its class's method"):
        one_sunny_minute(model)
    assert vars(device) == before
    delattr(device, method)
    one_sunny_minute(model)
    assert device.SOC_ess == 0.5 if name == "ess" else True


@pytest.mark.parametrize("setting", ["eta_inv", "T_inv_K", "heater_capacity"])
def test_a_model_setting_that_code_the_check_runs_sets_is_refused(setting):
    """A PV number whose conversion, run as the model checks its devices after its own settings, tries to set one of
    those settings (the inverter's efficiency or temperature, the heater's capacity) is refused, naming it: the check
    fails instead of leaving the run a value it did not check, and the setting keeps its value."""
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), **BASE)
    kept = getattr(model, setting)
    value = {"eta_inv": 0.5, "T_inv_K": 300.0, "heater_capacity": 500.0}[setting]

    class Setting(float):
        """A number whose conversion sets the model's setting."""

        def __float__(self) -> float:
            setattr(model, setting, value)
            return super().__float__()

    model.pv.latitude = Setting(model.pv.latitude)
    with pytest.raises(ValueError, match="^pv latitude must be a real number") as raised:
        one_sunny_minute(model)
    refusal = refusal_of_setting(raised)
    assert refusal.startswith(f"EB_PV_ESS.{setting} cannot be set while the model checks its configuration")
    assert getattr(model, setting) is kept


@pytest.mark.parametrize("how", ["set", "delete"])
@pytest.mark.parametrize("setting", ["heater_capacity", "eta_inv"])
@pytest.mark.parametrize("during", ["run", "steady-snapshot"])
def test_a_model_setting_that_code_a_run_or_snapshot_calls_sets_is_refused(during, setting, how):
    """A device's ``step`` during a run, or an input's conversion during a steady snapshot, that tries to set or
    delete one of the model's settings is refused, naming the setting, instead of putting a value the check never
    saw in the result (also if it would set the value back later): the run publishes nothing, and the setting keeps
    its value."""
    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    value = {"heater_capacity": 500.0, "eta_inv": 0.5}[setting]
    armed: list[bool] = []

    def change() -> None:
        if how == "set":
            setattr(model, setting, value)
        else:
            delattr(model, setting)

    class Load:
        """A device drawing 3 kW whose first step from 600 s on sets the setting, once armed."""

        def step(self, ctx: Any, ctrl: Any, dt: float, T_tank_w_in_K: float) -> dict:
            if armed and ctx.current_time_s >= 600:
                armed.clear()
                change()
            return {"E_subsystem": 3000.0, "Q_contribution": 3000.0}

    class Setting(float):
        """A tank temperature whose conversion sets the setting."""

        def __float__(self) -> float:
            change()
            return super().__float__()

    def run() -> pd.DataFrame:
        frame: pd.DataFrame = model.analyze_dynamic(
            1200,
            600,
            55.0,
            [("00:00", "24:00", 0.5)],
            [20.0, 20.0],
            I_DN_schedule=[800.0] * 2,
            I_dH_schedule=[100.0] * 2,
        )
        return frame

    model = EB_PV_ESS(
        pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), subsystems={"load": Load()}, **BASE
    )
    kept = getattr(model, setting)
    run()
    published = (model.pieces, model.time)
    if during == "run":
        armed.append(True)
        with pytest.raises(RuntimeError, match=f"^EB_PV_ESS.{setting} cannot be set while the model runs "):
            run()
    else:
        with pytest.raises(ValueError, match="^T_tank_w must be a real number") as raised:
            model.analyze_steady(Setting(45.0), 20.0, 1000.0)
        refusal = refusal_of_setting(raised)
        assert refusal.startswith(f"EB_PV_ESS.{setting} cannot be set while the model takes its steady snapshot")
    assert model.pieces is published[0] and model.time is published[1]
    assert getattr(model, setting) is kept


class Gate(float):
    """A number whose first conversion signals ``waiting`` and waits until the test sets ``go``."""

    armed: bool
    waiting: threading.Event
    go: threading.Event

    def __new__(cls, value: float) -> Gate:
        gate = super().__new__(cls, value)
        gate.armed, gate.waiting, gate.go = True, threading.Event(), threading.Event()
        return gate

    def __float__(self) -> float:
        if self.armed:
            self.armed = False
            self.waiting.set()
            assert self.go.wait(10)
        return super().__float__()


def in_thread(work: Callable[[], object]) -> tuple[threading.Thread, list[object]]:
    """Start ``work`` in a new thread; the list gets its result, or the exception it raised."""
    outcome: list[object] = []

    def target() -> None:
        try:
            outcome.append(work())
        except Exception as error:  # reported by the test that reads the outcome
            outcome.append(error)

    thread = threading.Thread(target=target)
    thread.start()
    return thread, outcome


def same_result(got: object, expected: object) -> bool:
    """Whether two results of a check (``None``), a steady snapshot (a dict or a frame) or a run are the same."""
    if isinstance(got, pd.DataFrame) and isinstance(expected, pd.DataFrame):
        return bool(got.equals(expected))
    if isinstance(got, dict) and isinstance(expected, dict):
        return bool(pd.Series(got, dtype=object).equals(pd.Series(expected, dtype=object)))
    return got is None and expected is None


@pytest.mark.parametrize("attempt", ["validate", "steady", "dynamic", "set", "delete"])
@pytest.mark.parametrize("work", ["validate", "steady", "dynamic"])
def test_another_thread_cannot_check_run_or_set_a_model_a_thread_works_on(work, attempt):
    """While one thread checks a model, or runs or snapshots it (here waiting inside the conversion of a number its
    check stores), another thread can neither check, run nor snapshot the model nor set or delete a setting: each is
    refused, saying the model works in another thread, and the first thread's work ends as it would alone."""

    def works(model: ElectricBoiler) -> dict[str, Callable[[], object]]:
        return {
            "validate": model.validate_configuration,
            "steady": lambda: model.analyze_steady(45.0, 20.0, 1000.0),
            "dynamic": lambda: model.analyze_dynamic(60, 60, 45.0, [("00:00", "24:00", 0.5)], [20.0]),
        }

    expected = works(ElectricBoiler(**BASE))[work]()
    model = ElectricBoiler(**BASE)
    attempts = {
        **works(model),
        "set": lambda: setattr(model, "T_sup_w", 10.0),
        "delete": lambda: delattr(model, "T_sup_w"),
    }
    gate = Gate(model.heater_capacity)
    model.heater_capacity = gate
    worker, outcome = in_thread(works(model)[work])
    try:
        assert gate.waiting.wait(10)
        with pytest.raises(RuntimeError) as raised:
            attempts[attempt]()
    finally:
        gate.go.set()
        worker.join(10)
    refused = (
        "ElectricBoiler.T_sup_w cannot be set while the model checks its configuration in another thread"
        if attempt in ("set", "delete")
        else "ElectricBoiler cannot be checked or run while it checks its configuration in another thread"
    )
    assert str(raised.value).startswith(refused)
    assert not worker.is_alive() and len(outcome) == 1 and same_result(outcome[0], expected), outcome
    assert model.T_sup_w == 15.0 and type(model.heater_capacity) is float


@pytest.mark.parametrize("work", ["validate", "steady", "dynamic"])
def test_a_model_is_not_checked_or_run_while_another_thread_sets_one_of_its_settings(work):
    """A setting on its way in from another thread (here a gas model's makeup temperature, whose setter converts
    the value before it writes the model's private makeup) keeps the model from being checked, run or snapshotted:
    the work is refused instead of starting with a value that lands while it works; once the value is in, the next
    work uses it."""

    def works(model: GasBoilerTank) -> dict[str, Callable[[], object]]:
        return {
            "validate": model.validate_configuration,
            "steady": lambda: model.analyze_steady(45.0, 20.0, 1000.0),
            "dynamic": lambda: model.analyze_dynamic(60, 60, 45.0, [("00:00", "24:00", 0.5)], [20.0]),
        }

    model = GasBoilerTank(dV_mix_w_out_max=1e-4, **noon_sun_clock())
    makeup = model.T_sup_w_K + 5.0
    reference = GasBoilerTank(dV_mix_w_out_max=1e-4, **noon_sun_clock())
    reference.T_tank_w_in_K = makeup
    gate = Gate(makeup)
    setter, outcome = in_thread(lambda: setattr(model, "T_tank_w_in_K", gate))
    try:
        assert gate.waiting.wait(10)
        with pytest.raises(RuntimeError, match="^GasBoilerTank cannot be checked or run while one of its settings is "):
            works(model)[work]()
    finally:
        gate.go.set()
        setter.join(10)
    assert not setter.is_alive() and outcome == [None]
    assert model.T_tank_w_in_K == makeup
    assert same_result(works(model)[work](), works(reference)[work]())


class Saving:
    """A device whose first step saves a copy of the model it runs in (``model``, by ``how``), and whose step from
    60 s on raises while the class is ``failing``; the class is found by name, so a pickle of the model holds it."""

    failing = False

    def __init__(self, how: str) -> None:
        self.how = how
        self.copies: list[ElectricBoiler] = []
        self.model: ElectricBoiler | None = None

    def step(self, ctx: Any, ctrl: Any, dt: float, T_tank_w_in_K: float) -> dict:
        if not self.copies:
            copier: dict[str, Callable[[Any], Any]] = {
                "copy": copy.copy,
                "deepcopy": copy.deepcopy,
                "pickle": lambda m: pickle.loads(pickle.dumps(m)),
            }
            self.copies.append(copier[self.how](self.model))
        if Saving.failing and ctx.current_time_s >= 60:
            raise RuntimeError("the device fails")
        return {"E_subsystem": 0.0, "Q_contribution": 0.0}


class SlottedBoiler(ElectricBoiler):
    """An electric boiler whose class keeps a value of its own in a slot."""

    __slots__ = ("tag",)


@pytest.mark.parametrize("kind", [ElectricBoiler, SlottedBoiler], ids=["plain", "slotted"])
@pytest.mark.parametrize("ends", ["succeeds", "fails"])
@pytest.mark.parametrize("how", ["copy", "deepcopy", "pickle"])
def test_a_copy_of_a_model_taken_during_its_run_is_free(how, ends, kind, monkeypatch):
    """A copy or pickle of a model that code its run calls takes is not claimed with it, whether the run then
    succeeds or fails: afterwards the copy can be checked, run and set like any model, and runs as the model does.
    Everything else of the model is copied, the values of a subclass's slots included."""

    def run(on: ElectricBoiler) -> pd.DataFrame:
        frame: pd.DataFrame = on.analyze_dynamic(120, 60, 45.0, [("00:00", "24:00", 0.5)], [20.0, 20.0])
        return frame

    device = Saving(how)
    model = kind(subsystems={"saving": device}, **BASE)
    if kind is SlottedBoiler:
        model.tag = "kept"
    device.model = model
    monkeypatch.setattr(Saving, "failing", ends == "fails")
    if ends == "fails":
        with pytest.raises(RuntimeError, match="^the device fails$"):
            run(model)
    else:
        run(model)
    monkeypatch.setattr(Saving, "failing", False)
    (twin,) = device.copies
    assert type(twin) is kind and getattr(twin, "tag", None) == ("kept" if kind is SlottedBoiler else None)
    twin.validate_configuration()
    pd.testing.assert_frame_equal(run(twin), run(model), check_exact=True)
    twin.heater_capacity = 2000.0
    assert twin.heater_capacity == 2000.0 and model.heater_capacity == 3000.0


@pytest.mark.parametrize(
    "change", ["set", "set-refill-rate-read-as-none", "delete"], ids=["set", "set-refill-rate", "delete"]
)
def test_a_number_whose_conversion_sets_or_deletes_another_model_number_fails_the_check(change):
    """A model number whose conversion sets or deletes another number of the same check, also the makeup rate a
    model without one holds as ``None``, is refused, naming the number it changes: the number's error holds the
    refusal as its cause, no number is stored and the other keeps its value."""
    model = ElectricBoiler(**BASE)
    model.tank_always_full = False  # a makeup rate would now be used, were it set
    target = "dV_tank_w_in_refill" if change == "set-refill-rate-read-as-none" else "heater_capacity"
    kept = getattr(model, target)

    class Setting(float):
        """A number whose conversion changes the other number."""

        def __float__(self) -> float:
            if change == "delete":
                delattr(model, target)
            else:
                setattr(model, target, 1e-4)
            return super().__float__()

    bound = Setting(60.0)
    model.T_tank_w_upper_bound = bound
    with pytest.raises(ValueError, match="^T_tank_w_upper_bound_C must be a real number") as raised:
        model.validate_configuration()
    refusal = refusal_of_setting(raised)
    assert refusal.startswith(f"ElectricBoiler.{target} cannot be set while the model checks its configuration")
    assert model.T_tank_w_upper_bound is bound and getattr(model, target) is kept


@pytest.mark.parametrize("change", ["set", "delete"])
def test_a_lamp_number_that_another_lamp_numbers_conversion_changes_fails_the_check(change):
    """A lamp number whose conversion sets or deletes another of the lamp's numbers fails the check, naming the
    number changed, and stores none of them: storing would replace the value set, keeping it would leave it
    unchecked."""
    lamp = UVLamp(lamp_watts=100.0, exposure_sec=60.0, period_sec=60.0)

    class Reading(float):
        """A number whose conversion changes the lamp's period."""

        def __float__(self) -> float:
            if change == "delete":
                del lamp.period_sec
            else:
                lamp.period_sec = 120.0
            return super().__float__()

    watts = Reading(100.0)
    lamp.lamp_watts = watts
    with pytest.raises(RuntimeError, match="^UV lamp period_sec changed while the numbers were checked"):
        ElectricBoiler(subsystems={"uv": lamp}, **BASE)
    assert lamp.lamp_watts is watts


class Computed:
    """An owner whose ``value`` a property computes at each read, from the readings given in turn."""

    def __init__(self, *readings: Any) -> None:
        self.readings, self.reading = list(readings), Fraction(1, 2)

    @property
    def value(self) -> Any:
        return self.readings.pop(0)


@pytest.mark.parametrize(
    ("readings", "unchanged"),
    [
        ((0.5, float("0.5")), True),
        ((10**20, int("1" + "0" * 20)), True),
        ((0.0, -0.0), False),
        ((1.0, True), False),
        ((1.0, np.float64(1.0)), False),
    ],
    ids=["equal-floats", "equal-ints", "signed-zero", "float-to-bool", "float-to-numpy"],
)
def test_a_computed_number_that_reads_the_same_plain_number_again_is_unchanged(readings, unchanged):
    """A number its owner computes (a property returning a new object at each read) is unchanged when its second
    read is a plain float with the same bits or a plain int equal to the first; any other type or value is a
    change, so nothing is stored."""
    from enex_analysis.dynamic_context import store_real_numbers

    assert readings[0] is not readings[1]
    owner = Computed(*readings)
    fields = {"reading": "reading", "value": "value"}
    if unchanged:
        assert store_real_numbers(owner, fields, device=True) == {"reading": 0.5, "value": float(readings[0])}
        assert type(owner.reading) is float
    else:
        with pytest.raises(RuntimeError, match="^value changed while the numbers were checked"):
            store_real_numbers(owner, fields, device=True)
        assert type(owner.reading) is Fraction


@pytest.mark.parametrize("change", ["set-read-as-none", "delete"])
def test_a_number_that_a_conversion_sets_or_deletes_fails_the_store(change):
    """Every number is read once before any is converted, an optional one read as ``None`` too: a conversion that
    then sets it, or deletes it, fails the store, naming it, and nothing is stored."""
    from enex_analysis.dynamic_context import store_real_numbers

    class Owner:
        """Two numbers, the second optional."""

    owner = Owner()

    class Setting(float):
        """A number whose conversion sets the optional one."""

        def __float__(self) -> float:
            if change == "delete":
                del owner.rate
            else:
                owner.rate = 2.0
            return super().__float__()

    owner.bound, owner.rate = Setting(1.0), (None if change == "set-read-as-none" else 3.0)
    with pytest.raises(RuntimeError, match="^rate changed while the numbers were checked"):
        store_real_numbers(owner, {"bound": "bound", "rate": "rate"}, optional=("rate",))
    assert type(owner.bound) is Setting and vars(owner).get("rate") == (None if change == "delete" else 2.0)


@pytest.mark.parametrize("value", [True, 0.5])
def test_code_letting_go_of_an_original_number_runs_cannot_set_a_setting(value):
    """A finalizer that runs as the check lets go of a number it replaced by its float (a weak reference's callback
    on the tank's original UA) and tries to set a setting is refused: the run computes with the checked settings,
    and the setting keeps its value."""
    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    def system() -> EB_PV_ESS:
        return EB_PV_ESS(pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), **BASE)

    model = system()
    kept = model.eta_inv
    refused: list[str] = []

    def refresh(_: object) -> None:
        try:
            model.eta_inv = value
        except RuntimeError as error:
            refused.append(str(error))

    class Reading(float):
        """A number that can be watched."""

    model.UA_tank = Reading(model.UA_tank)
    watcher = weakref.ref(model.UA_tank, refresh)
    got = one_sunny_minute(model)
    assert watcher() is None and len(refused) == 1
    assert refused[0].startswith("EB_PV_ESS.eta_inv cannot be set while the model checks its configuration")
    assert model.eta_inv is kept
    pd.testing.assert_frame_equal(got, one_sunny_minute(system()), check_exact=True)


def test_code_letting_go_of_the_previous_results_runs_finds_the_model_claimed_and_its_results_whole():
    """A finalizer that runs as a run replaces its previous results (a weak reference's callback on the previous
    frame of pieces) cannot run the model again, and finds all four results of the new run in place."""
    model = ElectricBoiler(**BASE)

    def run(seconds: int, dt: int) -> pd.DataFrame:
        frame: pd.DataFrame = model.analyze_dynamic(seconds, dt, 45.0, [], [20.0] * (seconds // dt))
        return frame

    run(600, 600)
    seen: list[object] = []

    def observe(_: object) -> None:
        try:
            run(1200, 300)
        except RuntimeError as error:
            seen.append(str(error))
        seen.append((model.pieces["time [s]"].tolist(), list(model.time), model.dt, len(model.w_use_frac)))

    watcher = weakref.ref(model.pieces, observe)
    steps = run(1800, 600)
    assert watcher() is None
    assert seen == [
        "ElectricBoiler cannot be checked or run while it runs: check or run it after",
        ([0.0, 600.0, 1200.0], [0.0, 600.0, 1200.0], 600, 3),
    ]
    assert steps["time [s]"].tolist() == model.pieces["time [s]"].tolist() == list(model.time)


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

    with pytest.raises(TypeError, match=f"has its own {method} over its class's method"):
        build()()
    assert vars(stc) == before
    delattr(stc, method)
    build()()


@pytest.mark.parametrize("descriptor", ["singledispatchmethod", "partialmethod"])
def test_a_battery_with_its_own_method_over_a_method_descriptor_of_its_class_is_rejected(descriptor):
    """A battery whose class gives ``discharge`` through a descriptor that is not itself callable (a
    ``functools.singledispatchmethod`` or ``partialmethod``) and that holds a saved bound ``discharge`` of its own is
    rejected, naming it; without it the run leaves the battery given at its state of charge and repeats."""
    import functools

    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    wrap = getattr(functools, descriptor)

    class Dispatching(EnergyStorageSystem):
        """A battery whose ``discharge`` is TMHP's, through the descriptor."""

        discharge = wrap(EnergyStorageSystem.discharge)

    battery = Dispatching(SOC_init=0.5)
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)
    battery.discharge = battery.discharge
    with pytest.raises(TypeError, match="^ess has its own discharge over its class's method"):
        one_sunny_minute(model)
    del battery.discharge
    first = one_sunny_minute(model)
    pd.testing.assert_frame_equal(one_sunny_minute(model), first, check_exact=True)
    assert battery.SOC_ess == 0.5


def test_a_lamp_or_battery_rating_its_class_computes_runs_as_the_stock_device_with_that_rating():
    """A lamp or battery class that computes a rating at each read (a property returning a new float) runs as
    TMHP's device given that rating: two equal readings are the same rating."""
    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    class Dimmable(UVLamp):
        """A lamp whose power is its rated power times its duty."""

        @property
        def lamp_watts(self) -> float:
            return float(self.rated_W * self.duty)

        @lamp_watts.setter
        def lamp_watts(self, value: float) -> None:
            self.rated_W, self.duty = value, 1.0

    class Rated(EnergyStorageSystem):
        """A battery whose capacity is kept in kWh."""

        @property
        def C_ess_max(self) -> float:
            return float(3_600_000.0 * self.kwh)

        @C_ess_max.setter
        def C_ess_max(self, value: float) -> None:
            self.kwh = value / 3_600_000.0

    lamp = Dimmable(lamp_watts=100.0, exposure_sec=60.0, period_sec=60.0)
    lamp.duty = 0.5
    stock = UVLamp(lamp_watts=50.0, exposure_sec=60.0, period_sec=60.0)
    lit = [one_sunny_minute(ElectricBoiler(subsystems={"uv": device}, **BASE)) for device in (lamp, stock)]
    pd.testing.assert_frame_equal(*lit, check_exact=True)
    stored = [
        one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery(SOC_init=0.5), **BASE))
        for battery in (Rated, EnergyStorageSystem)
    ]
    pd.testing.assert_frame_equal(*stored, check_exact=True)


class PrivateLooking(str):
    """A setting's name whose own ``startswith`` says it is private."""

    def startswith(self, *args: Any) -> bool:
        return True


@pytest.mark.parametrize("how", ["set", "delete"])
def test_a_setting_named_by_a_str_subclass_is_refused_and_changed_by_its_plain_text(how):
    """A setting named by a ``str`` subclass whose own methods claim it private is refused during a run like its
    plain name; outside a run it is set or deleted under its plain text."""
    armed: list[bool] = []
    name = PrivateLooking("heater_capacity")

    def change() -> None:
        if how == "set":
            setattr(model, name, 500.0)
        else:
            delattr(model, name)

    class Load:
        """A device whose first step, once armed, changes the heater's capacity."""

        def step(self, ctx: Any, ctrl: Any, dt: float, T_tank_w_in_K: float) -> dict:
            if armed:
                armed.clear()
                change()
            return {"E_subsystem": 0.0, "Q_contribution": 0.0}

    model = ElectricBoiler(subsystems={"load": Load()}, **BASE)
    armed.append(True)
    with pytest.raises(RuntimeError, match="^ElectricBoiler.heater_capacity cannot be set while the model runs "):
        one_sunny_minute(model)
    assert model.heater_capacity == 3000.0
    change()
    keys = [type(key) for key in vars(model) if key == "heater_capacity"]
    assert keys == ([str] if how == "set" else [])


@pytest.mark.parametrize("route", ["lamp", "subsystem", "tank-loop", "mains-preheat"])
def test_a_device_numbers_refused_setting_is_the_cause_of_its_labelled_error(route):
    """A device number whose conversion tries to set a model setting fails the check with the device's label added
    and the refusal kept as the error's cause, on every device route."""
    stc = SolarThermalCollector()
    lamp = UVLamp(lamp_watts=100.0, exposure_sec=60.0, period_sec=60.0)
    devices: dict[str, Any] = {
        "lamp": lamp,
        "subsystem": stc,
        "tank-loop": SolarCollectorTankLoop(stc),
        "mains-preheat": SolarCollectorMainsPreheat(stc),
    }
    model = ElectricBoiler(subsystems={"east": devices[route]}, **BASE)

    class Reading(float):
        """A number whose conversion sets the heater's capacity."""

        def __float__(self) -> float:
            model.heater_capacity = 0.0
            return super().__float__()

    if route == "lamp":
        lamp.lamp_watts = Reading(100.0)
    else:
        stc.eta0_stc = Reading(stc.eta0_stc)
    with pytest.raises(ValueError, match="^subsystem 'east': ") as raised:
        model.validate_configuration()
    refusal = refusal_of_setting(raised)
    assert refusal.startswith("ElectricBoiler.heater_capacity cannot be set while the model checks its configuration")
    assert model.heater_capacity == 3000.0


@pytest.mark.parametrize("build", ["succeeds", "fails"])
@pytest.mark.parametrize("calls", ["check", "place"])
@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_code_the_model_runs_before_it_takes_an_adapter_cannot_check_or_place_it(adapter, wrap, calls, build):
    """A ``step`` property the model reads as it adapts the device, or an earlier lamp's check, tries to check or
    place a collector adapter before the model takes the adapter's state: it is refused, so the state the model
    takes, and sets back when the build fails, is the adapter's own from before the build."""
    from enex_analysis.solar_site import MissingSolarClockError, SolarClock

    day = SolarClock.require(DAY["site"], DAY["start_time"], "test")
    ran: list[str] = []

    def touch(target: Any) -> None:
        ran.append(tried(target.check_ratings if calls == "check" else partial(target.bind_clock, day)))

    class Looked(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed ``step`` property checks or places it before returning the regular step."""

        armed = False

        @property
        def step(self) -> Any:
            if type(self).armed:
                type(self).armed = False
                touch(self)
            return super().step

    class Lamp(UVLampAdapter):
        """A lamp adapter whose armed check checks or places the collector adapter given after it."""

        armed = False

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                touch(target)

    built = Looked(rated_window(0.6, 7.0))
    target = wrap(built)
    state = (built._checked, built._given_start_time, built._placed)
    built.collector = rated_window(0.8, 5.0)
    lamp = Lamp(idle_lamp())
    Looked.armed = Lamp.armed = True
    subsystems = {"lamp": lamp, "east": target} | ({"west": object()} if build == "fails" else {})
    if build == "succeeds":
        ElectricBoiler(subsystems=subsystems, **BASE)
    else:
        with pytest.raises(TypeError, match="'west'"):
            ElectricBoiler(subsystems=subsystems, **BASE)
    assert ran == ["refused", "refused"]
    if build == "succeeds":
        assert (built.checked.eta0_stc, built.placed.eta0_stc, built.placed.preheat_start_hour) == (0.8, 0.8, 5.0)
    else:
        after = (built._checked, built._given_start_time, built._placed)
        assert all(now is then for now, then in zip(after, state, strict=True))
        assert built.checked.eta0_stc == 0.6
        with pytest.raises(MissingSolarClockError):
            _ = built.placed


@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
def test_an_adapter_built_during_a_models_check_checks_its_own_collector(wrap):
    """An adapter constructed by code a model's check runs (here a number's conversion) still checks its collector
    in its constructor, and is checked by that model like any other when given to it later."""
    made: list[Any] = []

    class Making(float):
        """A number whose conversion builds a collector adapter."""

        def __float__(self) -> float:
            made.append(SolarCollectorTankLoop(rated_window(0.7, 7.0)))
            return super().__float__()

    model = ElectricBoiler(**BASE)
    model.heater_capacity = Making(3000.0)
    model.validate_configuration()
    (fresh,) = made
    assert fresh.checked.eta0_stc == 0.7
    ElectricBoiler(subsystems={"east": wrap(fresh)}, **BASE)
    assert fresh.placed.eta0_stc == 0.7


@pytest.mark.parametrize("changed", ["number", "bool"])
@pytest.mark.parametrize("field", ["eta_pv", "SOC_init"])
@pytest.mark.parametrize("converted", ["pv.latitude", "ess.T_ess_K"])
def test_code_a_number_runs_cannot_change_the_ratings_a_run_uses(converted, field, changed):
    """A number whose conversion sets another rating of the PV array or battery after the model has checked that
    rating (the array's site is compared after every rating check; the battery's temperature is converted after its
    other numbers are read): the run computes with the ratings the model checked, and the next check takes the
    changed one (a bool is then rejected)."""
    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    def system(eta_pv: float = 0.2, SOC_init: float = 0.5) -> EB_PV_ESS:
        return EB_PV_ESS(pv=PhotovoltaicSystem(eta_pv=eta_pv), ess=EnergyStorageSystem(SOC_init=SOC_init), **BASE)

    model = system()
    owner = model.pv if field == "eta_pv" else model.ess
    value: Any = True if changed == "bool" else {"eta_pv": 0.1, "SOC_init": 0.8}[field]

    class Reading(float):
        """A number whose conversion sets the other rating."""

        def __float__(self) -> float:
            setattr(owner, field, value)
            return super().__float__()

    device, attr = (model.pv, "latitude") if converted == "pv.latitude" else (model.ess, "T_ess_K")
    setattr(device, attr, Reading(getattr(device, attr)))
    got = one_sunny_minute(model)
    assert getattr(owner, field) is value
    pd.testing.assert_frame_equal(got, one_sunny_minute(system()), check_exact=True)
    if changed == "bool":
        prefix = "pv" if field == "eta_pv" else "ess"
        with pytest.raises(ValueError, match=rf"{prefix}\.{field} must be a real number, got True"):
            model.validate_configuration()
    else:
        pd.testing.assert_frame_equal(one_sunny_minute(model), one_sunny_minute(system(**{field: value})))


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


@pytest.mark.parametrize("when", ["construction", "run"])
@pytest.mark.parametrize("copies_to", ["itself", "another class"])
@pytest.mark.parametrize("name", ["pv", "ess"])
def test_a_device_that_does_not_copy_to_a_new_object_of_its_class_is_rejected(name, copies_to, when, monkeypatch):
    """The model checks, places and charges its own copies of ``pv`` and ``ess``: a device whose class's own
    ``__copy__`` returns the device itself or an object of another class is rejected, named, before any of its
    numbers is checked, at construction as in a run, so the model neither changes the device given (a NumPy number
    stays as given, the state of charge does not move) nor computes with a device it did not check."""
    import types

    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    pv = PhotovoltaicSystem(eta_pv=np.float32(0.2))
    ess = EnergyStorageSystem(SOC_init=np.float32(0.5))
    device = {"pv": pv, "ess": ess}[name]

    def misbehaving(self: Any) -> Any:
        return self if copies_to == "itself" else types.SimpleNamespace(**vars(self))

    model = None if when == "construction" else EB_PV_ESS(pv=pv, ess=ess, **BASE)
    given = dict(vars(device))
    monkeypatch.setattr(type(device), "__copy__", misbehaving, raising=False)
    match = (
        rf"{name} must copy to a new object \(copy\.copy\), got the {name} itself"
        if copies_to == "itself"
        else rf"{name} must copy to a new {type(device).__name__} \(copy\.copy\), got <class 'types\.SimpleNamespace'>"
    )
    with pytest.raises(TypeError, match=match):
        if model is None:
            EB_PV_ESS(pv=pv, ess=ess, **BASE)
        else:
            one_sunny_minute(model)
    assert vars(device).keys() == given.keys()
    assert all(getattr(device, field) is value for field, value in given.items())


@pytest.mark.parametrize("call", ["model", "adapter"])
def test_a_collector_that_is_not_tmhps_is_named_before_the_schedule_is_read(call):
    """An adapter whose schedule derives from its collector, given a collector that is not TMHP's class, is rejected
    by the type check that names the collector, in a model's build as in the adapter's own check, before its
    schedule is read."""

    class Windowed(SolarCollectorMainsPreheat):
        """A mains-preheat adapter whose schedule is its collector's own preheat window."""

        collector: Any

        @property
        def schedule(self) -> Any:
            return [(self.collector.preheat_start_hour, self.collector.preheat_end_hour)]

        @schedule.setter
        def schedule(self, value: Any) -> None:
            pass

    built = Windowed(rated_window(0.8, 7.0))
    model = ElectricBoiler(subsystems={"east": built}, **BASE)
    built.collector = None
    check = model.validate_configuration if call == "model" else built.check_ratings
    with pytest.raises(TypeError, match="must be a SolarThermalCollector, got NoneType"):
        check()


@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_an_adapter_that_is_a_weak_reference_to_the_checked_one_checks_its_own_collector(adapter, wrap):
    """A ``weakref.ref`` subclass that is an adapter too is its own object: checked in a model's call of the
    adapter it refers to, it is refused as any other adapter is (it does not take the model's result), and checked
    after it, it checks its own collector (a valid one is taken, an invalid one is rejected)."""

    class Observer(weakref.ref, adapter):  # type: ignore[valid-type, misc]
        """A weak reference to another adapter, and an adapter of its own collector."""

        def __new__(cls, referent: Any, collector: Any) -> Any:
            return weakref.ref.__new__(cls, referent)

        def __init__(self, referent: Any, collector: Any) -> None:
            adapter.__init__(self, collector, name="south")

    class Primary(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose ``check_ratings`` also checks its observer."""

        observer: Any = None

        def check_ratings(self) -> None:
            super().check_ratings()
            if self.observer is not None:
                self.observer.check_ratings()

    primary = Primary(SolarThermalCollector(eta0_stc=0.8))
    observer = Observer(primary, SolarThermalCollector(eta0_stc=0.6))
    assert observer() is primary
    primary.observer = observer
    observer.collector = SolarThermalCollector(eta0_stc=0.7)
    with pytest.raises(RuntimeError, match="cannot be checked or placed while a model"):
        ElectricBoiler(subsystems={"east": wrap(primary)}, **BASE)
    assert (observer.checked.eta0_stc, primary.checked.eta0_stc) == (0.6, 0.8)
    observer.check_ratings()
    assert observer.checked.eta0_stc == 0.7
    observer.collector.eta0_stc = 2.0
    with pytest.raises(ValueError, match="eta0_stc"):
        observer.check_ratings()


@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_check_queued_during_a_models_check_later_checks_the_adapter_as_it_is_then(adapter, wrap):
    """Nothing a model sets up for its check outlives it, also in a context copied meanwhile (as asyncio does)."""
    queued: list[Callable[[], None]] = []

    class Queuing(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed ``check_ratings`` queues a check of itself in a copy of the current context."""

        armed = False

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                queued.append(partial(contextvars.copy_context().run, self.check_ratings))

    built = Queuing(SolarThermalCollector(eta0_stc=0.8), name="south")
    Queuing.armed = True
    ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)
    assert len(queued) == 1
    built.collector = SolarThermalCollector(eta0_stc=0.6)
    queued[0]()
    assert built.checked.eta0_stc == 0.6
    built.collector = OwnCollector()
    with pytest.raises(TypeError, match=subclass_message("south", "SolarThermalCollector", "OwnCollector")):
        queued[0]()


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy], ids=["copy", "deepcopy"])
@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_a_copy_made_during_a_models_check_checks_its_own_collector_under_its_own_name(adapter, wrap, copier):
    """A copy of the adapter taken while a model checks it carries nothing of that check."""
    copies: list[Any] = []

    class Copying(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed ``check_ratings`` copies itself."""

        armed = False

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                copies.append(copier(self))

    built = Copying(SolarThermalCollector(eta0_stc=0.8), name="south")
    Copying.armed = True
    ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)
    (twin,) = copies
    twin.collector = SolarThermalCollector(eta0_stc=0.6)
    twin.check_ratings()
    assert twin.checked.eta0_stc == 0.6
    twin.collector = OwnCollector()
    with pytest.raises(TypeError, match=subclass_message("south", "SolarThermalCollector", "OwnCollector")):
        twin.check_ratings()


@pytest.mark.parametrize("wrap", [lambda adapter: adapter, weakref.proxy], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    "adapter", [SolarCollectorTankLoop, SolarCollectorMainsPreheat], ids=["tank-loop", "mains-preheat"]
)
def test_another_thread_checking_an_adapter_during_a_models_check_uses_its_current_collector(adapter, wrap):
    """A model's check of an adapter is its own thread's: another thread checks the adapter as it is."""
    seen: list[BaseException | None] = []

    def check_in_thread() -> None:
        try:
            built.check_ratings()
        except TypeError as err:
            seen.append(err)
        else:
            seen.append(None)

    class Threading(adapter):  # type: ignore[valid-type, misc]
        """An adapter whose armed ``check_ratings`` has another thread check it given a subclass."""

        armed = False
        collector: Any

        def check_ratings(self) -> None:
            super().check_ratings()
            if type(self).armed:
                type(self).armed = False
                given = self.collector
                self.collector = OwnCollector()
                worker = threading.Thread(target=check_in_thread)
                worker.start()
                worker.join()
                self.collector = given

    built = Threading(SolarThermalCollector(eta0_stc=0.8), name="south")
    Threading.armed = True
    ElectricBoiler(subsystems={"east": wrap(built)}, **BASE)
    (err,) = seen
    assert isinstance(err, TypeError)
    assert re.search(subclass_message("south", "SolarThermalCollector", "OwnCollector"), str(err))


@pytest.mark.parametrize(
    ("adapter", "device"),
    [
        (SolarCollectorTankLoop, SolarThermalCollector),
        (SolarCollectorMainsPreheat, SolarThermalCollector),
        (UVLampAdapter, steady_lamp),
    ],
    ids=["tank-loop", "mains-preheat", "lamp"],
)
def test_public_registration_identifies_a_proxy_as_a_model_does(adapter, device):
    """``register_subsystems`` names a proxy it cannot see through, never taking a hidden adapter for custom."""
    from enex_analysis.dynamic_context import register_subsystems

    class ElusiveAdapter(Elusive, adapter):  # type: ignore[valid-type, misc]
        """The adapter, reporting its true class but handing back its identifying methods unbound."""

    hidden = ElusiveAdapter(device())
    other = adapter(device())
    with pytest.raises(ValueError, match="are both a"):
        register_subsystems({"east": hidden, "west": other})
    with pytest.raises(ValueError, match="are both a"):
        register_subsystems({"east": weakref.proxy(other), "west": adapter(device())})
    with pytest.raises(TypeError, match=re.escape("subsystem 'east' is a weak proxy whose object hands back none")):
        register_subsystems({"east": weakref.proxy(hidden), "west": other})


class StaticDevice:
    """A custom subsystem given as its class: the static ``step`` reports 24 W of heat and electricity."""

    @staticmethod
    def step(*args: Any) -> dict:
        return {"E_subsystem": 24.0, "Q_contribution": 24.0}


@pytest.mark.parametrize(
    "build",
    [
        lambda device: ElectricBoiler(subsystems={"own": device}, **BASE),
        lambda device: GasBoilerTank(stc=device, dV_mix_w_out_max=1e-4, **noon_sun_clock()),
        lambda device: GasBoilerTank(uv=device, dV_mix_w_out_max=1e-4, **noon_sun_clock()),
    ],
    ids=["electric-mapping", "gas-stc", "gas-uv"],
)
def test_a_class_with_a_static_step_runs_as_given_also_behind_a_proxy(build):
    """A proxy to a class object is seen through by the class's own bound ``mro``: the class runs as given."""
    direct = one_minute(build(StaticDevice))
    assert direct["E_sub [W]"] == 24.0
    pd.testing.assert_series_equal(one_minute(build(weakref.proxy(StaticDevice))), direct, check_exact=True)


class LoudEq(type):
    """A metaclass whose class comparison raises."""

    def __eq__(cls, other: object) -> bool:
        raise RuntimeError("class eq ran")

    __hash__ = type.__hash__


class EqIdle(Idle, metaclass=LoudEq):
    """A custom subsystem whose class cannot be compared with ``==``."""


def test_a_custom_subsystem_whose_class_cannot_be_compared_runs_as_given():
    """The routing compares types by identity, never with a metaclass ``__eq__``."""
    from enex_analysis.dynamic_context import adapt_subsystem

    device = EqIdle()
    assert adapt_subsystem(device) is device
    assert not is_adapter(device)

    def run(make: Callable[[], Any]) -> pd.DataFrame:
        frame: pd.DataFrame = ElectricBoiler(subsystems={"own": make()}, **BASE).analyze_dynamic(
            600, 600, 40.0, [], [20.0], I_DN_schedule=[800.0]
        )
        return frame

    pd.testing.assert_frame_equal(run(EqIdle), run(Idle), check_exact=True)


class LoudMeta(type):
    """A metaclass whose class repr raises."""

    def __repr__(cls) -> str:
        raise RuntimeError("class repr failed")


class LoudCollector(SolarThermalCollector, metaclass=LoudMeta):
    """A collector subclass whose class cannot be shown by its repr."""


class LoudPV(PhotovoltaicSystem, metaclass=LoudMeta):
    """A PV subclass whose class cannot be shown by its repr."""


def test_a_subclass_is_named_without_running_its_class_repr():
    """The rejection names the class by its own name, never by a metaclass repr that may raise."""
    with pytest.raises(TypeError, match=subclass_message("stc", "SolarThermalCollector", "LoudCollector")):
        SolarCollectorTankLoop(LoudCollector())
    with pytest.raises(TypeError, match=subclass_message("collector", "SolarThermalCollector", "LoudCollector")):
        calc_stc_performance(800.0, 100.0, 313.0, 293.15, collector=LoudCollector(), time_s=0.0, **noon_sun_clock())
    with pytest.raises(TypeError, match=subclass_message("pv", "PhotovoltaicSystem", "LoudPV")):
        EB_PV_ESS(pv=LoudPV(), **BASE)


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


@pytest.mark.parametrize("offset", [Fraction(9), 9, 9.0, np.float32(9.0)], ids=["Fraction", "int", "float", "float32"])
def test_a_collector_offset_of_any_real_type_reads_a_live_clock_and_is_shown_as_given(offset):
    """A collector offset of any real type with an aware clock runs; a conflicting one is shown as the user gave it.

    pandas takes no ``Fraction`` as hours, so TMHP could not add it to an
    aware clock; TMHP's constructor checks the collector without its clock,
    and placement compares the clock with the model's at the site's offset.
    """
    from enex_analysis.enex_functions import calc_stc_performance
    from enex_analysis.solar_site import Site

    site = Site(0.0, -45.0, 9.0)  # 180° from the offset's meridian: the sun is near solar noon at local midnight
    stamp = pd.Timestamp("2026-06-20 15:00Z")

    def helper(collector: Any) -> dict:
        row: dict = calc_stc_performance(
            800.0, 100.0, 313.0, 293.15, collector=collector, time_s=0.0, site=site, start_time=stamp
        )
        return row

    live = SolarThermalCollector(utc_offset_h=offset)
    for mode in ("tank_circuit", "mains_preheat"):
        clock = {"site": site, "start_time": stamp, "stc_mode": mode, "dV_mix_w_out_max": 1e-4}
        reference = gas_sunny_hour(GasBoilerTank(stc=SolarThermalCollector(), **clock))
        model = GasBoilerTank(stc=live, **clock)
        live.start_time = stamp
        pd.testing.assert_frame_equal(gas_sunny_hour(model), reference, check_exact=True)
        live.start_time = None
    live.start_time = stamp
    assert same_row(helper(live), helper(SolarThermalCollector()))
    assert live.utc_offset_h is offset
    live.utc_offset_h = offset - 1
    shown = re.escape(f"collector utc_offset_h = {offset - 1!r} differs from the model's site.utc_offset_h = 9.0")
    with pytest.raises(ValueError, match=shown):
        helper(live)


@pytest.mark.parametrize(
    ("count", "unit", "message"),
    [
        (
            4_611_686_400_000_000_001,
            "2ns",
            f"start_time = np.datetime64(4611686400000000001, '2ns') {NANOSECOND_RANGE}",
        ),
        (
            2**62 + 1,
            "2us",
            "start_time = np.datetime64(4611686018427387905, '2us') lies outside the range pandas.Timestamp holds, "
            "even in microseconds",
        ),
        (1, "1001ps", "start_time = np.datetime64(1, '1001ps') is finer than one nanosecond, the clock's resolution"),
        (
            9_223_372_800_000_001,
            "1000001ps",
            "start_time = np.datetime64(9223372800000001, '1000001ps') is finer than one nanosecond, the clock's "
            "resolution",
        ),
    ],
    ids=["2ns-beyond-range", "2us-beyond-range", "1ps-remainder", "1ps-remainder-beyond-range"],
)
def test_a_multiplied_tick_no_resolution_holds_exactly_is_a_named_error_for_every_path(count, unit, message):
    """A value no resolution holds exactly within int64 is a named range error; 1 ps over a nanosecond is too fine.

    ``4611686400000000001`` ticks of 2 ns are 2262-04-12 plus 2 ns, which
    only nanoseconds hold, and they end on 2262-04-11.  ``2**62 + 1`` ticks
    of 2 us are ``2**63 + 2`` us, past the microsecond range and no whole
    number of milliseconds.  One tick of 1001 ps, and ``9223372800000001``
    ticks of 1000001 ps (2262-04-12 and a bit), leave 1 ps over a whole
    nanosecond, which is rejected before any range.
    """
    from enex_analysis.enex_functions import calc_stc_performance
    from enex_analysis.solar_site import SolarClock

    value = stored(count, unit)
    calls: list[Callable[[], Any]] = [
        partial(SolarClock.require, BASE["site"], value, "test"),
        partial(solar_model, "EB_STC_tank", value),
        partial(
            calc_stc_performance,
            800.0,
            100.0,
            313.0,
            293.15,
            collector=SolarThermalCollector(),
            time_s=0.0,
            site=BASE["site"],
            start_time=value,
        ),
    ]
    for call in calls:
        with pytest.raises(ValueError) as err:
            call()
        assert type(err.value) is ValueError and str(err.value) == message


@contextlib.contextmanager
def python_digit_limit(digits: int):
    """Python's int-to-str digit limit set to ``digits`` (CPython's default is 4300), restored afterwards.

    ``10**5000`` is shown by its size in bits only while the limit is below
    its 5,001 digits; the environment (``PYTHONINTMAXSTRDIGITS``) may set
    another.
    """
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(digits)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(limit)


def generic_datetime64() -> np.datetime64:
    """A ``datetime64`` with no unit (generic) holding the count 1, built as NumPy's deprecation still allows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        value: np.datetime64 = np.array(1, dtype=np.int64).view("datetime64")[()]
    assert np.datetime_data(value.dtype) == ("generic", 1)
    return value


@pytest.mark.parametrize(
    ("make", "shown"),
    [
        (generic_datetime64, "must be a calendar time, got np.datetime64(1) without a unit (dtype datetime64)"),
        (lambda: 10**5000, "must be a calendar time (e.g. '2026-06-01 00:00'), got an integer of 16610 bits"),
        (
            lambda: stored(2**63 - 1, "Y"),
            "= np.datetime64(9223372036854775807, 'Y') lies outside the range pandas.Timestamp holds, even in seconds",
        ),
        (
            lambda: stored(-(2**63) + 1, "Y"),
            "= np.datetime64(-9223372036854775807, 'Y') lies outside the range pandas.Timestamp holds, even in seconds",
        ),
        (
            lambda: stored(2**62, "W"),
            "= np.datetime64(4611686018427387904, 'W') lies outside the range pandas.Timestamp holds, even in seconds",
        ),
    ],
    ids=["generic-unit", "10**5000", "year-count-max", "year-count-min", "week-count-2**62"],
)
def test_a_value_numpy_or_python_cannot_write_is_shown_in_a_named_value_error(make, shown):
    """The message names the field and shows the value without NumPy's or Python's own writing of it.

    NumPy refuses to write a generic datetime64 and wraps a year count of
    ``2**63 - 1`` (year 9223372036854777777) to a negative year, and Python
    refuses to write an integer of more than 4300 digits; each is shown
    from what is stored (the count and the unit, or the size in bits).
    """
    from enex_analysis.solar_site import SolarClock, calendar_time

    value = make()
    for name, call in [
        ("collector start_time", partial(calendar_time, value, "collector start_time")),
        ("start_time", partial(SolarClock.require, BASE["site"], value, "test")),
        ("start_time", partial(solar_model, "EB_STC_tank", value)),
    ]:
        with warnings.catch_warnings(), python_digit_limit(4300):
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as err:
                call()
        assert type(err.value) is ValueError
        assert str(err.value).startswith(f"{name} {shown}")


def test_a_multiplied_datetime64_off_midnight_is_shown_from_its_stored_count():
    """The midnight message shows a 1000 ps value as stored, not through NumPy's overflowing repr."""
    from enex_analysis.solar_site import local_midnight

    value = np.datetime64("2026-06-21T01:00", "ns").astype("datetime64[1000ps]")
    with pytest.raises(ValueError) as err:
        local_midnight(value, 9.0)
    assert str(err.value).startswith(
        "start_time must be local standard midnight (00:00:00 at utc_offset_h = 9 h), got "
        "np.datetime64(1782003600000000000, '1000ps'), which is 01:00:00 local standard time"
    )


@pytest.mark.parametrize(
    "value", [pd.Timestamp.min, np.datetime64(-(2**63) + 1, "ns")], ids=["Timestamp.min", "datetime64-min"]
)
def test_the_earliest_instant_is_named_as_off_midnight(value):
    """The earliest instant pandas holds, 1677-09-21 00:12:43.145224193, is no midnight; rounding it down overflows."""
    from enex_analysis.solar_site import SolarClock, local_midnight

    assert pd.Timestamp(value) == pd.Timestamp.min
    match = r"must be local standard midnight .*, which is 00:12:43\.145224193 local standard time"
    with pytest.raises(ValueError, match=match):
        local_midnight(value, 9.0)
    with pytest.raises(ValueError, match=match):
        SolarClock.require(BASE["site"], value, "test")
    with pytest.raises(ValueError, match=match):
        solar_model("EB_STC_tank", value)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (
            np.datetime64("NaT", "s"),
            re.escape(f"start_time must be a calendar time, got {np.datetime64('NaT', 's')!r} (NaT, not a time)"),
        ),
        (
            np.datetime64(10**12, "Y"),
            re.escape(
                "start_time = np.datetime64(1000000000000, 'Y') lies outside the range pandas.Timestamp holds, even in "
                "seconds"
            ),
        ),
    ],
    ids=["NaT", "far-future-year"],
)
def test_a_datetime64_that_is_no_time_or_beyond_the_seconds_range_is_a_named_value_error(value, match):
    """``NaT`` and a year count whose seconds overflow int64 are rejected by name, by the helper and by a model."""
    from enex_analysis.solar_site import local_midnight

    with pytest.raises(ValueError, match=match):
        local_midnight(value, 9.0)
    with pytest.raises(ValueError, match=match):
        solar_model("EB_STC_tank", value)


#: Host time zones the string cases run under: the results must not depend on them.
HOSTS = ["UTC", "Asia/Seoul", "Europe/London", "America/New_York"]


@contextlib.contextmanager
def host_time_zone(name: str):
    """The process runs with ``TZ = name`` (``time.tzset``) and is restored afterwards."""
    old = os.environ.get("TZ")
    os.environ["TZ"] = name
    time.tzset()
    try:
        yield
    finally:
        if old is None:
            del os.environ["TZ"]
        else:
            os.environ["TZ"] = old
        time.tzset()


def offset(hours: int, minutes: int = 0) -> datetime.timezone:
    """The fixed offset ``hours:minutes`` from UTC (both carry the sign)."""
    return datetime.timezone(datetime.timedelta(hours=hours, minutes=minutes))


UTC = datetime.UTC


def at(
    year: int,
    month: int,
    day: int,
    hour: int = 0,
    minute: int = 0,
    second: int = 0,
    ns: int = 0,
    tz: datetime.tzinfo | None = None,
) -> pd.Timestamp:
    """The Timestamp of these literal components (``ns`` the seconds fraction in nanoseconds), never parsed."""
    return pd.Timestamp(
        year=year,
        month=month,
        day=day,
        hour=hour,
        minute=minute,
        second=second,
        microsecond=ns // 1000,
        nanosecond=ns % 1000,
        tz=tz,
    )


#: Every accepted form with the instant it names.
ACCEPTED = [
    # date forms
    ("2026-06-21", at(2026, 6, 21)),
    ("20260621", at(2026, 6, 21)),
    ("2026/06/21", at(2026, 6, 21)),
    ("2026.06.21", at(2026, 6, 21)),
    ("21.06.2026", at(2026, 6, 21)),
    ("1.6.2026", at(2026, 6, 1)),
    ("21 Jun 2026", at(2026, 6, 21)),
    ("21 June 2026", at(2026, 6, 21)),
    ("21-Jun-2026", at(2026, 6, 21)),
    ("21-June-2026", at(2026, 6, 21)),
    ("June 21, 2026", at(2026, 6, 21)),
    ("Jun 21 2026", at(2026, 6, 21)),
    ("Sep 1, 2026", at(2026, 9, 1)),
    ("2026-06", at(2026, 6, 1)),
    ("2026", at(2026, 1, 1)),
    ("2028-02-29", at(2028, 2, 29)),
    ("29 Feb 2028 00:00", at(2028, 2, 29)),
    ("00:00 31 Dec 2026", at(2026, 12, 31)),
    # ordinal suffixes
    ("June 21st, 2026", at(2026, 6, 21)),
    ("1st Jun 2026", at(2026, 6, 1)),
    ("2nd June 2026", at(2026, 6, 2)),
    ("3rd-Jun-2026", at(2026, 6, 3)),
    ("Jun 4th 2026", at(2026, 6, 4)),
    ("11th Jun 2026", at(2026, 6, 11)),
    ("22nd Jun 2026", at(2026, 6, 22)),
    # a leading weekday
    ("Sunday, 21 June 2026", at(2026, 6, 21)),
    ("Sun 21 Jun 2026", at(2026, 6, 21)),
    ("Sunday June 21st, 2026", at(2026, 6, 21)),
    ("Sun, 2026-06-21T13:45", at(2026, 6, 21, 13, 45)),
    ("13:45 Sunday, 21 June 2026", at(2026, 6, 21, 13, 45)),
    # mixed case
    ("SUNDAY, 21 JUNE 2026", at(2026, 6, 21)),
    ("sun 21 jun 2026", at(2026, 6, 21)),
    ("jUnE 21ST, 2026 12 aM", at(2026, 6, 21)),
    ("2026-06-21 00:00 uTc", at(2026, 6, 21, tz=UTC)),
    # 24-hour times
    ("2026-06-21 13:45", at(2026, 6, 21, 13, 45)),
    ("2026-06-21 13:45:30", at(2026, 6, 21, 13, 45, 30)),
    ("2026-06-21 13:45:30.5", at(2026, 6, 21, 13, 45, 30, 500_000_000)),
    ("2026-06-21T13:45:30.123456789", at(2026, 6, 21, 13, 45, 30, 123_456_789)),
    ("2026-06-21T13:45:30,5", at(2026, 6, 21, 13, 45, 30, 500_000_000)),
    ("2026-06-21T13:45:30,000000001", at(2026, 6, 21, 13, 45, 30, 1)),
    ("2026-06-21 1345", at(2026, 6, 21, 13, 45)),
    ("2026-06-21 134530", at(2026, 6, 21, 13, 45, 30)),
    ("20260621T134530.000000001", at(2026, 6, 21, 13, 45, 30, 1)),
    ("20260621T134530,9", at(2026, 6, 21, 13, 45, 30, 900_000_000)),
    ("2026-06-21T0000", at(2026, 6, 21)),
    ("21 Jun 2026 000000.000000000", at(2026, 6, 21)),
    # 12-hour times
    ("2026-06-21 12 AM", at(2026, 6, 21)),
    ("2026-06-21 12 PM", at(2026, 6, 21, 12)),
    ("2026-06-21 12:30 am", at(2026, 6, 21, 0, 30)),
    ("2026-06-21 1:05pm", at(2026, 6, 21, 13, 5)),
    ("2026-06-21 11:59:59 PM", at(2026, 6, 21, 23, 59, 59)),
    ("2026-06-21 7PM", at(2026, 6, 21, 19)),
    # time before the date, and ', ' between them
    ("00:00 2026-06-21", at(2026, 6, 21)),
    ("13:45, 21 Jun 2026", at(2026, 6, 21, 13, 45)),
    ("12 AM 21.06.2026", at(2026, 6, 21)),
    ("0000 June 21, 2026", at(2026, 6, 21)),
    ("15:00 UTC 2026-06-20", at(2026, 6, 20, 15, tz=UTC)),
    ("21.06.2026, 00:00", at(2026, 6, 21)),
    ("21.06.2026 00:00", at(2026, 6, 21)),
    ("June 21, 2026, 13:45", at(2026, 6, 21, 13, 45)),
    # zones
    ("2026-06-21 00:00Z", at(2026, 6, 21, tz=UTC)),
    ("2026-06-21T00:00:00,0z", at(2026, 6, 21, tz=UTC)),
    ("2026-06-21 03:00 UTC", at(2026, 6, 21, 3, tz=UTC)),
    ("2026-06-21 03:00 GMT", at(2026, 6, 21, 3, tz=UTC)),
    ("2026-06-21 03:00 gmt", at(2026, 6, 21, 3, tz=UTC)),
    ("2026-06-21 00:00+12", at(2026, 6, 21, tz=offset(12))),
    ("2026-06-21 00:00 -12", at(2026, 6, 21, tz=offset(-12))),
    ("2026-06-21 00:00+1200", at(2026, 6, 21, tz=offset(12))),
    ("2026-06-21 00:00 -1200", at(2026, 6, 21, tz=offset(-12))),
    ("2026-06-21 00:00+12:00", at(2026, 6, 21, tz=offset(12))),
    ("2026-06-21 00:00 -12:00", at(2026, 6, 21, tz=offset(-12))),
    ("2026-06-21 00:00 +14", at(2026, 6, 21, tz=offset(14))),
    ("2026-06-21 00:00-14", at(2026, 6, 21, tz=offset(-14))),
    ("2026-06-21 00:00 +1400", at(2026, 6, 21, tz=offset(14))),
    ("2026-06-21 00:00-1400", at(2026, 6, 21, tz=offset(-14))),
    ("2026-06-21 00:00+14:00", at(2026, 6, 21, tz=offset(14))),
    ("2026-06-21 00:00 -14:00", at(2026, 6, 21, tz=offset(-14))),
    ("2026-06-21 00:00+05:30", at(2026, 6, 21, tz=offset(5, 30))),
    ("2026-06-21 00:00-0330", at(2026, 6, 21, tz=offset(-3, -30))),
    ("2026-06-21 00:00-00:00", at(2026, 6, 21, tz=UTC)),
    ("2026-06-21 12:00 AM -03:00", at(2026, 6, 21, tz=offset(-3))),
    ("2026-06-21 12 AMZ", at(2026, 6, 21, tz=UTC)),
    ("12:30 amutc, 21 Jun 2026", at(2026, 6, 21, 0, 30, tz=UTC)),
    ("7PM+09:00 2026-06-21", at(2026, 6, 21, 19, tz=offset(9))),
    ("2026-06-21T00:00:00.000000001Z", at(2026, 6, 21, ns=1, tz=UTC)),
    # whitespace
    ("  2026-06-21   00:00  ", at(2026, 6, 21)),
    ("2026-06-21\t00:00\n", at(2026, 6, 21)),
    # the review's controls
    ("2026-03-01", at(2026, 3, 1)),
    ("2026-03-02", at(2026, 3, 2)),
    ("2026-03-01 0000+12:00", at(2026, 3, 1, tz=offset(12))),
    ("2026-03-01 0000 +12:00", at(2026, 3, 1, tz=offset(12))),
    ("20260621T000000+1200", at(2026, 6, 21, tz=offset(12))),
    # rows of the tests the table replaced
    ("2026-06-21 00:00:00,000000001Z", at(2026, 6, 21, ns=1, tz=UTC)),
    ("2026-06-21T00:00:00,000000001", at(2026, 6, 21, ns=1)),
    ("2026-06-21 00:00:00,5Z", at(2026, 6, 21, ns=500_000_000, tz=UTC)),
    ("20260621T000000.000000001", at(2026, 6, 21, ns=1)),
    ("2026-06-21 00:00:00,000001Z", at(2026, 6, 21, ns=1_000, tz=UTC)),
    ("21 Jun 2026 000000.000000001", at(2026, 6, 21, ns=1)),
    ("20260621T000000.000000000", at(2026, 6, 21)),
    ("2026-06-21 00:00:00,000Z", at(2026, 6, 21, tz=UTC)),
    ("2026-06-21 00:00:00,0Z", at(2026, 6, 21, tz=UTC)),
    (" 2026.06.21", at(2026, 6, 21)),
    ("21 Jun 2026 00:00 +0000", at(2026, 6, 21, tz=UTC)),
    ("21.06.2026 00:00:00.000000000", at(2026, 6, 21)),
    ("2026-06-21 12:00 AM +09:00", at(2026, 6, 21, tz=offset(9))),
    ("2026-06-21 12:00 am -03:00", at(2026, 6, 21, tz=offset(-3))),
    ("2026-06-21 12:00 AM +00:00", at(2026, 6, 21, tz=UTC)),
    (" 2026", at(2026, 1, 1)),
    ("2026-06 ", at(2026, 6, 1)),
    ("2026-03-31", at(2026, 3, 31)),
    ("2026-01-01", at(2026, 1, 1)),
    ("2026-01-01T00:00", at(2026, 1, 1)),
]

#: Forms the grammar rejects, with the start of the reason each is given.  A reason is given only where it is
#: certain: for an empty string, for a string in a form whose fields do not hold, and for four whole-string shapes of
#: common mistakes (a slashed date that is not year first, a time with no date, a zone with no time, a zone name with
#: an offset).  Any other string, such as one with a short year, a date missing its year or day, YYYY or YYYY-MM with
#: a time or zone, a space inside a date, another zone name or stray words, is in none of the forms.
NOT_IN_A_FORM = "is not in any of the accepted forms"
AMBIGUOUS_SIGN = "gives a zone name followed by an offset, whose sign is ambiguous"
NO_TIME = "gives a time zone that does not follow a time of day"
SLASHED = "gives a slashed date that is not year first, a form read as D/M/YYYY in some places and M/D/YYYY in others"
NO_DATE = "gives no date"
TOO_FINE = "gives a seconds fraction of more than nine digits, finer than one nanosecond"


def out_of_range(part: str, value: int, low: int, high: int) -> str:
    """The reason for a time whose ``part`` (hour, 12-hour clock hour, minute or second) is out of its range."""
    return f"gives a time whose {part} {value} is not in {low}–{high}"


REJECTED = [
    # slashed dates that are not year first
    ("06/21/2026", SLASHED),
    ("21/06/2026", SLASHED),
    ("06/21/2026 00:00", SLASHED),
    ("Sunday, 06/21/2026 12 AM UTC", SLASHED),
    ("00:00+09:00 6/21/2026", SLASHED),
    ("06/21/2026T00:00", NOT_IN_A_FORM),
    ("06/21/2026 00:00 KST", NOT_IN_A_FORM),
    # years of two, three or five digits: the year is not sure, so no reason
    ("06/21/26", NOT_IN_A_FORM),
    ("202-06-21", NOT_IN_A_FORM),
    ("02026-06-21", NOT_IN_A_FORM),
    ("21-Jun-026", NOT_IN_A_FORM),
    ("21.06.26", NOT_IN_A_FORM),
    ("June 21, 26", NOT_IN_A_FORM),
    # a date left out (a time with colons or AM/PM alone; digits alone may be a year or YYMMDD), or its year, month or day
    ("00:00", NO_DATE),
    ("00:00Z", NO_DATE),
    ("12:00 AM", NO_DATE),
    ("12 AM UTC", NO_DATE),
    ("13:45:30.5 +09:00", NO_DATE),
    ("134530", NOT_IN_A_FORM),
    ("260621", NOT_IN_A_FORM),
    ("260621Z", NOT_IN_A_FORM),
    ("2026Z", NOT_IN_A_FORM),
    ("0000 UTC", NOT_IN_A_FORM),
    ("21 Jun", NOT_IN_A_FORM),
    ("June 21", NOT_IN_A_FORM),
    ("00:00 June 21", NOT_IN_A_FORM),
    ("21.06", NOT_IN_A_FORM),
    ("June 2026", NOT_IN_A_FORM),
    ("00:00 June 2026", NOT_IN_A_FORM),
    ("Feb2028", NOT_IN_A_FORM),
    ("2026/06", NOT_IN_A_FORM),
    ("2026-6", NOT_IN_A_FORM),
    ("2026 06", NOT_IN_A_FORM),
    ("00:00 2026", NOT_IN_A_FORM),
    ("00:00 Feb 2028", NOT_IN_A_FORM),
    ("00:00 June", NOT_IN_A_FORM),
    ("00:00 29", NOT_IN_A_FORM),
    ("00:00 30", NOT_IN_A_FORM),
    ("00:00 31", NOT_IN_A_FORM),
    ("2026 -00:00", NOT_IN_A_FORM),
    # YYYY or YYYY-MM, which stand alone only, with a time, 'T' or a zone
    ("2026 00:00", NOT_IN_A_FORM),
    ("2026-06 00:00", NOT_IN_A_FORM),
    ("2026-06T00:00", NOT_IN_A_FORM),
    ("2026-06T-00:00", NOT_IN_A_FORM),
    ("2026-06 -00:00", NOT_IN_A_FORM),
    ("2026-06,-0:00", NOT_IN_A_FORM),
    ("2026-06 UTC", NOT_IN_A_FORM),
    ("2026-06Z", NOT_IN_A_FORM),
    ("2026T00:00", NOT_IN_A_FORM),
    # a space beside a separator inside the date
    ("2026 - 06 - 21", NOT_IN_A_FORM),
    ("2026 -06-21", NOT_IN_A_FORM),
    ("21 -06-2026", NOT_IN_A_FORM),
    ("2026 -01-01", NOT_IN_A_FORM),
    ("2026-06 -1", NOT_IN_A_FORM),
    ("2026-06 -01", NOT_IN_A_FORM),
    ("2026-06 -2", NOT_IN_A_FORM),
    ("2026-01 -1", NOT_IN_A_FORM),
    # no calendar date; an hour, minute or second out of its range, named
    ("2026-02-30", "gives year 2026, month 2, day 30, which is no calendar date"),
    ("2027-02-29", "gives year 2027, month 2, day 29, which is no calendar date"),
    ("2026-13", "gives year 2026, month 13, day 1, which is no calendar date"),
    ("0000-01-01", "gives year 0, month 1, day 1, which is no calendar date"),
    ("31.06.2026", "gives year 2026, month 6, day 31, which is no calendar date"),
    ("2026-06-21 24:00", out_of_range("hour", 24, 0, 23)),
    ("2026-06-21 00:60", out_of_range("minute", 60, 0, 59)),
    ("2026-06-21 00:00:60", out_of_range("second", 60, 0, 59)),
    ("2026-06-21 2400", out_of_range("hour", 24, 0, 23)),
    ("2026-06-21 13 PM", out_of_range("12-hour clock hour", 13, 1, 12)),
    ("2026-06-21 0 AM", out_of_range("12-hour clock hour", 0, 1, 12)),
    ("2026-06-21 12:60 AM", out_of_range("minute", 60, 0, 59)),
    ("2026-06-21 11:59:60 PM", out_of_range("second", 60, 0, 59)),
    ("2026-06-21 24:60", out_of_range("hour", 24, 0, 23)),
    # more than nine fraction digits, zeros included
    ("2026-06-21T00:00:00.0000000001", TOO_FINE),
    ("2026-06-21T00:00:00,000000000000", TOO_FINE),
    ("20260621T000000.0000000000", TOO_FINE),
    ("20260621T000000.0000000001", TOO_FINE),
    ("21 Jun 2026 000000.0000000001", TOO_FINE),
    # a zone with no time of day: a date, a space, ', ', (after an ISO date) 'T' or, before a name or '+', nothing,
    # then the zone; a '-' right after the date may join a time to it, so no reason
    ("2026-06-21Z", NO_TIME),
    ("2026-06-21 UTC", NO_TIME),
    ("2026-06-21 -03:00", NO_TIME),
    ("2026-06-21 -00:00", NO_TIME),
    ("2026-06-21 -0000", NO_TIME),
    ("2026-06-21T-00:00", NO_TIME),
    ("2026-06-21-00:00", NOT_IN_A_FORM),
    ("2026-06-21-03:00", NOT_IN_A_FORM),
    ("20260621-0300", NOT_IN_A_FORM),
    ("2026-06-21+09:00", NO_TIME),
    ("2026-06-21,-00:00", NOT_IN_A_FORM),
    ("21 Jun 2026 -00:00", NO_TIME),
    ("June 21, 2026, -00:00", NO_TIME),
    ("2026-06-21 - 00:00", NOT_IN_A_FORM),
    ("2026/06/21-00:00", NOT_IN_A_FORM),
    ("2026/06/21+00:00", NO_TIME),
    ("2026-06-21T+09:00", NO_TIME),
    ("20260621Z", NO_TIME),
    ("Sunday, 21-Jun-2026, +0900", NO_TIME),
    ("2026-06-21 -0:00", NOT_IN_A_FORM),
    ("2026-06-21 -0:0", NOT_IN_A_FORM),
    ("2026-06-21 -00:00:00.0", NOT_IN_A_FORM),
    ("2026-06-21 -00:00 Sunday", NOT_IN_A_FORM),
    # a zone name (Z, UTC or GMT) with an offset of the grammar after a time, and other zone names
    ("2026-06-21 00:00 UTC+12:00", AMBIGUOUS_SIGN),
    ("2026-06-21 03:00 UTC+03:00", AMBIGUOUS_SIGN),
    ("2026-06-21 00:00 GMT-3", NOT_IN_A_FORM),
    ("2026-06-21 00:00 Z+12:00", AMBIGUOUS_SIGN),
    ("2026-06-21 00:00 KST+9", NOT_IN_A_FORM),
    ("2026-06-21 00:00 X+12:00", NOT_IN_A_FORM),
    ("2026-06-21 12:00 AM UTC+03:00", AMBIGUOUS_SIGN),
    ("00:00 UTC+03:00 2026-06-21", AMBIGUOUS_SIGN),
    ("2026-06-21T00:00Z-03", AMBIGUOUS_SIGN),
    ("2026-06-21 12 AM gmt +0900", AMBIGUOUS_SIGN),
    ("21 Jun 2026 0000 utc-0330", AMBIGUOUS_SIGN),
    ("2026-06-21 00:00 KST", NOT_IN_A_FORM),
    ("2026-06-21 00:00 XYZ", NOT_IN_A_FORM),
    ("2026-06-21 00:00 Asia/Seoul", NOT_IN_A_FORM),
    ("00:00 KST 2026-06-21", NOT_IN_A_FORM),
    ("00:00 KST 20260621 -00:00", NOT_IN_A_FORM),
    ("00:00KST20260621-00:00", NOT_IN_A_FORM),
    ("15:00BST12:00 AM21.06.2026+00:00", NOT_IN_A_FORM),
    # an offset whose hour or minute is out of range, named
    ("2026-06-21 00:00+24:00", "gives an offset whose hour 24 is not in 0–23"),
    ("2026-06-21 00:00-1260", "gives an offset whose minute 60 is not in 0–59"),
    ("2026-06-21 00:00+09:60", "gives an offset whose minute 60 is not in 0–59"),
    # a weekday or ordinal suffix that does not fit
    ("Monday, 21 June 2026", "names a 'Monday', while 2026-06-21 is a Sunday"),
    ("sat 2026-06-21", "names a 'sat', while 2026-06-21 is a Sunday"),
    ("21nd June 2026", "gives the day 21 the ordinal suffix 'nd'"),
    ("June 11st, 2026", "gives the day 11 the ordinal suffix 'st'"),
    # free text, and strings in no form
    ("June 21, 2026 at 00:00", NOT_IN_A_FORM),
    ("bad_date", NOT_IN_A_FORM),
    ("NaT", NOT_IN_A_FORM),
    ("nat", NOT_IN_A_FORM),
    ("", "is empty"),
    ("  ", "is empty"),
    ("00:00 JUNE-21-2026", NOT_IN_A_FORM),
    ("00:00 Jun-21-2026", NOT_IN_A_FORM),
    ("2026-6-21", NOT_IN_A_FORM),
    ("2026-06-21 0:00", NOT_IN_A_FORM),
    ("2026-06-21t00:00", NOT_IN_A_FORM),
    ("21 Jun 2026T00:00", NOT_IN_A_FORM),
    ("2026-06-21 12:00 a.m. -03:00", NOT_IN_A_FORM),
    ("2026-06-21 00:00 Sunday -0300", NOT_IN_A_FORM),
    ("2026-06-21 -0000/Sunday", NOT_IN_A_FORM),
    ("2026-06-21 00:00+12:00 (UTC)", NOT_IN_A_FORM),
    ("Jun 21 -2026", NOT_IN_A_FORM),
    ("June 2026 GMT", NOT_IN_A_FORM),
    ("21 Jun 26 -0300", NOT_IN_A_FORM),
    ("21 - Jun - 2026", NOT_IN_A_FORM),
    ("2262-04-12 00:00:00.000000001", NANOSECOND_RANGE + ";"),
    ("1677-09-21 00:00:00.000000001", NANOSECOND_RANGE + ";"),
    ("2262-04-12 00:00:00.000000001Z", NANOSECOND_RANGE + ";"),
    # with an offset, as written past an end while the UTC instant is within, or the other way round
    ("2262-04-11T23:50:00.000000001+01:00", NANOSECOND_RANGE + OFFSET_NEAR_RANGE),
    ("1677-09-21T00:10:00.000000001-01:00", NANOSECOND_RANGE + OFFSET_NEAR_RANGE),
    ("2262-04-11 23:47:16.854775807-01:00", NANOSECOND_RANGE + OFFSET_NEAR_RANGE),
    # a named-month date joined by both a space and '-'
    ("21 JUNE-2026", NOT_IN_A_FORM),
    ("21-Jun 2026", NOT_IN_A_FORM),
    ("Sunday, 21-June 2026 13:45", NOT_IN_A_FORM),
    # a zone after the date, with the time before it
    ("00:00 21 Jun 2026 UTC", NOT_IN_A_FORM),
    ("00:00 2026-06-21Z", NOT_IN_A_FORM),
    # a word after AM/PM that is no zone
    ("2026-06-21 7PMX", NOT_IN_A_FORM),
    # neighbours of the forms above: a shape's reason only for the whole shape
    ("2026-06T -00:00", NOT_IN_A_FORM),
    ("2026-06T-00:00:00.0", NOT_IN_A_FORM),
    ("2026-06T-00:00 Sunday", NOT_IN_A_FORM),
    ("2026-06T-00:00,0", NOT_IN_A_FORM),
    ("2026-06T+09:00", NOT_IN_A_FORM),
    ("2026-06T +09:00", NOT_IN_A_FORM),
    ("2026-06T+09:00 Sunday", NOT_IN_A_FORM),
    ("2026-06T+09", NOT_IN_A_FORM),
    ("2026-06+09", NOT_IN_A_FORM),
    ("2026-06+09:00", NOT_IN_A_FORM),
    ("2026-06T 00:00", NOT_IN_A_FORM),
    ("2026-06 -09:00", NOT_IN_A_FORM),
    ("2026-06-09:00", NOT_IN_A_FORM),
    ("2026-06 T", NOT_IN_A_FORM),
    ("2026-06 T00:00", NOT_IN_A_FORM),
    ("2026-06-21T -00:00", NOT_IN_A_FORM),
    ("2026-06-21T-00:00 Sunday", NOT_IN_A_FORM),
    ("2026-06-21+09", NO_TIME),
    ("2026-06-21TZ", NO_TIME),
    ("2026-06-21T", NOT_IN_A_FORM),
    ("2026-06-21T 0000", NOT_IN_A_FORM),
    ("2026-06-21 00:00+09:00 Sunday", NOT_IN_A_FORM),
    ("2026-06TUTC+09:00", NOT_IN_A_FORM),
    ("2026-06-21TUTC+09:00", NOT_IN_A_FORM),
    ("2026-06-21T00:00 UTC+09:00", AMBIGUOUS_SIGN),
    ("21, 2026T+0900", NOT_IN_A_FORM),
    ("00:00T+1200, sun 21 Jun 2026", NOT_IN_A_FORM),
    ("00:00A+1200 THURSDAY, 2026-01-01", NOT_IN_A_FORM),
    ("00:00 +05:30, Sunday, 2026-06s-21", NOT_IN_A_FORM),
    ("13:45:30TUTC Tuesday, 2028-02-29", NOT_IN_A_FORM),
    ("00:00 U3TC, sun 21-Jun-2026", NOT_IN_A_FORM),
    ("2026-06-21 00:00TZ", NOT_IN_A_FORM),
    ("21 -Jun-2026", NOT_IN_A_FORM),
    ("21-Jun -2026", NOT_IN_A_FORM),
    ("21 -Jun -2026", NOT_IN_A_FORM),
    ("2026-06 -09", NOT_IN_A_FORM),
    ("00:00 1st", NOT_IN_A_FORM),
    ("21 Jun 00:00+0000", NOT_IN_A_FORM),
    ("June 0000Z", NOT_IN_A_FORM),
    ("June 2026Z", NOT_IN_A_FORM),
    ("June 0000+09:00", NOT_IN_A_FORM),
    ("June 000000+09:00", NOT_IN_A_FORM),
    ("0000Z 31", NOT_IN_A_FORM),
    ("21 Jun 123000", NOT_IN_A_FORM),
    ("21 Jun 26 -03", NOT_IN_A_FORM),
    ("21 Jun 26 -03:00", NOT_IN_A_FORM),
    ("21 Jun 26-0300", NOT_IN_A_FORM),
    ("Jun 21 26 -0300", NOT_IN_A_FORM),
    ("21-Jun-26 -0300", NOT_IN_A_FORM),
    ("June 21, 26 -0300", NOT_IN_A_FORM),
    # strings that once got a reason that was not true of them
    ("June 21 12 PM", NOT_IN_A_FORM),
    ("12 PM June 21", NOT_IN_A_FORM),
    ("June 21 12:00 PM", NOT_IN_A_FORM),
    ("21st-06-2026", NOT_IN_A_FORM),
    ("21 Jun 26 1200Z", NOT_IN_A_FORM),
    ("21 Jun 26 12:00Z", NOT_IN_A_FORM),
    ("2026T", NOT_IN_A_FORM),
    ("2026-06T", NOT_IN_A_FORM),
    # letters and digits outside ASCII ('ſ' folds to 's'; Arabic-Indic and full-width digits)
    ("21 Auguſt 2026", NOT_IN_A_FORM),
    ("ſunday 2026-06-21", NOT_IN_A_FORM),
    ("٢٠٢٦-06-21", NOT_IN_A_FORM),
    ("2026-06-21 １３:45", NOT_IN_A_FORM),
    ("21 Jun 2026 13:45 ＵＴＣ", NOT_IN_A_FORM),
]


def string_result(text: str) -> pd.Timestamp | str:
    """What ``calendar_time`` gives for ``text`` on each host: the Timestamp, or the error; the same on every host."""
    from enex_analysis.solar_site import calendar_time

    results: list[pd.Timestamp | str] = []
    for host in HOSTS:
        with host_time_zone(host), warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                results.append(calendar_time(text))
            except ValueError as err:
                results.append(str(err))
    assert all(type(r) is type(results[0]) and r == results[0] for r in results), results
    if isinstance(results[0], pd.Timestamp):
        assert all(r.tzinfo == results[0].tzinfo for r in results)  # type: ignore[union-attr]
    return results[0]


@pytest.mark.parametrize(("text", "expected"), ACCEPTED, ids=[text for text, _ in ACCEPTED])
def test_a_start_time_string_in_an_accepted_form_is_the_instant_of_its_fields(text, expected):
    """The Timestamp equals the one built from the written fields, with the same zone, on every host."""
    read = string_result(text)
    assert isinstance(read, pd.Timestamp) and read == expected
    assert read.tzinfo == expected.tzinfo and read.utcoffset() == expected.utcoffset()
    assert (read.year, read.month, read.day, read.hour, read.minute, read.second) == (
        expected.year,
        expected.month,
        expected.day,
        expected.hour,
        expected.minute,
        expected.second,
    )
    assert (read.microsecond, read.nanosecond) == (expected.microsecond, expected.nanosecond)


@pytest.mark.parametrize(("text", "reason"), REJECTED, ids=[text or "empty" for text, _ in REJECTED])
def test_a_start_time_string_in_no_accepted_form_is_a_named_value_error(text, reason):
    """The message names the field, shows the value, says why and lists the forms, the same on every host."""
    from enex_analysis.solar_site import START_TIME_FORMS

    message = string_result(text)
    assert isinstance(message, str)
    assert message.startswith(f"start_time = {text!r} {reason}")
    assert message.endswith(f"; a start_time string is {START_TIME_FORMS}")


# ------------------------------------------------- a specific reason for a string in no form holds of it
#
# A string in no form gets a specific reason only when it is empty or is the whole of one of four shapes of a common
# mistake; any other gets "is not in any of the accepted forms".  Each shape has a predicate here, written without
# the module's patterns: it cuts the string into a date, a time and a zone at each possible place and checks each
# part with its own small pattern.  A shape's reason must be given exactly when its predicate holds of a string in no
# form, and every generated instance of the shape must get it.

MONTH_WORDS = {
    word
    for full in (
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    )
    for word in (full, full[:3])
}
WEEKDAY_WORDS = {
    word
    for full in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
    for word in (full, full[:3])
}
NAMED = re.ASCII | re.IGNORECASE
MONTH_ALT = "(?:" + "|".join(sorted(MONTH_WORDS, key=len, reverse=True)) + ")(?![A-Za-z])"
WEEKDAY_ALT = "(?:" + "|".join(sorted(WEEKDAY_WORDS, key=len, reverse=True)) + ")(?![A-Za-z])"
DAY_NUMBER = "[0-9]{1,2}(?:st|nd|rd|th)?"
ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8}")
OTHER_DATE = re.compile(
    r"[0-9]{4}/[0-9]{2}/[0-9]{2}|[0-9]{4}\.[0-9]{2}\.[0-9]{2}|[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{4}"
    rf"|{DAY_NUMBER} {MONTH_ALT} [0-9]{{4}}|{DAY_NUMBER}-{MONTH_ALT}-[0-9]{{4}}|{MONTH_ALT} {DAY_NUMBER},? [0-9]{{4}}",
    NAMED,
)
SLASHED_DATE = re.compile(r"[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}")
TIME_COLON = re.compile(r"[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:[.,][0-9]+)?)?")
TIME_24 = re.compile(rf"{TIME_COLON.pattern}|[0-9]{{4}}(?:[0-9]{{2}}(?:[.,][0-9]+)?)?")
TIME_12 = re.compile(r"[0-9]{1,2}(?::[0-9]{2}(?::[0-9]{2})?)? ?(?:am|pm)", NAMED)
ZONE_NAMES = ("z", "utc", "gmt")
OFFSET = re.compile(r"[+-][0-9]{2}(?::?[0-9]{2})?")


def cuts(text: str) -> list[tuple[str, str]]:
    """Every way to cut ``text`` in two."""
    return [(text[:i], text[i:]) for i in range(len(text) + 1)]


def is_zone(text: str) -> bool:
    """Z, UTC or GMT (any case), or a signed offset ±HH:MM, ±HHMM or ±HH."""
    return text.lower() in ZONE_NAMES or OFFSET.fullmatch(text) is not None


def is_dated(text: str, date: re.Pattern[str]) -> bool:
    """``text`` is a date of ``date``, perhaps after a weekday and an optional comma, then a space."""
    weekday = re.match(rf"{WEEKDAY_ALT},? ", text, NAMED)
    return date.fullmatch(text) is not None or (
        weekday is not None and date.fullmatch(text[weekday.end() :]) is not None
    )


def is_clock(text: str, zone: Callable[[str], bool], twelve: bool = True, colons: bool = False) -> bool:
    """A 24-hour time (with colons only, if ``colons``) or a 12-hour one (if ``twelve``), then what ``zone`` accepts."""
    for time_part, rest in cuts(text):
        timed = (TIME_COLON if colons else TIME_24).fullmatch(time_part) or (twelve and TIME_12.fullmatch(time_part))
        if timed and zone(rest):
            return True
    return False


def a_zone_after_a_time(rest: str) -> bool:
    """Nothing, or a zone right after a time, perhaps after one space."""
    return rest == "" or is_zone(rest) or (rest[:1] == " " and is_zone(rest[1:]))


def a_name_with_an_offset(rest: str) -> bool:
    """Z, UTC or GMT then a signed offset, perhaps after a space before the name and between the two."""
    pairs = cuts(rest.removeprefix(" "))
    return any(name.lower() in ZONE_NAMES and OFFSET.fullmatch(offset.removeprefix(" ")) for name, offset in pairs)


def arranged(text: str, date: re.Pattern[str], zone: Callable[[str], bool], alone: bool, iso: bool) -> bool:
    """``text`` is a date of ``date`` alone (if ``alone``), with a clock after it or before it joined by a space or
    ', ', or (if ``iso``) joined by 'T' to a 24-hour clock; the clock's zone is what ``zone`` accepts."""
    if alone and is_dated(text, date):
        return True
    for i, ch in enumerate(text):
        for join in (" ", ", "):
            if text.startswith(join, i):
                head, tail = text[:i], text[i + len(join) :]
                if (is_dated(head, date) and is_clock(tail, zone)) or (is_clock(head, zone) and is_dated(tail, date)):
                    return True
        if iso and ch == "T" and is_dated(text[:i], date) and is_clock(text[i + 1 :], zone, twelve=False):
            return True
    return False


def slashed_date(text: str) -> bool:
    """D/M/YYYY or M/D/YYYY in place of a date of the grammar, alone or with a time and zone."""
    return arranged(text, SLASHED_DATE, a_zone_after_a_time, alone=True, iso=False)


def time_only(text: str) -> bool:
    """A time with colons or AM/PM and perhaps its zone, with no date; digits alone may be a date (a year, YYMMDD)."""
    return is_clock(text, a_zone_after_a_time, colons=True)


def zone_without_time(text: str) -> bool:
    """A date of the grammar, then a space, ', ', 'T' (after an ISO date) or, before a name or a '+', nothing, then a
    zone, and no time: a '-' right after the date may join a time to it."""
    for head, rest in cuts(text):
        for date in (ISO_DATE, OTHER_DATE):
            if not is_dated(head, date):
                continue
            joins = ["", " ", ", "] + (["T"] if date is ISO_DATE else [])
            zoned = [join for join in joins if rest.startswith(join) and rest != join and is_zone(rest[len(join) :])]
            if any(join or rest[:1] != "-" for join in zoned):
                return True
    return False


def name_with_offset(text: str) -> bool:
    """A date and time of the grammar whose zone is Z, UTC or GMT followed by a signed offset."""
    return arranged(text, ISO_DATE, a_name_with_an_offset, alone=False, iso=True) or arranged(
        text, OTHER_DATE, a_name_with_an_offset, alone=False, iso=False
    )


#: Each shape's reason and its predicate, on the whitespace-collapsed string.
SHAPES: dict[str, Callable[[str], bool]] = {
    SLASHED: slashed_date,
    NO_DATE: time_only,
    NO_TIME: zone_without_time,
    AMBIGUOUS_SIGN: name_with_offset,
}

#: The parts the instances of each shape are made of: the date forms (with a weekday), times and zones.
SHAPE_DATES = [
    "2026-06-21",
    "20260621",
    "2026/06/21",
    "2026.06.21",
    "21.6.2026",
    "21 Jun 2026",
    "21st-June-2026",
    "June 21, 2026",
    "jun 21st 2026",
    "Sunday, 2026-06-21",
    "sun 21 Jun 2026",
]
SHAPE_TIMES = [
    "00:00",
    "13:45:30",
    "13:45:30,123456789",
    "0000",
    "134530",
    "134530.5",
    "12 AM",
    "1:30PM",
    "11:59:59 pm",
]
SHAPE_ZONES = ["Z", "utc", "GMT", "+09:00", "-0330", "+14", "-00:00"]
SHAPE_SLASHED = ["06/21/2026", "21/6/2026", "1/2/2026", "Sunday, 06/21/2026"]
SHAPE_NAMED_OFFSETS = ["UTC+09:00", "utc -0330", "Z-03", "GMT+14", "z +00:00"]


def shape_instances() -> dict[str, list[str]]:
    """Strings of each shape, built from its parts in every arrangement the shape allows."""
    clocks = SHAPE_TIMES + [f"{t}{s}{z}" for t in SHAPE_TIMES for z in SHAPE_ZONES for s in ("", " ")]
    named = [f"{t}{s}{z}" for t in SHAPE_TIMES for z in SHAPE_NAMED_OFFSETS for s in ("", " ")]
    named_24 = [f"{t}{s}{z}" for t in SHAPE_TIMES[:6] for z in SHAPE_NAMED_OFFSETS for s in ("", " ")]
    iso = [d for d in SHAPE_DATES if ISO_DATE.fullmatch(d.split(", ")[-1])]

    def arrangements(dates: list[str], times: list[str], alone: bool) -> list[str]:
        made = list(dates) if alone else []
        made += [f"{d}{j}{t}" for d in dates for t in times for j in (" ", ", ")]
        made += [f"{t}{j}{d}" for d in dates for t in times for j in (" ", ", ")]
        return made

    return {
        SLASHED: arrangements(SHAPE_SLASHED, clocks, alone=True),
        NO_DATE: [c for c in clocks if not re.match(r"[0-9]{4}", c)],
        NO_TIME: [f"{d}{j}{z}" for d in SHAPE_DATES for z in SHAPE_ZONES for j in ("", " ", ", ") if j or z[0] != "-"]
        + [f"{d}T{z}" for d in iso for z in SHAPE_ZONES],
        AMBIGUOUS_SIGN: arrangements(SHAPE_DATES, named, alone=False) + [f"{d}T{c}" for d in iso for c in named_24],
    }


#: The seed strings of the neighbour family: each date form with its joins, times, zones and a weekday tail.
NEIGHBOUR_DATES = [
    "2026-06-21",
    "20260621",
    "2026/06/21",
    "2026.06.21",
    "21.6.2026",
    "21 Jun 2026",
    "21-Jun-2026",
    "June 21, 2026",
    "06/21/2026",
    "2026-06",
    "2026",
]
NEIGHBOUR_TIMES = ["00:00", "0000", "00:00:00.5", "12 AM"]
NEIGHBOUR_ZONES = ["", "Z", "UTC", "+09:00", "-00:00", "+0900", "-03", "UTC+09:00", "Z-03"]


def neighbour_seeds() -> list[str]:
    """Every date form alone, with a zone, with a time and zone after it ('T', ' ' or ', ') or before it, and every
    time and zone alone."""
    seeds = [f"{clock}{zone}" for clock in NEIGHBOUR_TIMES for zone in NEIGHBOUR_ZONES]
    for date, zone, tail in itertools.product(NEIGHBOUR_DATES, NEIGHBOUR_ZONES, ["", " Sunday"]):
        for join in ("T", " ", ", "):
            seeds.append(f"{date}{join}{zone}{tail}" if zone else f"{date}{tail}")
            seeds += [f"{date}{join}{clock}{zone}{tail}" for clock in NEIGHBOUR_TIMES]
        seeds += [f"00:00{zone}{join}{date}{tail}" for join in (" ", ", ")]
    return list(dict.fromkeys(seeds))


def one_edit_away(text: str) -> set[str]:
    """``text`` after one edit: a space inserted or removed around 'T', ',' or a sign; the sign swapped; a fraction
    or a weekday tail added; one part (a run of digits or of letters, or one other character) dropped."""
    edits = {text + ".0", text + ",0", text + " Sunday", text + ", Sunday"}
    for i, ch in enumerate(text):
        if ch in "T,+-":
            edits |= {text[:i] + " " + text[i:], text[: i + 1] + " " + text[i + 1 :]}
            if i > 0 and text[i - 1] == " ":
                edits.add(text[: i - 1] + text[i:])
            if text[i + 1 : i + 2] == " ":
                edits.add(text[: i + 1] + text[i + 2 :])
        if ch in "+-":
            edits.add(text[:i] + ("-" if ch == "+" else "+") + text[i + 1 :])
    edits |= {text[: m.start()] + text[m.end() :] for m in re.finditer(r"[0-9]+|[A-Za-z]+|.", text)}
    return edits - {text}


def neighbour_family() -> list[str]:
    """The seeds and every string one edit away from one (about 60,000 strings)."""
    return sorted({edited for seed in neighbour_seeds() for edited in (seed, *one_edit_away(seed))})


def reason_given(text: str) -> str | None:
    """The reason ``calendar_time`` gives for rejecting ``text`` (without the value and the forms), or None."""
    from enex_analysis.solar_site import calendar_time

    try:
        calendar_time(text)
    except ValueError as err:
        body = str(err).split("; a start_time string is ")[0]
        return body.removeprefix(f"start_time = {text!r} ")
    return None


def shape_disagreements(texts: list[str]) -> dict[str, list[str]]:
    """The strings of ``texts`` given a shape's reason without its predicate, or not given it with it (accepted or
    given any other reason), by shape."""
    wrong: dict[str, list[str]] = {}
    for text in texts:
        reason = reason_given(text) or ""
        spaced = " ".join(text.split())
        for start, predicate in SHAPES.items():
            if reason.startswith(start) != predicate(spaced):
                wrong.setdefault(start, []).append(text)
    return wrong


def test_a_shape_reason_of_the_rejection_table_is_given_exactly_when_its_predicate_holds():
    """Every shape's reason is in the table, and each table string gets a shape's reason exactly when it has it."""
    assert {start for start in SHAPES if any(reason == start for _, reason in REJECTED)} == set(SHAPES)
    assert shape_disagreements([text for text, _ in REJECTED]) == {}


def test_a_shape_reason_is_given_exactly_when_its_predicate_holds_over_the_neighbours_of_every_form():
    """Over the neighbours of every date form, time and zone, the shape reasons and the predicates agree.

    The family covers the strings that once got a reason that was not true
    of them: a date missing its year beside a 12-hour clock, an ordinal day
    in a numeric date, a short year before an HHMM time with a zone, a bare
    ISO 'T', an invalid minute.
    """
    family = neighbour_family()
    assert len(family) > 50_000
    assert shape_disagreements(family) == {}


@pytest.mark.parametrize("reason", list(SHAPES))
def test_every_instance_of_a_shape_gets_its_reason(reason):
    """Each string built from the shape's parts holds its predicate and gets its reason, and no other shape's."""
    instances = shape_instances()[reason]
    assert len(instances) > 50
    for text in instances:
        assert SHAPES[reason](text), text
        assert (reason_given(text) or "").startswith(reason), (text, reason_given(text))
        assert not any(predicate(text) for start, predicate in SHAPES.items() if start != reason), text


@pytest.mark.parametrize(
    ("predicate", "holds", "fails"),
    [
        (slashed_date, "Sunday, 06/21/2026 12 AM UTC", "06/21/26"),
        (slashed_date, "00:00+09:00 6/21/2026", "06/21/2026T00:00"),
        (time_only, "12 AM UTC", "2026Z"),
        (time_only, "13:45:30", "134530"),
        (time_only, "1:30PM", "June 21 12 PM"),
        (zone_without_time, "2026-06-21T+09:00", "2026-06-21T -00:00"),
        (zone_without_time, "June 21, 2026, -00:00", "00:00 2026-06-21Z"),
        (zone_without_time, "2026-06-21+09:00", "2026-06-21-03:00"),
        (name_with_offset, "2026-06-21T00:00Z-03", "2026-06-21TUTC+09:00"),
        (name_with_offset, "2026-06-21 12 AM gmt +0900", "2026-06-21 00:00 KST+9"),
        (name_with_offset, "Sunday 2026-12-31 00:00 UTC+09", "Sunday 2026-12-31 00:00"),
    ],
)
def test_a_shape_predicate_tells_its_shape_from_a_neighbour(predicate, holds, fails):
    """Each predicate holds of a string of its shape and not of a neighbour that is no instance of it."""
    assert predicate(holds) and not predicate(fails)


# ------------------------------------------------- a value that cannot be inspected is a named error


class UnwritableText(str):
    """A ``str`` whose ``__repr__`` raises."""

    def __repr__(self) -> str:
        raise RuntimeError("text representation failed")


class Unwritable:
    """An object whose ``__repr__`` raises."""

    def __repr__(self) -> str:
        raise RuntimeError("object representation failed")


class Referent:
    """An object a weak proxy can refer to."""


def expired_proxy() -> Any:
    """A :func:`weakref.proxy` whose referent is gone: ``isinstance`` on it raises ``ReferenceError``."""
    referent = Referent()
    proxy = weakref.proxy(referent)
    del referent
    with pytest.raises(ReferenceError):
        isinstance(proxy, str)  # noqa: B015 - the check itself is what raises
    return proxy


HOSTILE_VALUES = {
    "str-repr-raises": lambda: UnwritableText("2026-02-29"),
    "expired-weak-proxy": expired_proxy,
    "object-array-repr-raises": lambda: np.array([Unwritable()], dtype=object),
    "list": lambda: ["2026-06-21"],
    "10**5000": lambda: 10**5000,
    "generic-datetime64": generic_datetime64,
}


@pytest.mark.parametrize("make", HOSTILE_VALUES.values(), ids=HOSTILE_VALUES.keys())
def test_a_start_time_that_cannot_be_inspected_or_written_is_a_value_error_naming_the_field(make):
    """``calendar_time`` and a model's ``start_time`` name the field for any value, never raising another error."""
    from enex_analysis.solar_site import calendar_time

    value = make()
    for name, call in [
        ("collector start_time", partial(calendar_time, value, "collector start_time")),
        ("start_time", partial(solar_model, "EB_STC_tank", value)),
    ]:
        with warnings.catch_warnings(), python_digit_limit(4300):
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as err:
                call()
        assert type(err.value) is ValueError
        assert str(err.value).startswith(f"{name} ")


@pytest.mark.parametrize("field", ["latitude", "longitude", "utc_offset_h"])
@pytest.mark.parametrize("make", HOSTILE_VALUES.values(), ids=HOSTILE_VALUES.keys())
def test_a_site_field_that_cannot_be_inspected_or_written_is_a_value_error_naming_the_field(make, field):
    """Each ``Site`` field names itself for any value, an integer past the digit limit included."""
    from enex_analysis.solar_site import Site

    numbers = dict(zip(("latitude", "longitude", "utc_offset_h"), LONDON, strict=True)) | {field: make()}
    with warnings.catch_warnings(), python_digit_limit(4300):
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as err:
            Site(**numbers)
    assert type(err.value) is ValueError and str(err.value).startswith(f"site {field} must be a real number")


def test_an_expired_proxy_start_time_is_chained_from_its_reference_error():
    """The named error keeps the exception that inspecting the value raised."""
    from enex_analysis.solar_site import calendar_time

    with pytest.raises(ValueError, match="^collector start_time must be a calendar time: a str") as err:
        calendar_time(expired_proxy(), "collector start_time")
    assert isinstance(err.value.__cause__, ReferenceError)


class ForeignValueError(ValueError):
    """A ``ValueError`` raised inside a reader by something other than its own checks."""


class RefusingPattern:
    """A stand-in for a compiled pattern whose match raises :class:`ForeignValueError`."""

    def fullmatch(self, text: str) -> None:
        raise ForeignValueError("pattern refused")


@pytest.mark.parametrize(
    ("start_time", "target", "replacement"),
    [
        ("2026-06-21", "_REDUCED_DATE", RefusingPattern()),
        (np.datetime64("2026-06-21", "D"), "_stored", ForeignValueError("stored count refused")),
    ],
    ids=["string reader", "datetime64 reader"],
)
def test_a_value_error_raised_inside_a_reader_is_wrapped_in_the_named_error_not_passed_on(
    monkeypatch, start_time, target, replacement
):
    """Only a reader's own rejection is raised with its message; any other ``ValueError`` is wrapped and chained."""
    from enex_analysis import solar_site

    if isinstance(replacement, Exception):

        def refuse(*args: Any) -> None:
            raise replacement

        monkeypatch.setattr(solar_site, target, refuse)
    else:
        monkeypatch.setattr(solar_site, target, replacement)
    with pytest.raises(ValueError) as err:
        solar_site.calendar_time(start_time, "collector start_time")
    assert type(err.value) is ValueError
    assert str(err.value).startswith("collector start_time must be a calendar time this module can read, got ")
    assert isinstance(err.value.__cause__, ForeignValueError)


@pytest.mark.parametrize(
    ("start_time", "cause"),
    [
        ("2026-06-21 00:00 UTC+09:00", None),
        ("2263-01-01 00:00:00.000000001", pd.errors.OutOfBoundsDatetime),
        (np.datetime64("NaT", "D"), None),
    ],
    ids=["zone name with an offset", "past the nanosecond range", "NaT datetime64"],
)
def test_a_readers_own_rejection_is_a_plain_value_error_keeping_its_chain(start_time, cause):
    """A reader's rejection reaches the caller as exactly ``ValueError``, chained as the reader chained it.

    Its traceback still ends in the reader that rejected the value.
    """
    from enex_analysis.solar_site import calendar_time

    with pytest.raises(ValueError) as err:
        calendar_time(start_time, "collector start_time")
    assert type(err.value) is ValueError and str(err.value).startswith("collector start_time ")
    assert err.traceback[-1].name in {"_parse_text", "_exact_datetime64"}
    if cause is None:
        assert err.value.__cause__ is None
        assert err.value.__suppress_context__ or err.value.__context__ is None  # no internal exception is shown
    else:
        assert isinstance(err.value.__cause__, cause)


@pytest.mark.parametrize(
    "start_time",
    [np.array("2026-06-21"), np.array(np.datetime64("2026-06-21")), datetime.time(0, 0), ("2026-06-21",)],
    ids=["0-d-str-array", "0-d-datetime64-array", "time-of-day", "tuple"],
)
def test_a_start_time_of_another_type_is_rejected_before_pandas_reads_it(start_time):
    """Only a str, datetime, date, datetime64 or Timestamp is read; a 0-d array is not unwrapped."""
    from enex_analysis.solar_site import calendar_time

    with pytest.raises(ValueError) as err:
        calendar_time(start_time, "collector start_time")
    assert str(err.value).startswith(
        "collector start_time must be a calendar time: a str, datetime.datetime, datetime.date, numpy.datetime64 or "
        "pandas.Timestamp"
    )


@pytest.mark.parametrize(
    "start_time",
    [np.str_("2026-06-21"), pd.Timestamp("2026-06-21"), datetime.datetime(2026, 6, 21), datetime.date(2026, 6, 21)],
    ids=["np.str_", "Timestamp", "datetime", "date"],
)
def test_a_subclass_of_a_read_type_is_read_as_it(start_time):
    """``np.str_`` is a ``str`` and ``pandas.Timestamp`` a ``datetime``: each is the midnight it names."""
    from enex_analysis.solar_site import calendar_time

    assert calendar_time(start_time) == pd.Timestamp("2026-06-21")


class ReadDate(datetime.date):
    """A ``date`` subclass a weak proxy can refer to."""


class ReadClock(datetime.datetime):
    """A ``datetime`` subclass a weak proxy can refer to."""


class ClaimsDatetime64:
    """An object that reports ``numpy.datetime64`` as its class and converts to a datetime64 array."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:  # type: ignore[override]
        return np.datetime64

    def __array__(self, *args: Any, **kwargs: Any) -> Any:
        return np.array("2026-06-21", dtype="datetime64[D]")


@pytest.fixture
def timestamp_calls(monkeypatch) -> list[tuple]:
    """The calls ``pandas.Timestamp`` receives, counted while it still builds every Timestamp."""
    calls: list[tuple] = []
    original = pd.Timestamp

    def counting(*args: Any, **kwargs: Any) -> pd.Timestamp:
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "Timestamp", counting)
    return calls


@pytest.mark.parametrize(
    "referent",
    [ReadDate(2026, 6, 21), pd.Timestamp("2026-06-21"), ReadClock(2026, 6, 21)],
    ids=["date-subclass", "Timestamp", "datetime-subclass"],
)
def test_a_live_proxy_start_time_is_rejected_before_pandas_reads_it(referent, timestamp_calls):
    """A live :func:`weakref.proxy` reports its referent's class, but its own type is no read type: pandas is never
    called, and the named error says so."""
    from enex_analysis.solar_site import calendar_time

    proxy = weakref.proxy(referent)
    assert isinstance(proxy, datetime.date)  # the reported class, which the check must not follow
    with pytest.raises(ValueError, match="^collector start_time must be a calendar time: a str") as err:
        calendar_time(proxy, "collector start_time")
    assert type(err.value) is ValueError and err.value.__cause__ is None
    assert timestamp_calls == []


def test_a_value_claiming_to_be_a_datetime64_is_rejected_by_the_reader_and_the_model_clock(timestamp_calls):
    """An object whose ``__class__`` claims ``numpy.datetime64`` is no datetime64: its own type decides."""
    from enex_analysis.solar_site import Site, SolarClock, calendar_time

    value = ClaimsDatetime64()
    assert isinstance(value, np.datetime64) and not issubclass(type(value), np.datetime64)
    with pytest.raises(ValueError, match="^start_time must be a calendar time: a str"):
        calendar_time(value)
    with pytest.raises(ValueError, match="^start_time must be a calendar time: a str"):
        SolarClock.require(Site(*LONDON), value, "collector")
    assert timestamp_calls == []


@pytest.mark.parametrize(
    "start_time",
    [UnwritableText("2026-06-21"), np.str_("2026-06-21"), np.datetime64("2026-06-21"), stored(18, "15m")],
    ids=["str-subclass", "np.str_", "datetime64", "multiplied-datetime64"],
)
def test_a_reader_is_handed_a_copy_of_exactly_its_type(monkeypatch, start_time):
    """The string reader sees a copy that is exactly a ``str``, the datetime64 reader one that is exactly a
    ``numpy.datetime64``.  NumPy hands back a base ``numpy.datetime64`` from a subclass's constructor, so no
    subclass instance is made here; the guard on the copy's type is tested with a stub below."""
    from enex_analysis import solar_site

    seen: list[Any] = []
    for target in ("_parse_text", "_exact_datetime64"):
        original = getattr(solar_site, target)

        def reader(value: Any, name: str, original: Callable[..., pd.Timestamp] = original) -> pd.Timestamp:
            seen.append(value)
            return original(value, name)

        monkeypatch.setattr(solar_site, target, reader)
    solar_site.calendar_time(start_time)
    assert [type(value) for value in seen] == [str if isinstance(start_time, str) else np.datetime64]
    assert seen[0] is not start_time


class ObjectArrayNumpy:
    """NumPy, except that ``array`` holds the value's Python item: a ``datetime.date`` for a ``datetime64[D]``."""

    def __getattr__(self, attr: str) -> Any:
        return getattr(np, attr)

    @staticmethod
    def array(value: Any) -> Any:
        return np.array(value.item(), dtype=object)


def test_a_copy_that_is_not_exactly_the_read_type_is_refused_before_the_reader(monkeypatch):
    """Were the datetime64 copy anything but a ``numpy.datetime64``, ``calendar_time`` refuses it unread."""
    from enex_analysis import solar_site

    read: list[Any] = []
    monkeypatch.setattr(solar_site, "np", ObjectArrayNumpy())
    monkeypatch.setattr(solar_site, "_exact_datetime64", lambda value, name: read.append(value))
    with pytest.raises(ValueError, match="^start_time must be a calendar time: a str"):
        solar_site.calendar_time(np.datetime64("2026-06-21"))
    assert read == []


@pytest.mark.parametrize(
    ("start_time", "reader"),
    [
        ("2026-06-21", "this module"),
        (np.datetime64("2026-06-21"), "this module"),
        (ReadDate(2026, 6, 21), "pandas.Timestamp"),
    ],
    ids=["string", "datetime64", "date"],
)
def test_a_value_error_from_pandas_inside_a_reader_is_wrapped_with_that_very_cause(monkeypatch, start_time, reader):
    """A ``ValueError`` other than pandas' range error, raised while the Timestamp is built, is no range failure:
    it reaches the named conversion error, which keeps that exception as its cause."""
    from enex_analysis.solar_site import calendar_time

    problem = ValueError("unrelated error")

    def refuse(*args: Any, **kwargs: Any) -> pd.Timestamp:
        raise problem

    monkeypatch.setattr(pd, "Timestamp", refuse)
    with pytest.raises(ValueError) as err:
        calendar_time(start_time, "collector start_time")
    assert type(err.value) is ValueError
    assert str(err.value).startswith(f"collector start_time must be a calendar time {reader} can read, got ")
    assert err.value.__cause__ is problem


def test_pandas_range_error_for_a_datetime64_is_named_and_kept_as_the_cause(monkeypatch):
    """When pandas refuses every resolution for its range, the datetime64 is rejected by name, chained from it."""
    from enex_analysis.solar_site import calendar_time

    problem = pd.errors.OutOfBoundsDatetime("out of bounds")

    def refuse(*args: Any, **kwargs: Any) -> pd.Timestamp:
        raise problem

    monkeypatch.setattr(pd, "Timestamp", refuse)
    with pytest.raises(ValueError) as err:
        calendar_time(np.datetime64("2026-06-21"), "collector start_time")
    assert str(err.value) == (
        "collector start_time = np.datetime64('2026-06-21') lies outside the range pandas.Timestamp holds, "
        "even in seconds"
    )
    assert err.value.__cause__ is problem


class FloatRefusingConversion(float):
    """A ``float`` that can be written but whose ``__float__`` raises."""

    def __float__(self) -> float:
        raise TypeError("conversion failed")


class IntRefusingConversion(int):
    """An ``int`` that can be written but whose ``__float__`` raises."""

    def __float__(self) -> float:
        raise ValueError("not convertible")


@pytest.mark.parametrize(
    "make", [lambda: FloatRefusingConversion(37.0), lambda: IntRefusingConversion(1)], ids=["float", "int"]
)
@pytest.mark.parametrize("field", ["latitude", "longitude", "utc_offset_h", "collector longitude"])
def test_a_real_number_whose_conversion_raises_is_a_value_error_naming_the_field(field, make):
    """A subclass of a real number type passes the type check; if its conversion raises, the named error says so
    and keeps the exception as its cause, for each ``Site`` field and for a device field a model checks."""
    from enex_analysis.solar_site import Site

    value = make()
    if field == "collector longitude":
        stc = SolarThermalCollector()
        model = GasBoilerTank(stc=stc, stc_mode="tank_circuit", dV_mix_w_out_max=1e-4, **london_clock())
        stc.longitude = value
        call: Callable[[], object] = partial(model.analyze_dynamic, 60, 60, 45.0, [], [20.0])
        name = "collector longitude"
    else:
        call = partial(
            Site, **(dict(zip(("latitude", "longitude", "utc_offset_h"), LONDON, strict=True)) | {field: value})
        )
        name = f"site {field}"
    with pytest.raises(ValueError) as err:
        call()
    assert type(err.value) is ValueError
    assert str(err.value) == f"{name} must be a real number float() can convert, got {value!r} ({type(value).__name__})"
    assert type(err.value.__cause__) in (TypeError, ValueError) and str(err.value.__cause__) in (
        "conversion failed",
        "not convertible",
    )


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


def test_the_listed_forms_name_every_date_time_and_zone_form():
    """The forms the message lists are those the grammar reads, and the list is public."""
    from enex_analysis import solar_site
    from enex_analysis.solar_site import START_TIME_FORMS

    assert "START_TIME_FORMS" in solar_site.__all__
    for form in ["YYYY-MM-DD", "YYYYMMDD", "YYYY/MM/DD", "YYYY.MM.DD", "D.M.YYYY", "'21 Jun 2026'"]:
        assert form in START_TIME_FORMS
    for form in ["'21-Jun-2026'", "'June 21, 2026'", "HH:MM[:SS[.f]]", "HHMM[SS[.f]]", "h[:MM[:SS]] AM/PM"]:
        assert form in START_TIME_FORMS
    for form in ["Z, UTC, GMT", "±HH:MM", "±HHMM", "±HH"]:
        assert form in START_TIME_FORMS


#: What the list must say about each form beyond naming it, and the readings that show the grammar holds to it.
FORM_CONSTRAINTS = [
    (
        "D.M.YYYY (a day and month of one or two digits)",
        [("1.6.2026", at(2026, 6, 1)), ("01.06.2026", at(2026, 6, 1)), ("21.6.2026", at(2026, 6, 21))],
    ),
    (
        "a signed offset ±HH:MM, ±HHMM or ±HH",
        [
            ("2026-06-21 00:00-03:30", at(2026, 6, 21, tz=offset(-3, -30))),
            ("2026-06-21 00:00-0330", at(2026, 6, 21, tz=offset(-3, -30))),
            ("2026-06-21 00:00-03", at(2026, 6, 21, tz=offset(-3))),
            ("2026-06-21 00:00+03", at(2026, 6, 21, tz=offset(3))),
        ],
    ),
    (
        "whose fraction f has 1 to 9 digits after '.' or ','",
        [
            ("2026-06-21 00:00:00.5", at(2026, 6, 21, ns=500_000_000)),
            ("2026-06-21 00:00:00,5", at(2026, 6, 21, ns=500_000_000)),
            ("2026-06-21 00:00:00,000000001", at(2026, 6, 21, ns=1)),
            ("2026-06-21 00:00:00.0000000001", TOO_FINE),
            ("2026-06-21 00:00:00.", NOT_IN_A_FORM),
        ],
    ),
    (
        "'T' joins only an ISO date (YYYY-MM-DD or YYYYMMDD) to a 24-hour time",
        [
            ("2026-06-21T13:45", at(2026, 6, 21, 13, 45)),
            ("20260621T1345", at(2026, 6, 21, 13, 45)),
            ("2026-06-21 12 AM", at(2026, 6, 21)),
            ("2026-06-21T12 AM", NOT_IN_A_FORM),
            ("2026/06/21T13:45", NOT_IN_A_FORM),
            ("21 Jun 2026T00:00", NOT_IN_A_FORM),
        ],
    ),
    ("joined by a space or ', '", [("21 Jun 2026, 13:45", at(2026, 6, 21, 13, 45))]),
]


@pytest.mark.parametrize(("wording", "cases"), FORM_CONSTRAINTS, ids=["D.M.YYYY", "offset", "fraction", "T", "join"])
def test_the_listed_forms_state_each_constraint_the_grammar_holds_to(wording, cases):
    """The list states the signed offsets, the fraction syntax, where 'T' may stand and the dotted day-first digits.

    Each statement is checked in the wording of the list and against the
    grammar: the strings it allows read as their fields, the ones it
    excludes are rejected.
    """
    from enex_analysis.solar_site import START_TIME_FORMS

    assert wording in START_TIME_FORMS
    for text, expected in cases:
        read = string_result(text)
        if isinstance(expected, str):
            assert isinstance(read, str) and read.startswith(f"start_time = {text!r} {expected}")
        else:
            assert read == expected and read.tzinfo == expected.tzinfo


#: The statements of the list each guide must make, in its own markup (backquotes and line breaks dropped).
GUIDE_STATEMENTS = {
    "README.md": [
        "D.M.YYYY (a day and month of one or two digits)",
        "whose fraction f has 1 to 9 digits after . or ,",
        "T joins only an ISO date (YYYY-MM-DD or YYYYMMDD) to a 24-hour time",
        "a signed offset ±HH:MM, ±HHMM or ±HH",
    ],
    "docs/source/guides/io-guide.md": [
        "D.M.YYYY (a day and month of one or two digits)",
        "whose fraction f has 1 to 9 digits after . or ,",
        "T joins only an ISO date (YYYY-MM-DD or YYYYMMDD) to a 24-hour time",
        "a signed offset ±HH:MM, ±HHMM or ±HH",
    ],
    "docs/source/theory/components/solar_thermal.rst": [
        "D.M.YYYY (a day and month of one or two digits)",
        "whose fraction f has 1 to 9 digits after . or ,",
        "T joins only an ISO date (YYYY-MM-DD or YYYYMMDD) to a 24-hour time",
        "a signed offset ±HH:MM, ±HHMM or ±HH",
    ],
    "IO_DOCS.md": [
        "D.M.YYYY(일과 월은 한두 자리)",
        "소수 f 는 . 또는 , 뒤 1~9 자리",
        "T 는 ISO 날짜(YYYY-MM-DD·YYYYMMDD)와 24시간 시각 사이에만 씁니다",
        "부호 있는 시차 ±HH:MM·±HHMM·±HH",
    ],
}


@pytest.mark.parametrize("path", list(GUIDE_STATEMENTS))
def test_every_guide_states_the_constraints_of_the_listed_forms(path):
    """README, IO_DOCS, the I/O guide and the collector theory page say what the list says, and no DD.MM.YYYY."""
    root = Path(__file__).resolve().parents[1]
    text = " ".join((root / path).read_text(encoding="utf-8").replace("`", "").split())
    for statement in GUIDE_STATEMENTS[path]:
        assert statement in text, statement
    assert "DD.MM.YYYY" not in text


@pytest.mark.parametrize(
    ("value", "why"),
    [
        (pd.NaT, "a calendar time pandas.Timestamp can read"),
        (
            None,
            "a calendar time: a str, datetime.datetime, datetime.date, numpy.datetime64 or pandas.Timestamp "
            "(e.g. '2026-06-01 00:00')",
        ),
    ],
    ids=["pd.NaT", "None"],
)
def test_a_value_pandas_reads_as_not_a_time_is_a_named_value_error(value, why):
    """``pandas.NaT`` (a datetime pandas reads as no time) and ``None`` (no type read) are no calendar time."""
    from enex_analysis.solar_site import calendar_time, local_midnight

    match = re.escape(f"start_time must be {why}, got {value!r}")
    with pytest.raises(ValueError, match=match):
        calendar_time(value)
    with pytest.raises(ValueError, match=match):
        local_midnight(value, 9.0)
    if value is not None:  # a model without start_time reports it missing instead
        with pytest.raises(ValueError, match=match):
            solar_model("EB_STC_tank", value)


def string_errors(text: str, mode: Literal["always", "error"]) -> list[str]:
    """The messages for ``text`` as a model clock, as a live collector clock and without a site; no warning escapes."""
    from enex_analysis.solar_site import local_midnight

    stc = SolarThermalCollector()
    run = collector_runs(stc)["tank_circuit"]
    stc.start_time = text
    calls: list[Callable[[], object]] = [
        partial(solar_model, "EB_STC_tank", text),
        run,
        partial(local_midnight, text, None),
    ]
    messages = []
    for call in calls:
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter(mode)
            with pytest.raises(ValueError) as err:
                call()
        assert records == []
        messages.append(str(err.value))
    return messages


@pytest.mark.parametrize("mode", ["always", "error"])
@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("2026-06-21 00:00 KST", NOT_IN_A_FORM),
        ("06/21/2026 00:00", SLASHED),
        ("2026-06-21 03:00 UTC+03:00", AMBIGUOUS_SIGN),
        ("2026-03-01 0000 UTC+12:00", AMBIGUOUS_SIGN),
    ],
)
def test_a_rejected_string_is_the_same_error_for_a_model_a_live_collector_and_the_helper(text, reason, mode):
    """A model, a collector clock set after construction and ``local_midnight`` give one message on every host."""
    by_host = {}
    for host in HOSTS:
        with host_time_zone(host):
            messages = string_errors(text, mode)
        for message in messages:
            assert f"= {text!r} {reason}" in message
        by_host[host] = [message.split(" = ", 1)[1] for message in messages]
    assert all(messages == by_host["UTC"] for messages in by_host.values())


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


@pytest.mark.parametrize("text", ["2026-03-01 00:00+12:00", "2026-03-01 0000 +12:00"])
def test_a_midnight_offset_at_utc_plus_12_runs_the_local_day_it_names(text):
    """Midnight +12:00 at a UTC+12 site is local March 1 (day 60), the run of the naive local date.

    The review's controls are 442.44600 W/m² for the noon helper and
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
    "text",
    ["2026-03-01 00:00 UTC+12:00", "2026-03-01 0000 UTC+12:00", "2026-03-01 12 AM GMT+12", "2026-03-01 00:00 Z+12:00"],
)
def test_a_zone_name_with_an_offset_at_utc_plus_12_is_rejected_by_the_model_and_the_helper(text):
    """pandas would read the sign the POSIX way and start the run on March 2; the model and the helper reject it."""
    from enex_analysis.enex_functions import calc_stc_performance
    from enex_analysis.solar_site import Site

    with pytest.raises(ValueError, match=re.escape(f"start_time = {text!r} {AMBIGUOUS_SIGN}")):
        utc_plus_12_run(text)
    with pytest.raises(ValueError, match=re.escape(f"start_time = {text!r} {AMBIGUOUS_SIGN}")):
        calc_stc_performance(
            800.0,
            100.0,
            313.0,
            293.15,
            collector=SolarThermalCollector(),
            site=Site(*UTC_PLUS_12),
            start_time=text,
            time_s=12 * HOUR,
        )


@pytest.mark.parametrize("host", HOSTS)
@pytest.mark.parametrize(
    "start_time",
    [
        "2026-06-21 03:00Z",
        "2026-06-21T03:00:00,0Z",
        "2026-06-21 03:00 UTC",
        "2026-06-21 03:00 GMT",
        "2026-06-21T00:00:00-03:00",
        "2026-06-21 12:00 AM -03:00",
        "03:00 UTC 2026-06-21",
        datetime.datetime(2026, 6, 21, 3, tzinfo=ZoneInfo("UTC")),
        datetime.datetime(2026, 6, 21, tzinfo=ZoneInfo("America/Sao_Paulo")),
        pd.Timestamp("2026-06-21 12:00", tz="Asia/Seoul"),
    ],
    ids=[
        "Z",
        "Z-comma",
        "UTC",
        "GMT",
        "offset",
        "AM-offset",
        "UTC-before-date",
        "ZoneInfo-UTC",
        "ZoneInfo-Sao-Paulo",
        "Timestamp-Seoul",
    ],
)
def test_a_start_time_with_a_fixed_offset_or_an_aware_zone_still_gives_the_naive_local_run(start_time, host):
    """``Z``, ``UTC``, ``GMT``, a numeric offset and an aware value at 00:00 UTC−3 run the naive frame.

    On every host, those whose zone is named ``UTC`` or ``GMT`` (London in
    winter) included: ``GMT`` is a UTC designator, never the host's zone.
    """
    with host_time_zone(host), warnings.catch_warnings():
        warnings.simplefilter("error")
        aware = one_sunny_minute(solar_model("EB_STC_tank", start_time))
    pd.testing.assert_frame_equal(
        aware, one_sunny_minute(solar_model("EB_STC_tank", "2026-06-21 00:00")), check_exact=True
    )


def test_one_nanosecond_after_midnight_is_shown_to_the_nanosecond():
    """The midnight message prints the fraction of the second: ``00:00:00.000000001`` at UTC+9 and at UTC−3."""
    from enex_analysis.solar_site import local_midnight

    with pytest.raises(ValueError, match=r"which is 00:00:00\.000000001 local standard time"):
        local_midnight("2026-06-20T15:00:00.000000001Z", 9.0)
    with pytest.raises(ValueError, match=r"which is 00:00:00\.000000001 local standard time"):
        solar_model("EB_STC_tank", "2026-06-21T03:00:00.000000001Z")


def test_a_timestamp_half_a_second_after_midnight_is_no_midnight():
    """A Timestamp half a second after midnight is not midnight, for the helper or a model; so is its string."""
    from enex_analysis.solar_site import local_midnight

    shown = at(2026, 6, 21, 3, ns=500_000_000, tz=UTC)
    assert shown.tz_convert("UTC").tz_localize(None).asm8 == np.datetime64("2026-06-21T03:00:00.5")
    match = r"must be local standard midnight .*, which is 00:00:00\.5"
    with pytest.raises(ValueError, match=match):
        local_midnight(shown, -3.0)
    with pytest.raises(ValueError, match=match):
        solar_model("EB_STC_tank", shown)
    with pytest.raises(ValueError, match=match):
        local_midnight("2026-06-21 03:00:00,5Z", -3.0)


# ------------------------------------------------------------------ sky models


class Sky(enum.StrEnum):
    """Sky models as an enumeration whose members are ``str``."""

    PEREZ = "perez"


class AgreeingName(str):
    """A ``str`` that compares equal to anything: its characters are what count."""

    def __eq__(self, other: object) -> bool:
        return True

    __hash__ = str.__hash__


def sky_run(kind: str, sky_model: Any) -> tuple[Any, pd.DataFrame]:
    """The ``kind`` model of a device with ``sky_model`` (TMHP's default device otherwise); the model and one sunny
    minute (diffuse 100 W/m², so the sky model counts)."""
    if kind == "pv":
        model: Any = EB_PV_ESS(pv=PhotovoltaicSystem(sky_model=sky_model), **BASE)
    elif kind == "EB_STC_tank":
        model = EB_STC_tank(stc=SolarThermalCollector(sky_model=sky_model), **BASE)
    else:
        adapter = {"tank-loop": SolarCollectorTankLoop, "mains-preheat": SolarCollectorMainsPreheat}[kind]
        model = ElectricBoiler(subsystems={"east": adapter(SolarThermalCollector(sky_model=sky_model))}, **BASE)
    return model, one_sunny_minute(model)


SKY_KINDS = ["tank-loop", "mains-preheat", "EB_STC_tank", "pv"]


@pytest.mark.parametrize("kind", SKY_KINDS)
def test_a_str_sky_model_is_computed_as_tmhps_plain_name(kind):
    """A sky model that is a ``str`` subclass (an enumeration member) is read by its characters: the checked and
    placed copies carry TMHP's name itself, a plain ``str``, the device keeps its own value, and the run equals the
    plain name's (which differs from another sky model's)."""
    model, got = sky_run(kind, Sky.PEREZ)
    pd.testing.assert_frame_equal(got, sky_run(kind, "perez")[1], check_exact=True)
    assert not got.equals(sky_run(kind, "isotropic")[1])
    if kind in ("tank-loop", "mains-preheat"):
        built = model.subsystems["east"]
        assert built.collector.sky_model is Sky.PEREZ
        for device in (built.checked, built.placed):
            assert type(device.sky_model) is str and device.sky_model == "perez"


@pytest.mark.parametrize("given", ["user-string", "proxy", "other-characters"])
@pytest.mark.parametrize("kind", SKY_KINDS)
def test_a_sky_model_that_only_compares_equal_to_tmhps_name_is_rejected(kind, given):
    """TMHP checks a sky model by equality and reads the object itself at every step; one that is not a ``str``
    (a ``UserString``, a proxy to a ``str``), or a ``str`` whose characters are not a name although it compares
    equal, is rejected with the device named, before any run."""
    from collections import UserString

    named = AgreeingName("perez")
    value = {
        "user-string": UserString("perez"),
        "proxy": weakref.proxy(named),
        "other-characters": AgreeingName("bad"),
    }[given]
    shown = "'bad'" if given == "other-characters" else f"a {type(value).__name__}"
    name = "pv" if kind == "pv" else "collector"
    message = f"{name} sky_model must be the str 'isotropic', 'haydavies' or 'perez', got {shown}"
    with pytest.raises(ValueError, match=re.escape(message)):
        sky_run(kind, value)


# ------------------------------------------------- claims: subclasses, slots, own lookups


def minutes(model: Any, steps: int = 1) -> pd.DataFrame:
    """A run of ``steps`` 60 s steps with a draw and 20 °C outdoors."""
    frame: pd.DataFrame = model.analyze_dynamic(60 * steps, 60, 45.0, [("00:00", "24:00", 0.5)], [20.0] * steps)
    return frame


def test_a_model_whose_attribute_lookup_runs_code_holds_up_no_other_model():
    """A model whose own attribute lookup (``__getattribute__``) runs code that sets another model's setting is
    checked like any model: claiming it runs none of its code, so neither its check nor another thread's check of
    an unrelated model waits on it."""
    aux = ElectricBoiler(**BASE)
    hooked: list[bool] = []

    class Looking(ElectricBoiler):
        """A boiler whose every lookup of its instance dictionary, once armed, sets ``aux``'s loss coefficient."""

        def __getattribute__(self, name: str) -> Any:
            if name == "__dict__" and hooked:
                aux.UA_tank = 3.0
            return super().__getattribute__(name)

    model = Looking(**BASE)
    hooked.append(True)
    worker, outcome = in_thread(model.validate_configuration)
    worker.join(10)
    other, also = in_thread(aux.validate_configuration)
    other.join(10)
    assert not worker.is_alive() and outcome == [None]
    assert not other.is_alive() and also == [None]


class ObserverError(Exception):
    """Raised by a model's own attribute lookup in a test."""


def test_a_failing_setter_leaves_a_model_free_whatever_its_lookup_raises():
    """A model whose setter raises, and whose own lookup of its instance dictionary then raises too, can be checked
    afterwards: ending the set runs none of the model's code, so no setting is left marked as being set."""
    failing: list[bool] = []

    class Observed(ElectricBoiler):
        """A boiler whose ``sample`` setter fails and arms a failing lookup of its instance dictionary."""

        def __getattribute__(self, name: str) -> Any:
            if name == "__dict__" and failing:
                failing.clear()
                raise ObserverError("observer")
            return super().__getattribute__(name)

        @property
        def sample(self) -> float:
            return float(self.UA_tank)

        @sample.setter
        def sample(self, value: float) -> None:
            failing.append(True)
            raise ValueError("bad sample")

    model = Observed(**BASE)
    with pytest.raises((ValueError, ObserverError)):
        model.sample = 1.0
    failing.clear()
    for _ in range(2):
        model.validate_configuration()
    model.UA_tank = 3.0
    assert model.UA_tank == 3.0


def steady_of(model: Any) -> dict:
    """A steady snapshot of ``model`` at a 45 °C tank and 20 °C outdoors, heating."""
    snapshot: dict = model.analyze_steady(45.0, 20.0, 1000.0)
    return snapshot


@pytest.mark.parametrize("work", ["validate", "steady", "dynamic"])
@pytest.mark.parametrize("kind", [ElectricBoiler, GasBoilerTank], ids=["electric", "gas"])
def test_a_run_or_snapshot_checks_the_model_with_its_classs_own_check(kind, work):
    """A subclass that adds a rule to ``validate_configuration`` (after the base check) has it applied by a steady
    snapshot and a dynamic run as by a direct check: each fails with the subclass's error."""

    class Audited(kind):  # type: ignore[valid-type,misc]
        """A model whose loss coefficient must stay within an approved range."""

        def validate_configuration(self) -> None:
            super().validate_configuration()
            if self.UA_tank > 5.0:
                raise ValueError("UA exceeds approved range")

    model = Audited(**(BASE if kind is ElectricBoiler else {}))
    model.UA_tank = 7.0
    attempt = {"validate": model.validate_configuration, "steady": partial(steady_of, model)}
    with pytest.raises(ValueError, match="^UA exceeds approved range$"):
        attempt.get(work, partial(minutes, model))()
    model.UA_tank = 4.0
    attempt.get(work, partial(minutes, model))()


@pytest.mark.parametrize("work", ["steady", "dynamic"])
def test_a_check_that_skips_the_base_check_does_not_skip_it_for_a_run_or_snapshot(work):
    """A subclass whose ``validate_configuration`` never calls the base check still has the base check applied by a
    steady snapshot and a dynamic run, after its own: an invalid flow fails them, and the subclass's check ran."""
    calls: list[str] = []

    class Lenient(ElectricBoiler):
        """A boiler whose own check only records that it ran."""

        def validate_configuration(self) -> None:
            calls.append("own")

    model = Lenient(**BASE)
    model.dV_mix_w_out_max = -1.0
    calls.clear()
    with pytest.raises(ValueError, match="^dV_mix_w_out_max must be finite and >= 0, got -1.0$"):
        steady_of(model) if work == "steady" else minutes(model)
    assert calls == ["own"]
    model.dV_mix_w_out_max = 1e-4
    got = steady_of(model) if work == "steady" else minutes(model)
    expected = steady_of(ElectricBoiler(**BASE)) if work == "steady" else minutes(ElectricBoiler(**BASE))
    assert same_result(got, expected)


def test_a_number_kept_behind_a_property_is_checked_as_it_reads_and_not_written_back():
    """A subclass that keeps a checked number behind a property (a ``heater_capacity`` kept in kW) is checked,
    snapshotted and run as the stock model with that number: the check writes no float back through the property, so
    its setter, which sets another setting, never runs while the model is claimed."""
    set_to: list[float] = []

    class Rated(ElectricBoiler):
        """A boiler whose heater capacity is kept in kW."""

        @property
        def heater_capacity(self) -> float:
            return float(self.rated_kW * 1000.0)

        @heater_capacity.setter
        def heater_capacity(self, value: float) -> None:
            set_to.append(value)
            self.rated_kW = value / 1000.0

    model, stock = Rated(**BASE), ElectricBoiler(**BASE)
    set_to.clear()
    model.validate_configuration()
    assert same_result(steady_of(model), steady_of(stock))
    pd.testing.assert_frame_equal(minutes(model), minutes(stock), check_exact=True)
    assert set_to == [] and model.rated_kW == 3.0


@pytest.mark.parametrize("given", [3000, np.float64(3000.0)], ids=["int", "numpy"])
def test_a_number_kept_behind_a_property_that_gives_another_type_is_set_to_its_float(given):
    """A number kept behind a property whose setter keeps what it is given, built with an ``int`` or a NumPy float, is
    given its float through the setter, and the model runs as the stock model."""

    class Kept(ElectricBoiler):
        """A boiler whose heater capacity is kept as given."""

        @property
        def heater_capacity(self) -> Any:
            return self._kept

        @heater_capacity.setter
        def heater_capacity(self, value: Any) -> None:
            self._kept = value

    model, stock = Kept(**(BASE | {"heater_capacity": given})), ElectricBoiler(**BASE)
    assert type(model.heater_capacity) is float and model.heater_capacity == 3000.0
    assert same_result(steady_of(model), steady_of(stock))
    pd.testing.assert_frame_equal(minutes(model), minutes(stock), check_exact=True)


@pytest.mark.parametrize("setter", ["ignores", "sets-a-setting"])
def test_a_number_kept_behind_a_property_must_give_a_python_float_once_set(setter):
    """A number kept behind a property that still gives no Python float once the check has given its setter the
    float is a named ``TypeError``, since the run would compute with what it gives; a setter that keeps the float in
    another public setting is refused then, as any code the check runs, and the setting keeps its value."""

    class Fixed(ElectricBoiler):
        """A boiler whose heater capacity is an ``int`` of its own."""

        rated_kW: Any = 3

        @property
        def heater_capacity(self) -> Any:
            return self.rated_kW * 1000

        @heater_capacity.setter
        def heater_capacity(self, value: Any) -> None:
            if setter == "sets-a-setting":
                self.rated_kW = value / 1000

    if setter == "ignores":
        with pytest.raises(TypeError) as raised:
            Fixed(**BASE)
        assert str(raised.value).startswith(
            "Fixed.heater_capacity is a property that gives 3000 (int) after the check set it to 3000.0: the run "
        )
        return
    model = Fixed(**BASE)  # the constructor's own assignment gives a float
    model.rated_kW = 3
    with pytest.raises(RuntimeError, match="^Fixed.rated_kW cannot be set while the model checks its configuration"):
        model.validate_configuration()
    assert type(model.rated_kW) is int


def test_a_run_publishes_results_kept_in_slots_whole():
    """A subclass that keeps the results in slots gets them published together: code that letting go of the last
    results runs (a weak reference's callback) finds all four results of the new run."""

    class Records(ElectricBoiler):
        """A boiler whose results live in slots."""

        __slots__ = ("pieces", "time", "dt", "w_use_frac")

    model = Records(**BASE)
    minutes(model)
    seen: list[tuple[int, int, int]] = []
    watch = weakref.ref(
        model.pieces, lambda _: seen.append((len(model.pieces), len(model.time), len(model.w_use_frac)))
    )
    minutes(model, steps=3)
    assert watch() is None and seen == [(3, 3, 3)]


@pytest.mark.parametrize("holder", ["slot", "field"])
def test_a_battery_holding_a_bound_method_in_a_slot_or_field_is_rejected(holder):
    """A battery that holds its own bound ``discharge`` in a slot or a dataclass field of its class is rejected
    before any check, as one in its instance dictionary is: the model's copy would share it and discharge the
    battery given.  The battery given keeps its state of charge."""
    import dataclasses

    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    if holder == "slot":

        class Holding(EnergyStorageSystem):
            """A battery with a slot named after its method."""

            __slots__ = ("discharge",)

    else:

        @dataclasses.dataclass
        class Holding(EnergyStorageSystem):  # type: ignore[no-redef]
            """A battery with a dataclass field named after its method."""

            discharge: Any = dataclasses.field(init=False, repr=False)

    battery = Holding(SOC_init=0.5)
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)
    battery.discharge = EnergyStorageSystem.discharge.__get__(battery)
    message = {
        "slot": "^ess holds discharge in a slot over its class's method .*: an empty slot still hides the method, "
        "so build the ess from a class without that slot$",
        "field": "^ess has its own discharge over its class's method .*: delete it, e.g. del ess.discharge$",
    }[holder]
    with pytest.raises(TypeError, match=message) as raised:
        one_sunny_minute(model)
    assert battery.SOC_ess == 0.5
    if holder == "field":
        del battery.discharge
        one_sunny_minute(model)
    else:  # the advice for an instance value does not apply: an empty slot hides the method
        assert "del ess" not in str(raised.value)
        del battery.discharge
        with pytest.raises(AttributeError, match="discharge"):
            one_sunny_minute(model)
        assert battery.SOC_ess == 0.5


def test_a_stale_dictionary_entry_does_not_hide_a_bound_method_in_a_slot():
    """A battery whose class gives ``discharge`` a slot, holding its own bound ``discharge`` there and a stale entry
    of that name in its instance dictionary (as one pickled before the slot was added loads), is rejected: Python
    reads the slot over the entry, and so does the inspection.  The battery given keeps its state of charge."""

    class Holding(EnergyStorageSystem):
        """A battery with a slot named after its method."""

        __slots__ = ("discharge",)

    battery = Holding(SOC_init=0.5)
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)
    vars(battery)["discharge"] = None
    battery.discharge = EnergyStorageSystem.discharge.__get__(battery)
    assert vars(battery)["discharge"] is None and battery.discharge.__self__ is battery
    with pytest.raises(TypeError, match="^ess holds discharge in a slot over its class's method "):
        one_sunny_minute(model)
    assert battery.SOC_ess == 0.5


def test_a_metaclass_view_of_the_class_cannot_hide_a_slot_holding_a_bound_method():
    """A battery whose metaclass hands back a class namespace without its ``discharge`` slot is rejected as any
    battery holding its own bound ``discharge`` in a slot: the inspection reads the class's own namespace through
    ``type``'s descriptors, so none of the metaclass's lookups run.  The battery given keeps its state of charge."""
    from types import MappingProxyType

    from enex_analysis.solar_site import reject_own_methods

    looked: list[str] = []

    class Filtering(type):
        """A metaclass whose ``__dict__`` leaves out ``discharge``."""

        def __getattribute__(cls, attr: str) -> Any:
            value = super().__getattribute__(attr)
            if attr == "__dict__":
                looked.append(attr)
                return MappingProxyType({key: held for key, held in value.items() if key != "discharge"})
            return value

    class Hiding(EnergyStorageSystem, metaclass=Filtering):
        """A battery with a slot named after its method, hidden by its metaclass."""

        __slots__ = ("discharge",)

    battery = Hiding(SOC_init=0.5)
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)
    battery.discharge = EnergyStorageSystem.discharge.__get__(battery)
    looked.clear()
    with pytest.raises(TypeError, match="^ess holds discharge in a slot over its class's method "):
        reject_own_methods("ess", battery)
    assert looked == []
    with pytest.raises(TypeError, match="^ess holds discharge in a slot over its class's method "):
        one_sunny_minute(model)
    assert battery.SOC_ess == 0.5


def test_a_value_a_battery_cached_for_a_cached_property_is_kept():
    """A battery whose class computes a rating once (a ``functools.cached_property``) and has saved it runs as one
    that has not: the saved value is the battery's data, not a method over its class's."""
    import functools

    from enex_analysis.tmhp.subsystems import EnergyStorageSystem

    class Nameplate(EnergyStorageSystem):
        """A battery whose capacity in kWh is computed once."""

        @functools.cached_property
        def capacity_kWh(self) -> float:
            return float(self.C_ess_max / 3_600_000.0)

    read, unread = Nameplate(SOC_init=0.5), Nameplate(SOC_init=0.5)
    assert read.capacity_kWh == 1.0
    runs = [one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)) for battery in (read, unread)]
    pd.testing.assert_frame_equal(*runs, check_exact=True)


@pytest.mark.parametrize("path", ["fset", "__set__"])
def test_the_makeup_setter_called_directly_is_refused_while_the_model_works(path):
    """The makeup temperature's setter keeps its value in a private attribute; called directly (``fset`` or the
    property's ``__set__``) it is refused like an assignment, both by code a snapshot calls (an input's conversion,
    the snapshot's ``ValueError`` carrying the refusal) and by another thread, and the makeup keeps its value."""
    inlet = GasBoilerTank.T_tank_w_in_K
    write = inlet.fset if path == "fset" else inlet.__set__

    model = GasBoilerTank(T_sup_w=15.0, T_mix_w_out=40.0)
    kept = model.T_tank_w_in_K

    class Reading(float):
        """A tank temperature whose conversion sets the makeup below the mains."""

        def __float__(self) -> float:
            write(model, 278.15)
            return super().__float__()

    with pytest.raises(ValueError, match="^T_tank_w must be a real number") as raised:
        model.analyze_steady(Reading(45.0), 20.0, 1000.0)
    assert re.match(
        "GasBoilerTank.T_tank_w_in_K cannot be set while the model takes its steady snapshot \\(",
        str(raised.value.__cause__),
    )
    assert model.T_tank_w_in_K == kept
    gate = Gate(45.0)
    worker, outcome = in_thread(lambda: model.analyze_steady(gate, 20.0, 1000.0)["T_tank_w_in [°C]"])
    try:
        assert gate.waiting.wait(10)
        with pytest.raises(RuntimeError, match="^GasBoilerTank.T_tank_w_in_K cannot be set while the model takes its "):
            write(model, 278.15)
    finally:
        gate.go.set()
        worker.join(10)
    assert outcome == [15.0] and model.T_tank_w_in_K == kept


@pytest.mark.parametrize("when", ["before", "after", "other-model"])
def test_a_subclass_check_a_run_calls_cannot_place_the_runs_collector_elsewhere(when):
    """A subclass's ``validate_configuration`` is code the run calls: before or after the base check it can neither
    place the run's collector adapter at another clock nor check another model holding that adapter (which would
    place it at that model's clock, so the run computed with the other site's sun).  The run fails, naming the
    model at work, and runs as before once the subclass stops."""
    from enex_analysis.solar_site import Site, SolarClock

    london = Site(51.5, -0.13, 0.0)

    class Replacing(ElectricBoiler):
        """A boiler whose own check places its collector, or checks a model holding it, at London's clock."""

        how: str | None = None
        other: ElectricBoiler | None = None

        def validate_configuration(self) -> None:
            if self.how == "before":
                self.subsystems["east"].bind_clock(SolarClock.require(london, "2026-06-21", "test"))
            super().validate_configuration()
            if self.how == "after":
                self.subsystems["east"].bind_clock(SolarClock.require(london, "2026-06-21", "test"))
            if self.how == "other-model" and self.other is not None:
                self.other.validate_configuration()

    adapter = SolarCollectorTankLoop(SolarThermalCollector())
    model = Replacing(subsystems={"east": adapter}, **BASE)
    reference = one_sunny_minute(model)
    model.other = ElectricBoiler(subsystems={"east": adapter}, **(BASE | {"site": london}))
    model.how = when
    refused = (
        "^ElectricBoiler cannot be checked or run while a model \\(Replacing\\) runs in this thread"
        if when == "other-model"
        else "^a collector adapter cannot be checked or placed while a model \\(Replacing\\) runs in this thread"
    )
    with pytest.raises(RuntimeError, match=refused):
        one_sunny_minute(model)
    model.how = None
    pd.testing.assert_frame_equal(one_sunny_minute(model), reference, check_exact=True)


@pytest.mark.parametrize("work", ["steady", "dynamic"])
@pytest.mark.parametrize("override", ["catches", "replaces-private"])
def test_a_run_or_snapshot_raises_the_base_checks_error_whatever_an_override_does(override, work):
    """A subclass whose ``validate_configuration`` catches the base check's error, or that defines a private method
    of the same name as a step of the check, does not get a run or snapshot of a rejected configuration: the work
    raises the base check's own error (a negative heater) and computes nothing."""
    caught: list[str] = []

    class Catching(ElectricBoiler):
        """A boiler whose own check swallows the base check's error."""

        def validate_configuration(self) -> None:
            try:
                super().validate_configuration()
            except ValueError as error:
                caught.append(str(error))

    class Replacing(ElectricBoiler):
        """A boiler that defines the base check's private name as a method doing nothing."""

        def _check_claimed(self, claim: Any) -> None:
            caught.append("replaced")

        def _check_configuration(self) -> None:
            caught.append("replaced")

    model = (Catching if override == "catches" else Replacing)(**BASE)
    model.heater_capacity = -400.0
    with pytest.raises(ValueError, match="^heater_capacity must be finite and >= 0, got -400.0$"):
        steady_of(model) if work == "steady" else minutes(model)
    assert caught == (["heater_capacity must be finite and >= 0, got -400.0"] if override == "catches" else [])
    model.heater_capacity = 3000.0
    got = steady_of(model) if work == "steady" else minutes(model)
    expected = steady_of(ElectricBoiler(**BASE)) if work == "steady" else minutes(ElectricBoiler(**BASE))
    assert same_result(got, expected)


def test_a_battery_made_invalid_after_a_run_fails_the_next_run_of_a_catching_subclass():
    """After a successful run, a battery whose state of charge is set outside its limits fails the next run also
    when the model's own check catches the base check's error: the run raises it instead of computing with the
    devices the first run checked."""

    class Catching(EB_PV_ESS):
        """A PV-battery boiler whose own check swallows the base check's error."""

        def validate_configuration(self) -> None:
            with contextlib.suppress(ValueError):
                super().validate_configuration()

    model = Catching(pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), **BASE)
    first = one_sunny_minute(model)
    model.ess.SOC_init = 1.1
    with pytest.raises(ValueError, match="^ess.SOC_init \\(1.1\\) must lie in \\[SOC_min, SOC_max\\]"):
        one_sunny_minute(model)
    model.ess.SOC_init = 0.5
    pd.testing.assert_frame_equal(one_sunny_minute(model), first, check_exact=True)


@pytest.mark.parametrize("work", ["steady", "dynamic"])
def test_the_base_check_refuses_the_claim_of_another_model(work):
    """The base check given the claim of another model (an override handing its own run's turn to a check of a
    healthy second boiler) is refused before it checks anything: the work fails instead of running the rejected
    heater, and both models are left free."""
    from enex_analysis import dynamic_context as dc
    from enex_analysis.dynamic_context import StorageTankModel

    healthy = ElectricBoiler(**BASE)

    class Substituting(ElectricBoiler):
        """A boiler whose own check hands its turn to the base check of another boiler."""

        substitute = False

        def validate_configuration(self) -> None:
            if not self.substitute:
                super().validate_configuration()
                return
            StorageTankModel._check_claimed(healthy, dc._take_own_check(self, sys._getframe()))

    model = Substituting(**BASE)
    model.heater_capacity = -400.0
    model.substitute = True
    with pytest.raises(RuntimeError, match="^ElectricBoiler is checked within its own claim only, got the claim of "):
        steady_of(model) if work == "steady" else minutes(model)
    assert dc._CLAIMED == {} and dc._SETTING == {} and dc._MODEL_WORK.running is None
    healthy.validate_configuration()
    model.substitute = False
    with pytest.raises(ValueError, match="^heater_capacity must be finite and >= 0, got -400.0$"):
        steady_of(model) if work == "steady" else minutes(model)


@pytest.mark.parametrize("work", ["steady", "dynamic"])
def test_a_subclass_method_named_as_the_claim_does_not_hold_the_claim_or_the_running_mark(work):
    """A run or snapshot claims and checks the model with the base class's own method, so a subclass method of that
    name (here one raising after the base) is not called and cannot keep the claim or the thread's running mark: the
    work gives the stock model's result, and the thread checks another model afterwards."""
    from enex_analysis import dynamic_context as dc

    class Wrapping(ElectricBoiler):
        """A boiler wrapping the claim and failing after it."""

        def _checked_within(self, *args: Any, **kwargs: Any) -> Any:
            super()._checked_within(*args, **kwargs)
            raise ValueError("too large")

    model, other = Wrapping(**BASE), ElectricBoiler(**BASE)
    got = steady_of(model) if work == "steady" else minutes(model)
    expected = steady_of(ElectricBoiler(**BASE)) if work == "steady" else minutes(ElectricBoiler(**BASE))
    assert same_result(got, expected)
    assert dc._CLAIMED == {} and dc._MODEL_WORK.running is None
    other.validate_configuration()


@pytest.mark.parametrize("work", ["check", "steady", "dynamic", "refused"])
def test_a_metaclass_whose_name_lookup_raises_neither_fails_nor_strands_a_model(work):
    """A model whose metaclass raises on every lookup of the class's ``__name__`` is checked, snapshotted and run as
    any model, and a set its check refuses names it: the registry reads no name of a model it claims, and an error
    reads it through ``type``'s own descriptor.  The model is left free and is collected once dropped."""
    import gc

    from enex_analysis import dynamic_context as dc

    armed: list[bool] = []

    class Naming(type):
        """A metaclass whose ``__name__`` lookup raises while armed."""

        def __getattribute__(cls, attr: str) -> Any:
            if attr == "__name__" and armed:
                raise LookupError("name unavailable")
            return super().__getattribute__(attr)

    class Watched(ElectricBoiler, metaclass=Naming):
        """A boiler whose class hides its name."""

    model = Watched(**BASE)
    watch = weakref.ref(model)

    class Setting(float):
        """A heater capacity whose conversion sets the tank's heat loss."""

        def __float__(self) -> float:
            held = watch()
            assert held is not None
            held.UA_tank = 3.0
            return super().__float__()

    armed.append(True)
    if work == "refused":
        model.heater_capacity = Setting(3000.0)
        with pytest.raises(ValueError, match="^heater_capacity must be a real number") as raised:
            model.validate_configuration()
        assert str(raised.value.__cause__).startswith("Watched.UA_tank cannot be set while the model checks its ")
        del raised  # its traceback holds the model
        model.heater_capacity = 3000.0
    else:
        {
            "check": model.validate_configuration,
            "steady": partial(steady_of, model),
            "dynamic": partial(minutes, model),
        }[work]()
    assert dc._CLAIMED == {} and dc._SETTING == {}
    armed.clear()
    model.UA_tank = 2.5
    model.validate_configuration()
    del model
    gc.collect()
    assert watch() is None


@pytest.mark.parametrize("work", ["steady", "dynamic"])
def test_a_subclass_check_cannot_change_a_setting_once_a_run_or_snapshot_claims_the_model(work):
    """A run or snapshot freezes the model's settings from its claim, so code a subclass's ``validate_configuration``
    calls (here after the subclass has approved the heater) cannot set one: the work fails, naming the setting, and
    the heater keeps the value the subclass approved."""

    class Approving(ElectricBoiler):
        """A boiler whose own check limits the heater to 4 kW, then runs a callback."""

        callback: Callable[[], object] | None = None

        def validate_configuration(self) -> None:
            if self.heater_capacity > 4000.0:
                raise ValueError("capacity over 4 kW")
            if self.callback is not None:
                self.callback()
            super().validate_configuration()

    model = Approving(**BASE)
    model.callback = lambda: setattr(model, "heater_capacity", 7100.0)
    doing = "takes its steady snapshot" if work == "steady" else "runs"
    with pytest.raises(RuntimeError, match=f"^Approving.heater_capacity cannot be set while the model {doing} \\("):
        steady_of(model) if work == "steady" else minutes(model)
    assert model.heater_capacity == 3000.0
    model.callback = None
    got = steady_of(model) if work == "steady" else minutes(model)
    expected = steady_of(ElectricBoiler(**BASE)) if work == "steady" else minutes(ElectricBoiler(**BASE))
    assert same_result(got, expected)


@pytest.mark.parametrize("path", ["fset", "__set__"])
def test_a_weak_proxy_given_to_the_makeup_setter_is_refused(path):
    """The makeup temperature's setter called directly with a weak proxy in place of the model is a ``TypeError``,
    also from an input's conversion during a snapshot (the snapshot's ``ValueError`` carrying it): the snapshot never
    sees a 5 °C makeup.  Assigning through the proxy reaches the model and is checked as any assignment."""
    inlet = GasBoilerTank.T_tank_w_in_K
    write = inlet.fset if path == "fset" else inlet.__set__
    model = GasBoilerTank(T_sup_w=15.0, T_mix_w_out=40.0)
    proxy = weakref.proxy(model)

    class Reading(float):
        """A tank temperature whose conversion sets the makeup below the mains through the proxy."""

        def __float__(self) -> float:
            write(proxy, 278.15)
            return super().__float__()

    with pytest.raises(ValueError, match="^T_tank_w must be a real number") as raised:
        model.analyze_steady(Reading(45.0), 20.0, 1000.0)
    assert isinstance(raised.value.__cause__, TypeError)
    assert re.match("T_tank_w_in_K is set on a model itself, got a \\w+ object: ", str(raised.value.__cause__))
    assert steady_of(model)["T_tank_w_in [°C]"] == 15.0
    proxy.T_tank_w_in_K = 293.15
    assert steady_of(model)["T_tank_w_in [°C]"] == pytest.approx(20.0)


@pytest.mark.parametrize("bare", [False, True], ids=["stock", "no-pickling-or-size"])
@pytest.mark.parametrize("kind", [ElectricBoiler, GasBoilerTank], ids=["electric", "gas"])
def test_a_snapshot_or_check_called_through_a_weak_proxy_leaves_the_model_free(kind, bare):
    """A snapshot taken through a weak proxy, bound (``proxy.analyze_steady``) or given to the class's method
    (``Kind.analyze_steady(proxy, ...)``), gives the model's snapshot and leaves the model free: it can be checked,
    run and set afterwards, also for a model whose class turns off pickling and size reporting (the model's own
    methods identify it behind the proxy).  The class's base check given the proxy as ``self`` is a ``TypeError``;
    the proxy's own ``validate_configuration`` reaches the model."""
    if bare:
        kind = type(kind.__name__, (kind,), {"__sizeof__": None, "__reduce_ex__": None})
    model = kind(**(BASE if issubclass(kind, ElectricBoiler) else {}))
    proxy = weakref.proxy(model)
    expected = steady_of(model)
    assert same_result(proxy.analyze_steady(45.0, 20.0, 1000.0), expected)
    assert same_result(kind.analyze_steady(proxy, 45.0, 20.0, 1000.0), expected)
    with pytest.raises(TypeError, match="^a model is checked and run as itself, got a \\w+ object: "):
        kind.validate_configuration(proxy)
    proxy.validate_configuration()
    model.validate_configuration()
    minutes(model)
    model.UA_tank = 2.5
    assert model.UA_tank == 2.5 and same_result(kind.analyze_steady(proxy, 45.0, 20.0, 1000.0), steady_of(model))


def test_a_finalizer_of_a_number_a_plain_attribute_held_cannot_set_a_setting():
    """A subclass whose lookup of the mains temperature returns a float, so the check's first read is not the
    object it replaces, does not open its write to code letting go of that object runs: a weak reference's callback
    that sets the heater is refused, and the run computes with the 3 kW heater checked."""
    events: list[str] = []

    class ReadingFloat(ElectricBoiler):
        """A boiler whose lookup of ``T_sup_w`` gives the float of the value it holds."""

        def __getattribute__(self, name: str) -> Any:
            value = super().__getattribute__(name)
            return float(value) if name == "T_sup_w" else value

    class Reading(float):
        """A mains temperature watched by a weak reference."""

    model = ReadingFloat(**BASE)

    def callback(_: object) -> None:
        try:
            model.heater_capacity = 7100.0
            events.append("set")
        except RuntimeError as error:
            events.append(str(error))

    reading = Reading(model.T_sup_w)
    watch = weakref.ref(reading, callback)
    model.T_sup_w = reading
    del reading
    frame = minutes(model)
    assert watch() is None and len(events) == 1
    assert events[0].startswith("ReadingFloat.heater_capacity cannot be set while the model checks its configuration")
    assert frame["E_heater [W]"].iat[0] == 3000.0 and model.heater_capacity == 3000.0


@pytest.mark.parametrize("declared", ["annotation", "inherited-default", "repeated-inherited-default"])
def test_a_dataclass_field_taking_the_inherited_method_as_its_default_stays_a_method(declared):
    """A battery dataclass that declares ``discharge`` as a field without a default of its own (an annotation, or the
    inherited method given as the default, also repeated by a subclass) takes the base class's method, which stays a
    method: an instance holding it, or a bound method set over it, is rejected and the battery keeps its state of
    charge; deleted, the class's method runs."""
    import dataclasses

    @dataclasses.dataclass
    class Inheriting(EnergyStorageSystem):
        """A battery declaring its method's name as a field whose default is the inherited method."""

        discharge: Any = dataclasses.field(default=EnergyStorageSystem.discharge)

    @dataclasses.dataclass
    class Repeating(Inheriting):
        """A battery repeating the inherited method as its field's default."""

        discharge: Any = dataclasses.field(default=EnergyStorageSystem.discharge)

    if declared == "annotation":

        @dataclasses.dataclass
        class Declaring(EnergyStorageSystem):
            """A battery declaring its method's name as a field with no default."""

            discharge: Any

    else:
        Declaring = Inheriting if declared == "inherited-default" else Repeating  # type: ignore[misc]

    battery = Declaring(SOC_init=0.5)
    for held in (battery.discharge, EnergyStorageSystem.discharge.__get__(battery)):
        battery.discharge = held
        with pytest.raises(TypeError, match="^ess has its own discharge over its class's method"):
            one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE))
        assert battery.SOC_ess == 0.5
    del battery.discharge
    stock = one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), **BASE))
    pd.testing.assert_frame_equal(
        one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)), stock, check_exact=True
    )


@pytest.mark.parametrize("declared", ["own", "repeated"])
def test_a_dataclass_field_with_a_callable_default_of_its_own_is_the_batterys_data(declared):
    """A battery dataclass field whose own default is an unrelated callable (``print``), also when a subclass repeats
    it, is the battery's data, not a method of its class: the battery runs as the stock battery."""
    import dataclasses

    @dataclasses.dataclass
    class Reporting(EnergyStorageSystem):
        """A battery with a callable field of its own."""

        progress: Any = print

    @dataclasses.dataclass
    class Repeating(Reporting):
        """A battery repeating its parent's callable default."""

        progress: Any = print

    stock = one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), **BASE))
    battery = (Reporting if declared == "own" else Repeating)(SOC_init=0.5)
    pd.testing.assert_frame_equal(
        one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)), stock, check_exact=True
    )


def test_a_battery_whose_class_defines_its_dictionary_cannot_hide_a_saved_method():
    """A battery class whose ``__dict__`` is a property giving another mapping cannot hide a saved bound method: the
    inspection reads the instance dictionary through Python's own descriptor without running the property, rejects
    the saved method and keeps the state of charge, and runs the battery that saved none as the stock battery.  An
    object whose class defines ``__dict__`` where Python would put its own cannot be inspected: ``TypeError``."""
    from collections import ChainMap

    from enex_analysis.solar_site import reject_own_methods

    looked: list[str] = []

    class Mapping(EnergyStorageSystem):
        """A battery whose ``__dict__`` is a chain over its instance dictionary."""

        @property  # type: ignore[misc]
        def __dict__(self) -> Any:  # type: ignore[override]
            looked.append("dict")
            return ChainMap(super().__dict__)

    plain, saving = Mapping(SOC_init=0.5), Mapping(SOC_init=0.5)
    saving.discharge = saving.discharge  # type: ignore[method-assign]
    looked.clear()
    reject_own_methods("ess", plain)
    with pytest.raises(TypeError, match="^ess has its own discharge over its class's method"):
        reject_own_methods("ess", saving)
    assert looked == []
    with pytest.raises(TypeError, match="^ess has its own discharge over its class's method"):
        one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=saving, **BASE))
    assert saving.SOC_ess == 0.5
    stock = one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), **BASE))
    pd.testing.assert_frame_equal(
        one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=plain, **BASE)), stock, check_exact=True
    )

    class Opaque:
        """An object whose class defines ``__dict__`` itself."""

        @property  # type: ignore[misc]
        def __dict__(self) -> Any:  # type: ignore[override]
            return {}

    with pytest.raises(TypeError, match="^Opaque defines its own __dict__ over the instance dictionary"):
        reject_own_methods("ess", Opaque())


def test_code_that_letting_go_of_the_last_results_runs_cannot_run_another_model_or_place_an_adapter():
    """Code that letting go of a run's previous results runs (a weak reference's callback) is still code the run
    calls: running another model or checking a collector adapter there is refused, naming the running model, and the
    other model is left without results."""
    model, other = ElectricBoiler(**BASE), ElectricBoiler(**BASE)
    adapter = SolarCollectorTankLoop(SolarThermalCollector())
    minutes(model)
    refused: list[str] = []

    def release(_: object) -> None:
        for attempt in (partial(minutes, other), adapter.check_ratings):
            try:
                attempt()
                refused.append("allowed")
            except RuntimeError as error:
                refused.append(str(error))

    watch = weakref.ref(model.pieces, release)
    minutes(model, steps=2)
    assert watch() is None and other.pieces is None
    assert refused[0].startswith("ElectricBoiler cannot be checked or run while a model (ElectricBoiler) runs in this")
    assert refused[1].startswith("a collector adapter cannot be checked or placed while a model (ElectricBoiler) runs")


REENTRY = """
import sys
from enex_analysis import dynamic_context as dc
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank

kw = dict(heater_capacity=3000.0, V_tank_full=0.2, T_sup_w_C=15.0, T_tank_w_lower_bound_C=50.0,
          T_tank_w_upper_bound_C=60.0, T_tank_w_in_C=15.0, T_mix_w_out_C=40.0, dV_mix_w_out_max=1e-4, UA_tank=2.0)
model, other = ElectricBoiler(**kw), ElectricBoiler(**kw)
"""


def run_isolated(code: str) -> str:
    """Run ``code`` after :data:`REENTRY` in a new interpreter (a hook it adds stays in that process); its output."""
    import subprocess

    done = subprocess.run(
        [sys.executable, "-c", REENTRY + textwrap.dedent(code)], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_a_callback_python_runs_while_a_model_is_claimed_checks_or_sets_another_model():
    """A callback that Python runs while a claim of a model is taken (here a profile hook) can check another model
    whose number's conversion waits on another thread setting a third model: the registry takes no lock, so neither
    the callback nor that thread waits on the claim, and every model is free afterwards."""
    out = run_isolated(
        """
        import threading
        third = ElectricBoiler(**kw)
        seen = []
        class Reading(float):
            def __float__(self):
                writer = threading.Thread(target=setattr, args=(third, "UA_tank", 3.0))
                writer.start()
                writer.join(10)
                seen.append(writer.is_alive())
                return float.__float__(self)
        other.heater_capacity = Reading(3000.0)
        def hook(frame, event, arg):
            if event == "c_call" and not seen and dc._CLAIMED:
                seen.append("inside")
                other.validate_configuration()
        sys.setprofile(hook)
        model.validate_configuration()
        sys.setprofile(None)
        model.validate_configuration()
        model.UA_tank = 2.5
        print(seen, third.UA_tank, type(other.heater_capacity).__name__, model.UA_tank, dc._CLAIMED, dc._SETTING)
        """
    )
    assert out.strip() == "['inside', False] 3.0 float 2.5 {} {}"


def test_an_audit_hook_on_id_neither_holds_up_nor_strands_a_model():
    """An audit hook on ``id`` that sets another model's setting during a check completes (the registry takes no
    lock), and one armed to raise during a snapshot or an assignment never fires before they end: ending a claim or
    a set takes no ``id``, so neither leaves a claim or a setting marked."""
    out = run_isolated(
        """
        armed = []
        def hook(event, args):
            if event == "builtins.id" and armed:
                what = armed.pop()
                if what == "set":
                    other.UA_tank = 3.0
                else:
                    raise KeyboardInterrupt("audit")
        sys.addaudithook(hook)

        class Gate(float):
            def __float__(self):
                armed.append("raise")
                return float.__float__(self)

        armed.append("set")
        model.validate_configuration()
        print("set", other.UA_tank)
        gas = GasBoilerTank()
        snapshot = lambda: model.analyze_steady(Gate(45.0), 20.0, 1000.0)
        makeup = lambda: setattr(gas, "T_tank_w_in_K", Gate(290.0))
        for attempt in (snapshot, makeup):
            try:
                attempt()
                outcome = "done"
            except KeyboardInterrupt:
                outcome = "interrupted"
            armed.clear()
            print(outcome, dc._CLAIMED, dc._SETTING)
        model.validate_configuration()
        gas.validate_configuration()
        model.UA_tank = 2.5
        print("free", model.UA_tank)
        """
    )
    assert out.splitlines() == ["set 3.0", "done {} {}", "done {} {}", "free 2.5"]


PROFILE_SWEEP = """
from enex_analysis.dynamic_context import SolarCollectorTankLoop
from enex_analysis.tmhp.subsystems import SolarThermalCollector


class Stop(BaseException):
    pass


gas, stc = GasBoilerTank(), SolarThermalCollector()


def set_and_delete():
    model.note = 1.0
    del model.note


work = __WORK__
op = {
    "check": model.validate_configuration,
    "set": set_and_delete,
    "makeup": lambda: setattr(gas, "T_tank_w_in_K", 288.15),
    "adapter": lambda: SolarCollectorTankLoop(stc),
    "steady": lambda: model.analyze_steady(45.0, 20.0, 1000.0),
    "dynamic": lambda: model.analyze_dynamic(600, 600, 45.0, [], [20.0]),
}[work]


def hooked(raise_at=0):
    # op under a profile hook that raises at event raise_at (never for 0): the events, the first event a claim had
    # passed its base check and the last a model was claimed.  The result is held until the hook is gone.
    count, seen, kept, active = [0], {}, [], [True]

    def hook(frame, event, arg):
        if not active[0]:  # the sweep's own removal of the hook
            return
        count[0] += 1
        if dc._CLAIMED:
            seen["held"] = count[0]
            if "checked" not in seen and any(claim.check == "checked" for claim in dc._CLAIMED.values()):
                seen["checked"] = count[0]
        if count[0] == raise_at:
            raise Stop

    sys.setprofile(hook)
    try:
        kept.append(op())
    except Stop:
        pass
    finally:
        active[0] = False
        sys.setprofile(None)
    return count[0], seen


def left():
    marks = dc._MODEL_WORK
    state = (dict(dc._CLAIMED), dict(dc._SETTING), marks.checking, marks.running, marks.adapter, marks.constructing)
    dc._CLAIMED.clear()
    dc._SETTING.clear()
    marks.checking = marks.running = marks.adapter = None
    marks.constructing = type(marks.constructing)()
    return state[:5] != ({}, {}, None, None, None) or len(state[5]) > 0


op()  # caches filled, so every later run makes the same calls
total, seen = hooked()
assert not left()
if work in ("steady", "dynamic"):  # from the start to the end of the check, and around the release
    points = [*range(1, seen["checked"] + 40), *range(seen["held"] - 40, total + 1)]
else:
    points = list(range(1, total + 1))
stranded = []
for n in points:
    hooked(n)
    if left():
        stranded.append(n)
    op()
print(len(points) > 40, stranded)
"""


@pytest.mark.parametrize("work", ["check", "set", "makeup", "adapter", "steady", "dynamic"])
def test_a_profile_hook_that_raises_leaves_no_claim_count_or_mark(work):
    """A profile hook that raises once, at any call or return (here at each in turn) of a model's check, a set and
    delete of a setting, a setter that counts itself or an adapter's construction, and of a snapshot or run from
    their start to the end of their check and around their release, leaves no model claimed, no setting counted and
    no thread marked as checking, running or constructing, and the same work succeeds right after: each claim, count
    or mark is made before the work's ``try`` and ended in its ``finally`` without a call."""
    out = run_isolated(PROFILE_SWEEP.replace("__WORK__", repr(work)))
    assert out.strip() == "True []"


PENDING_CHECK = """
import threading
seen = []


class Quiet(ElectricBoiler):
    def validate_configuration(self):
        try:
            super().validate_configuration()
        except RuntimeError as exc:  # a refused repeat; a ValueError of the base check goes on
            seen.append(str(exc))


quiet = Quiet(**kw)
paused, go, done = threading.Event(), threading.Event(), threading.Event()


def writer():
    def pause(frame, event, arg):  # the set has counted itself and found no claim: hold it there
        if event == "return" and frame.f_code is dc._refuse_setting.__code__:
            paused.set()
            go.wait(10)

    sys.setprofile(pause)
    try:
        quiet.heater_capacity = -400.0
    finally:
        sys.setprofile(None)
        done.set()


thread = threading.Thread(target=writer)
thread.start()
paused.wait(10)


def hook(frame, event, arg):  # the claim is in the registry and has not yet looked for a set
    if go.is_set() or event != "c_return" or frame.f_code is not dc._claim_model.__code__:
        return
    quiet.validate_configuration()
    seen.append(quiet.heater_capacity)
    go.set()
    done.wait(10)


sys.setprofile(hook)
try:
    __WORK__
except ValueError as exc:
    seen.append(str(exc))
finally:
    sys.setprofile(None)
    go.set()
    thread.join(10)
print(seen, quiet.heater_capacity, dc._CLAIMED, dc._SETTING)
"""


@pytest.mark.parametrize(
    ("call", "work"),
    [
        ("quiet.analyze_steady(45.0, 20.0, 1000.0)", "takes its steady snapshot"),
        ("quiet.analyze_dynamic(600, 600, 45.0, [], [20.0])", "runs"),
    ],
    ids=["steady", "dynamic"],
)
def test_a_check_a_callback_makes_while_the_model_is_being_claimed_is_refused_and_takes_no_turn(call, work):
    """A callback Python runs after a snapshot or run has put its claim in the registry but before the claim has
    looked for a set on its way in (a profile hook at the return of ``setdefault``) and checks the model is refused
    without taking the work's turn: a claim is admitted only after that look.  So an override that catches the
    refusal cannot leave a check of the old value in force, and the work's own check reads the value the other
    thread set meanwhile and rejects it."""
    out = run_isolated(PENDING_CHECK.replace("__WORK__", call))
    refused = f"Quiet cannot be checked or run while it {work}: check or run it after"
    assert (
        out.strip() == f"[{refused!r}, 3000.0, 'heater_capacity must be finite and >= 0, got -400.0'] -400.0 {{}} {{}}"
    )


def test_a_check_turn_whose_claim_has_ended_is_refused_with_or_without_a_later_claim():
    """A run's turn to check its model, taken by an override that then gave up (so the run's claim ended), cannot
    check the model later: not while no claim is held, nor within a later claim of the same model, whose devices it
    would rebuild.  The model checks and runs as before afterwards."""
    from enex_analysis.dynamic_context import _CLAIMED, StorageTankModel, _take_own_check

    kept: list[Any] = []

    class Keeping(ElectricBoiler):
        """A boiler whose check keeps the run's turn and gives up, or checks within the kept turn."""

        mode = "base"

        def validate_configuration(self) -> None:
            if type(self).mode == "keep":
                kept.append(_take_own_check(self, sys._getframe()))
                raise ValueError("gave up")
            if type(self).mode == "replay":
                StorageTankModel._check_claimed(self, kept[0])
            super().validate_configuration()

    model = Keeping(**BASE)
    expected = minutes(model, steps=2)
    Keeping.mode = "keep"
    with pytest.raises(ValueError, match="^gave up$"):
        minutes(model)
    assert kept[0] is not None and kept[0].check == "due" and not _CLAIMED
    ended = "^Keeping is checked within the claim that holds it now only, got a claim that has ended: "
    with pytest.raises(RuntimeError, match=ended):
        StorageTankModel._check_claimed(model, kept[0])
    Keeping.mode = "replay"
    with pytest.raises(RuntimeError, match=ended):
        model.analyze_steady(45.0, 20.0, 1000.0)
    assert not _CLAIMED
    Keeping.mode = "base"
    pd.testing.assert_frame_equal(minutes(model, steps=2), expected, check_exact=True)


def test_a_saved_method_behind_a_class_member_that_only_takes_assignments_is_rejected():
    """A battery whose class has a callable ``discharge`` with ``__set__`` but no ``__get__`` stores a saved bound
    method assigned to it in its instance dictionary, where a read finds it first (a descriptor without ``__get__``
    decides assignments, not reads): its copy would discharge the battery given.  The inspection reads as Python
    does and rejects it on the battery and its copy, advising the dictionary deletion (``del`` goes to the class
    member too), and the battery given keeps its state of charge."""
    from enex_analysis.solar_site import reject_own_methods

    class AssignOnly:
        """A callable class member that keeps what is assigned under its name in the instance dictionary."""

        def __call__(self, *args: Any) -> None:
            raise AssertionError("the class member is not called")

        def __set__(self, battery: Any, value: Any) -> None:
            vars(battery)["discharge"] = value

    class Logging(EnergyStorageSystem):
        """A battery whose ``discharge`` takes assignments itself."""

        discharge = AssignOnly()

    battery = Logging(SOC_init=0.5)
    battery.discharge = EnergyStorageSystem.discharge.__get__(battery)
    assert battery.discharge.__self__ is battery and copy.copy(battery).discharge.__self__ is battery
    message = (
        "^ess has its own discharge over its class's method .*: delete it, e.g. "
        + re.escape("del vars(ess)['discharge']")
        + "$"
    )
    for device in (battery, copy.copy(battery)):
        with pytest.raises(TypeError, match=message):
            reject_own_methods("ess", device)
    with pytest.raises(TypeError, match=message):
        EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)
    assert battery.SOC_ess == 0.5
    del vars(battery)["discharge"]
    reject_own_methods("ess", battery)


@pytest.mark.parametrize("binding", ["static", "class"])
def test_a_number_behind_a_descriptor_with_a_static_or_class_setter_takes_the_checked_float(binding):
    """A number the model's class keeps behind a descriptor whose ``__set__`` is a static or class method, built
    with an ``int``, is given its float as an assignment gives it (Python binds the setter): the model is built,
    holds the float and computes as one built with the float."""
    ratings: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()

    class Rating:
        """A heater rating kept outside the model, keyed by the model."""

        def __get__(self, model: Any, owner: Any = None) -> Any:
            return self if model is None else ratings[model]

    class Static(Rating):
        """Its setter a static method."""

        @staticmethod
        def __set__(model: Any, value: Any) -> None:
            ratings[model] = value

    class Class(Rating):
        """Its setter a class method."""

        @classmethod
        def __set__(cls, model: Any, value: Any) -> None:
            ratings[model] = value

    class Rated(ElectricBoiler):
        """A boiler whose heater rating lives in ``ratings``."""

        heater_capacity = (Static if binding == "static" else Class)()

    given, floated = Rated(**(BASE | {"heater_capacity": 3000})), Rated(**BASE)
    assert type(given.heater_capacity) is float and given.heater_capacity == 3000.0
    assert steady_of(given)["E_heater [W]"] == steady_of(floated)["E_heater [W]"] == 3000.0
    pd.testing.assert_frame_equal(minutes(given), minutes(floated), check_exact=True)


def test_an_attribute_name_of_a_str_subclass_is_rejected_without_its_code_running():
    """A device holding an instance attribute under a name of a ``str`` subclass is rejected as not a plain ``str``
    before any code of the name runs: rebuilding the dictionary would hash the name, which here raises."""
    from enex_analysis.solar_site import reject_own_methods

    class Name(str):
        """An attribute name whose hash raises once armed."""

        armed = False

        def __hash__(self) -> int:
            if type(self).armed:
                raise LookupError("the name was hashed")
            return str.__hash__(self)

    array = PhotovoltaicSystem()
    setattr(array, Name("tag"), 1)
    Name.armed = True
    message = "^PhotovoltaicSystem holds an instance attribute whose name is not a plain str "
    with pytest.raises(TypeError, match=message):
        reject_own_methods("pv", array)
    with pytest.raises(TypeError, match=message):
        EB_PV_ESS(pv=array, **BASE)


@pytest.mark.parametrize("work", ["steady", "dynamic"])
@pytest.mark.parametrize("bare", [False, True], ids=["stock", "no-pickling-or-size"])
@pytest.mark.parametrize("kind", [ElectricBoiler, GasBoilerTank], ids=["electric", "gas"])
def test_a_weak_proxy_given_to_the_class_is_resolved_without_looking_up_the_check(kind, bare, work):
    """A weak proxy given as ``self`` to the class's ``analyze_steady`` or ``analyze_dynamic`` is resolved to its
    model without looking up the model's check, also when the class turns off pickling and size reporting: the check
    is looked up only within the claim, so an error its lookup raises (here once, from ``__getattribute__``) is the
    work's error and does not vanish into the resolution of the proxy.  Nothing is left claimed or marked."""
    from enex_analysis.dynamic_context import _CLAIMED, _MODEL_WORK, _SETTING

    armed = [False]

    def __getattribute__(self: Any, name: str) -> Any:
        if name == "validate_configuration" and armed[0]:
            armed[0] = False
            raise RuntimeError("the check was looked up")
        return object.__getattribute__(self, name)

    body: dict[str, Any] = {"__getattribute__": __getattribute__}
    if bare:
        body |= {"__sizeof__": None, "__reduce_ex__": None}
    looking = type(kind.__name__, (kind,), body)
    model = looking(**(BASE if issubclass(kind, ElectricBoiler) else {}))
    proxy = weakref.proxy(model)
    armed[0] = True
    with pytest.raises(RuntimeError, match="^the check was looked up$"):
        if work == "steady":
            looking.analyze_steady(proxy, 45.0, 20.0, 1000.0)
        else:
            looking.analyze_dynamic(proxy, 60, 60, 45.0, [("00:00", "24:00", 0.5)], [20.0])
    assert not armed[0] and _CLAIMED == {} and _SETTING == {} and _MODEL_WORK.running is None
    assert same_result(looking.analyze_steady(proxy, 45.0, 20.0, 1000.0), steady_of(model))


def test_a_method_a_dataclass_holds_as_a_class_variable_stays_a_method():
    """A dataclass battery whose ``discharge`` is a ``ClassVar`` holding a function has it as a method of the class,
    not as a field default (``dataclasses.fields`` does not list it).  A saved bound method put back on such a battery
    is rejected on the battery, its copy and at ``EB_PV_ESS`` construction, since the copy would discharge the
    battery given, and the battery keeps its state of charge; once it is deleted the battery runs as a stock one."""
    import dataclasses

    from enex_analysis.solar_site import reject_own_methods

    def logged_discharge(self: Any, *args: Any, **kwargs: Any) -> Any:
        return EnergyStorageSystem.discharge(self, *args, **kwargs)

    @dataclasses.dataclass
    class Reporting(EnergyStorageSystem):
        """A battery whose ``discharge`` is a class variable."""

        discharge: ClassVar[Any] = logged_discharge

    battery = Reporting(SOC_init=0.5)
    assert "discharge" not in [field.name for field in dataclasses.fields(battery)]
    battery.discharge = battery.discharge
    message = "^ess has its own discharge over its class's method .*: delete it, e.g. del ess.discharge$"
    for device in (battery, copy.copy(battery)):
        with pytest.raises(TypeError, match=message):
            reject_own_methods("ess", device)
    with pytest.raises(TypeError, match=message):
        EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)
    assert battery.SOC_ess == 0.5
    del battery.discharge
    stock = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), **BASE)
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)
    assert same_result(one_sunny_minute(model), one_sunny_minute(stock)) and battery.SOC_ess == 0.5


@pytest.mark.parametrize("kind", [ElectricBoiler, GasBoilerTank], ids=["electric", "gas"])
def test_a_weak_proxy_given_to_the_class_finds_a_model_whose_instance_covers_its_methods(kind):
    """A model whose class turns off pickling and size reporting and whose instance covers its check and work
    methods with partials of them, as main ran it, is still found behind a weak proxy given to the class's
    ``analyze_steady`` or ``analyze_dynamic``: the private run its classes share identifies it, and no public
    attribute hides that."""
    bare = type(kind.__name__, (kind,), {"__sizeof__": None, "__reduce_ex__": None})
    model = bare(**(BASE if issubclass(kind, ElectricBoiler) else {}))
    for name in ("validate_configuration", "analyze_steady", "analyze_dynamic"):
        setattr(model, name, partial(getattr(model, name)))
    proxy = weakref.proxy(model)
    assert same_result(bare.analyze_steady(proxy, 45.0, 20.0, 1000.0), steady_of(model))
    assert same_result(bare.analyze_dynamic(proxy, 60, 60, 45.0, [("00:00", "24:00", 0.5)], [20.0]), minutes(model))
    model.validate_configuration()


def test_a_battery_given_behind_a_weak_proxy_is_copied_and_left_unchanged():
    """A battery given as ``ess`` behind a live weak proxy stands for the battery it refers to, as main ran it: the
    model copies that battery, runs as with the battery itself and leaves it charged as given.  An expired proxy is a
    ``TypeError`` naming ``ess``."""
    battery = EnergyStorageSystem(SOC_init=0.5)
    expected = one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), **BASE))
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=weakref.proxy(battery), **BASE)
    for _ in range(2):
        assert same_result(one_sunny_minute(model), expected)
    assert battery.SOC_ess == 0.5
    gone = EnergyStorageSystem(SOC_init=0.5)
    expired = weakref.proxy(gone)
    del gone
    with pytest.raises(TypeError, match="^ess is a weak proxy whose battery cannot be established "):
        EB_PV_ESS(pv=PhotovoltaicSystem(), ess=expired, **BASE)


@pytest.mark.parametrize("declaration", ["with-default", "bare"])
def test_a_saved_method_over_a_field_a_dataclass_subclass_declares_a_class_variable_is_rejected(declaration):
    """A dataclass battery inherits ``discharge`` as a field of instances whose default is a function, and its
    dataclass subclass declares the name a ``ClassVar`` again (with that default or none), so ``dataclasses.fields``
    no longer lists it and a read binds the function as a method.  A saved bound method put back on the subclass's
    battery is rejected on the battery, its copy and at ``EB_PV_ESS`` construction, since the copy would discharge
    the battery given, and the battery keeps its state of charge."""
    import dataclasses

    from enex_analysis.solar_site import reject_own_methods

    def logged_discharge(self: Any, *args: Any, **kwargs: Any) -> Any:
        return EnergyStorageSystem.discharge(self, *args, **kwargs)

    @dataclasses.dataclass
    class Parent(EnergyStorageSystem):
        """A battery whose ``discharge`` is a field holding a function."""

        discharge: Callable[..., Any] = logged_discharge

    if declaration == "with-default":

        @dataclasses.dataclass
        class Child(Parent):
            """A battery that declares the parent's field a class variable with the same function."""

            discharge: ClassVar[Callable[..., Any]] = logged_discharge  # type: ignore[misc]

    else:

        @dataclasses.dataclass
        class Child(Parent):
            """A battery that declares the parent's field a class variable without a value."""

            discharge: ClassVar[Callable[..., Any]]  # type: ignore[misc]

    battery = Child(SOC_init=0.5)
    assert "discharge" not in [field.name for field in dataclasses.fields(battery)]
    assert "discharge" not in vars(battery) and battery.discharge.__self__ is battery
    battery.discharge = battery.discharge
    message = "^ess has its own discharge over its class's method .*: delete it, e.g. del ess.discharge$"
    for device in (battery, copy.copy(battery)):
        with pytest.raises(TypeError, match=message):
            reject_own_methods("ess", device)
    with pytest.raises(TypeError, match=message):
        EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)
    assert battery.SOC_ess == 0.5
    del battery.discharge
    reject_own_methods("ess", battery)


def test_a_battery_found_by_its_charge_and_discharge_behind_a_weak_proxy_runs_as_the_battery_itself():
    """A battery whose class turns off pickling and size reporting has no object method that names it behind a weak
    proxy, but its ``charge`` and ``discharge`` do: given behind a live proxy it runs as given directly, twice, and
    both leave the battery charged as given."""
    plain = type("Plain", (EnergyStorageSystem,), {"__sizeof__": None, "__reduce_ex__": None})
    direct, behind = plain(SOC_init=0.5), plain(SOC_init=0.5)
    expected = one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=direct, **BASE))
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=weakref.proxy(behind), **BASE)
    for _ in range(2):
        assert same_result(one_sunny_minute(model), expected)
    assert direct.SOC_ess == behind.SOC_ess == 0.5


@pytest.mark.parametrize("key", ["str-subclass", "int"])
def test_a_class_attribute_name_that_is_not_a_plain_str_is_rejected_without_its_code_running(key):
    """A battery whose class holds an attribute under a name that is not a plain ``str`` (a ``str`` subclass whose
    ``__eq__`` raises once armed, or an ``int``) is rejected as such: Python's own lookup of a name there may compare
    it with that key, so the inspection reads the class's stored names first and runs none of their code, also when
    the battery's own attributes have plain names."""
    from enex_analysis.solar_site import reject_own_methods

    class Name(str):
        """A class attribute name whose comparison raises once armed."""

        armed = False
        __hash__ = str.__hash__

        def __eq__(self, other: object) -> bool:
            if type(self).armed:
                raise LookupError("the name was compared")
            return str.__eq__(self, other)

    local = type("Local", (EnergyStorageSystem,), {Name("note") if key == "str-subclass" else 5: "default"})
    battery = local(SOC_init=0.5)
    battery.note = "test"
    assert all(type(name) is str for name in vars(battery))
    Name.armed = True
    message = "^Local holds a class attribute whose name is not a plain str "
    with pytest.raises(TypeError, match=message):
        reject_own_methods("ess", battery)
    with pytest.raises(TypeError, match=message):
        EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)
    assert battery.SOC_ess == 0.5


@pytest.mark.parametrize("key", ["str-subclass", "int"])
def test_a_model_whose_class_holds_a_name_that_is_not_a_plain_str_is_rejected(key):
    """A boiler whose class holds an attribute under a name that is not a plain ``str`` is rejected by its check, which
    reads the class to store its numbers' floats without running the name's code (an ``__eq__`` that raises once
    armed).  The name is one the model never looks up: Python's own lookup of a name the model uses (an assignment in
    the constructor, a method call) may compare it before the check, as on any object."""

    class Name(str):
        """A class attribute name whose comparison raises once armed."""

        armed = False
        __hash__ = str.__hash__

        def __eq__(self, other: object) -> bool:
            if type(self).armed:
                raise LookupError("the name was compared")
            return str.__eq__(self, other)

    local = type("Local", (ElectricBoiler,), {Name("note") if key == "str-subclass" else 5: "default"})
    Name.armed = True
    with pytest.raises(TypeError, match="^Local holds a class attribute whose name is not a plain str "):
        local(**BASE)


def test_the_advice_on_a_saved_method_names_the_dictionary_when_the_class_defines_its_own_deletion():
    """For a battery whose class defines its own ``__delattr__`` (here one that refuses), ``del ess.discharge`` does
    what that method decides, so the rejection of a saved method advises deleting the entry through ``vars(ess)``;
    following that advice clears the battery."""
    from enex_analysis.solar_site import reject_own_methods

    class Kept(EnergyStorageSystem):
        """A battery whose attributes cannot be deleted through ``del``."""

        def __delattr__(self, name: str) -> None:
            raise AttributeError("deletion disabled")

    battery = Kept(SOC_init=0.5)
    battery.discharge = battery.discharge
    message = (
        "^ess has its own discharge over its class's method .*: "
        + re.escape("delete it, e.g. del vars(ess)['discharge']")
        + "$"
    )
    with pytest.raises(TypeError, match=message):
        reject_own_methods("ess", battery)
    del vars(battery)["discharge"]
    reject_own_methods("ess", battery)


@pytest.mark.parametrize("slots", [False, True], ids=["dictionary", "slots"])
def test_a_callable_field_with_its_own_default_is_the_battery_s_value_with_or_without_slots(slots):
    """A dataclass battery's parent holds a function under a ``ClassVar`` and the battery declares the name a field of
    instances with another callable as its own default.  ``@dataclass(slots=True)`` keeps that default only in the
    field, under a slot, yet the value is the battery's data either way, so the battery runs as one without the
    field.  A field that takes the inherited method as its default, or a plain slot holding a saved bound method,
    stays a method and is rejected with or without slots."""
    import dataclasses

    from enex_analysis.solar_site import reject_own_methods

    @dataclasses.dataclass
    class Logging(EnergyStorageSystem):
        """A battery whose class keeps a function under ``log``."""

        log: ClassVar[Callable[..., Any]] = repr

    @dataclasses.dataclass(slots=slots)  # type: ignore[literal-required]
    class Battery(Logging):
        """A battery whose ``log`` is a field of instances with ``print`` as its default."""

        log: Callable[..., Any] = print  # type: ignore[misc]

    @dataclasses.dataclass(slots=slots)  # type: ignore[literal-required]
    class Inheriting(EnergyStorageSystem):
        """A battery whose ``discharge`` field takes the inherited method as its default."""

        discharge: Callable[..., Any] = EnergyStorageSystem.discharge  # type: ignore[assignment]

    battery, stock = Battery(SOC_init=0.5), EnergyStorageSystem(SOC_init=0.5)
    assert battery.log is copy.copy(battery).log is print
    expected = one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=stock, **BASE))
    assert same_result(one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)), expected)
    assert battery.SOC_ess == 0.5
    where = "holds discharge in a slot" if slots else "has its own discharge"
    with pytest.raises(TypeError, match=f"^ess {where} over its class's method "):
        reject_own_methods("ess", Inheriting(SOC_init=0.5))

    class Slotted(EnergyStorageSystem):
        """A battery with a slot over its class's ``charge``."""

        __slots__ = ("charge",)

    plain = Slotted(SOC_init=0.5)
    plain.charge = EnergyStorageSystem.charge.__get__(plain)
    with pytest.raises(TypeError, match="^ess holds charge in a slot over its class's method "):
        reject_own_methods("ess", plain)


def test_the_advice_on_a_saved_method_names_no_vars_deletion_when_the_class_covers_its_dictionary():
    """For a battery whose class keeps a saved method behind a member that only takes assignments and gives a
    read-only view as its ``__dict__``, ``vars(ess)`` is that view, so the rejection advises deleting the entry from
    the instance dictionary itself or giving a new battery, not ``del vars(ess)[...]``.  Deleting it from the
    dictionary the view covers clears the battery."""
    import types

    from enex_analysis.solar_site import reject_own_methods

    class AssignOnly:
        """A callable class member that keeps what is assigned under its name in the instance dictionary."""

        def __call__(self, *args: Any) -> None:
            raise AssertionError("the class member is not called")

        def __set__(self, battery: Any, value: Any) -> None:
            super(Viewing, battery).__dict__["discharge"] = value  # type: ignore[misc]

    class Viewing(EnergyStorageSystem):
        """A battery whose ``discharge`` takes assignments and whose ``__dict__`` is a read-only view."""

        discharge = AssignOnly()

        @property  # type: ignore[misc]
        def __dict__(self) -> Any:  # type: ignore[override]
            return types.MappingProxyType(super().__dict__)

    battery = Viewing(SOC_init=0.5)
    battery.discharge = EnergyStorageSystem.discharge.__get__(battery)
    message = (
        "^ess has its own discharge over its class's method .*: "
        + re.escape(
            "delete it from ess's instance dictionary (its class defines its own __dict__ or __getattribute__, so "
            "vars(ess) may not give that dictionary), or give a new ess built without it"
        )
        + "$"
    )
    with pytest.raises(TypeError, match=message):
        reject_own_methods("ess", battery)
    with pytest.raises(TypeError, match="does not support item deletion"):
        del vars(battery)["discharge"]
    del super(Viewing, battery).__dict__["discharge"]
    reject_own_methods("ess", battery)


@pytest.mark.parametrize("work", ["steady", "dynamic"])
def test_a_hook_cannot_take_the_check_before_the_model_s_own_check_reads_its_settings(work):
    """A profile hook that calls the base check when a subclass's ``validate_configuration`` is entered, before it
    reads a setting, is refused within a run or snapshot: the base check would store the setting's float first, so
    the override, which rejects anything but a Python float and leaves the base check to the run, would approve it.
    The override still rejects the NumPy float, and nothing is left claimed or marked."""
    from enex_analysis.dynamic_context import _CLAIMED, _MODEL_WORK, _SETTING

    refused: list[str] = []

    class Rated(ElectricBoiler):
        """A boiler whose own check requires a Python float heater rating."""

        def validate_configuration(self) -> None:
            if type(self.heater_capacity) is not float:
                raise TypeError("the heater rating must be a Python float")

    def hook(frame: Any, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is Rated.validate_configuration.__code__:
            try:
                ElectricBoiler.validate_configuration(model)
            except RuntimeError as error:
                refused.append(str(error))

    model = Rated(**BASE)
    model.heater_capacity = np.float16(3001)
    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        with pytest.raises(TypeError, match="^the heater rating must be a Python float$"):
            steady_of(model) if work == "steady" else minutes(model)
    finally:
        sys.setprofile(previous)
    doing = "takes its steady snapshot" if work == "steady" else "runs"
    assert refused == [
        f"Rated cannot be checked here while it {doing}: within the work its base check is called only by its own "
        "validate_configuration (an override, directly or through super()), not by code a hook, a callback or a "
        "helper runs"
    ]
    assert type(model.heater_capacity) is np.float16
    assert _CLAIMED == {} and _SETTING == {} and _MODEL_WORK.running is None and _MODEL_WORK.checking is None


@pytest.mark.parametrize("work", ["steady", "dynamic"])
def test_a_function_kept_from_an_earlier_check_cannot_take_the_turn_as_a_profile_hook(work):
    """A function defined inside a subclass's ``validate_configuration``, kept from the check at construction and then
    installed as a profile hook, calls the base check when the override is entered in a run or snapshot, before it
    reads a setting.  Its code lies inside the override's, but it is not the override calling: it is refused, the
    override still rejects the NumPy float, and nothing is left claimed or marked."""
    from enex_analysis.dynamic_context import _CLAIMED, _MODEL_WORK, _SETTING

    kept: list[Callable[[Any, str, object], None]] = []
    refused: list[str] = []

    class Rated(ElectricBoiler):
        """A boiler whose own check requires a Python float heater rating and keeps a function it defines."""

        def validate_configuration(self) -> None:
            def watch(frame: Any, event: str, arg: object) -> None:
                if event == "call" and frame.f_code is Rated.validate_configuration.__code__:
                    try:
                        ElectricBoiler.validate_configuration(self)
                    except RuntimeError as error:
                        refused.append(str(error))

            if type(self.heater_capacity) is not float:
                raise TypeError("the heater rating must be a Python float")
            kept.append(watch)

    model = Rated(**BASE)
    model.heater_capacity = np.float16(3001)
    previous = sys.getprofile()
    sys.setprofile(kept[-1])
    try:
        with pytest.raises(TypeError, match="^the heater rating must be a Python float$"):
            steady_of(model) if work == "steady" else minutes(model)
    finally:
        sys.setprofile(previous)
    doing = "takes its steady snapshot" if work == "steady" else "runs"
    assert refused == [
        f"Rated cannot be checked here while it {doing}: within the work its base check is called only by its own "
        "validate_configuration (an override, directly or through super()), not by code a hook, a callback or a "
        "helper runs"
    ]
    assert type(model.heater_capacity) is np.float16
    assert _CLAIMED == {} and _SETTING == {} and _MODEL_WORK.running is None and _MODEL_WORK.checking is None


def test_a_check_a_thread_starts_with_no_python_frame_below_it_checks_the_model():
    """A model's ``validate_configuration`` given to ``_thread.start_new_thread`` is the first Python frame of its
    thread.  With no run or snapshot waiting for its check it checks the model as a direct call does, without looking
    for a caller, and the model is checked again afterwards."""
    import _thread

    model = ElectricBoiler(**BASE)
    failures: list[tuple[str, str]] = []
    done = threading.Event()
    entry = model.validate_configuration
    released = weakref.ref(entry, lambda _: done.set())  # the thread holds the last reference until the call ends
    previous = sys.unraisablehook

    def record(failure: Any) -> None:
        failures.append((failure.exc_type.__name__, str(failure.exc_value)))

    sys.unraisablehook = record
    try:
        _thread.start_new_thread(entry, ())
        del entry
        assert done.wait(10)
    finally:
        sys.unraisablehook = previous
    assert failures == [] and released() is None
    model.validate_configuration()


@pytest.mark.parametrize("work", ["steady", "dynamic"])
@pytest.mark.parametrize(
    "route", ["parent", "decorated", "cached", "wrapper", "partial", "closure", "nested", "instance", "helper"]
)
def test_the_model_s_own_check_takes_the_turn_through_a_parent_a_decorator_or_its_instance(route, work):
    """Within a run or snapshot, the base check takes the work's turn when the model's own ``validate_configuration``
    calls it: through a parent's override, through a decorator that stores ``__wrapped__`` (a Python wrapper made with
    ``functools.wraps``, ``functools.lru_cache``'s C wrapper, or a callable wrapper object whose ``__call__`` forwards
    to it), through ``functools.partialmethod``, or as a function the model holds itself.  Each runs as the stock
    boiler and keeps the subclass's rule.  A function the override calls that is not the model's check (a helper, a
    function defined inside the override, or a decorator's wrapper that only holds the function in its closure) is
    refused, and the run raises that refusal."""
    import functools
    import types

    calls: list[str] = []

    class Logged:
        """A decorator object: it stores the function as ``__wrapped__``, binds itself and forwards each call."""

        def __init__(self, check: Callable[..., None]) -> None:
            functools.update_wrapper(self, check)

        def __get__(self, model: Any, owner: type) -> Any:
            return self if model is None else types.MethodType(self, model)

        def __call__(self, *args: Any) -> None:
            calls.append("decorator")
            self.__wrapped__(*args)  # type: ignore[attr-defined]

    def logged(check: Callable[[Any], None]) -> Callable[[Any], None]:
        @functools.wraps(check)
        def wrapper(self: Any) -> None:
            calls.append("decorator")
            check(self)

        return wrapper

    def plain(check: Callable[[Any], None]) -> Callable[[Any], None]:
        def wrapper(self: Any) -> None:
            calls.append("decorator")
            check(self)

        return wrapper

    def helper(model: Any) -> None:
        ElectricBoiler.validate_configuration(model)

    class Parent(ElectricBoiler):
        """A boiler whose own check calls the base check, then limits the loss coefficient."""

        def validate_configuration(self) -> None:
            if route == "helper":
                helper(self)
            else:
                super().validate_configuration()
            if self.UA_tank > 5.0:
                raise ValueError("UA exceeds approved range")

    class Child(Parent):
        """A boiler whose own check calls its parent's."""

        def validate_configuration(self, note: str = "child") -> None:
            calls.append(note)
            if route != "nested":
                super().validate_configuration()
                return

            def delegate() -> None:
                super(Child, self).validate_configuration()

            delegate()

    if route in ("decorated", "closure"):
        wrap = logged if route == "decorated" else plain
        Child.validate_configuration = wrap(Child.validate_configuration)  # type: ignore[method-assign]
    if route == "cached":  # a C wrapper with no frame of its own; maxsize=0 calls the function every time
        Child.validate_configuration = functools.lru_cache(maxsize=0)(Child.validate_configuration)  # type: ignore[method-assign]
    if route == "wrapper":
        Child.validate_configuration = Logged(Child.validate_configuration)  # type: ignore[method-assign]
    if route == "partial":  # binds with a C partial, with no frame of its own
        Child.validate_configuration = functools.partialmethod(Child.validate_configuration, "partial")  # type: ignore[assignment]
    if route == "instance":
        model: Any = Parent(**BASE)
        model.validate_configuration = lambda: Parent.validate_configuration(model)
    else:
        model = Child(**BASE)
    expected = steady_of(ElectricBoiler(**BASE)) if work == "steady" else minutes(ElectricBoiler(**BASE))
    calls.clear()
    if route in ("helper", "closure", "nested"):
        doing = "takes its steady snapshot" if work == "steady" else "runs"
        with pytest.raises(RuntimeError, match=f"^Child cannot be checked here while it {doing}: within the work "):
            steady_of(model) if work == "steady" else minutes(model)
        return
    got = steady_of(model) if work == "steady" else minutes(model)
    assert same_result(got, expected)
    assert calls == {
        "decorated": ["decorator", "child"],
        "wrapper": ["decorator", "child"],
        "partial": ["partial"],
        "instance": [],
    }.get(route, ["child"])
    model.UA_tank = 7.0
    with pytest.raises(ValueError, match="^UA exceeds approved range$"):
        steady_of(model) if work == "steady" else minutes(model)


@pytest.mark.parametrize("work", ["steady", "dynamic"])
@pytest.mark.parametrize("kind", ["closure", "wrapper"])
def test_a_hook_sharing_the_decorator_s_code_cannot_take_the_turn(kind, work):
    """One listener factory, or one listener class, makes both the decorator of a subclass's ``validate_configuration``
    and a profile hook that calls the base check when the decorated body is entered, before it reads a setting.  The
    hook runs the decorator's code, but with other captured values or as another listener object, so it is not the
    model's check: it is refused, the work raises that refusal before the body runs, the NumPy float is left as given,
    and nothing is left claimed or marked.  Without the hook the decorated override rejects the NumPy float."""
    import functools
    import types

    from enex_analysis.dynamic_context import _CLAIMED, _MODEL_WORK, _SETTING

    def listener(target: Callable[..., Any], arity: int, when: Callable[..., bool]) -> Callable[..., Any]:
        @functools.wraps(target)
        def dispatch(*args: Any) -> Any:
            if when(*args):
                return target(*args[:arity])
            return None

        return dispatch

    class Listener:
        """A listener object: it stores its target as ``__wrapped__``, binds itself and forwards matching calls."""

        def __init__(self, target: Callable[..., Any], arity: int, when: Callable[..., bool]) -> None:
            functools.update_wrapper(self, target)
            self.arity, self.when = arity, when

        def __get__(self, model: Any, owner: type) -> Any:
            return self if model is None else types.MethodType(self, model)

        def __call__(self, *args: Any) -> Any:
            if self.when(*args):
                return self.__wrapped__(*args[: self.arity])  # type: ignore[attr-defined]
            return None

    make: Any = listener if kind == "closure" else Listener

    def body(self: Any) -> None:
        if type(self.heater_capacity) is not float:
            raise TypeError("the heater rating must be a Python float")

    class Rated(ElectricBoiler):
        """A boiler whose decorated own check requires a Python float heater rating."""

        validate_configuration = make(body, 1, lambda model: True)

    def entered(frame: Any, event: str, arg: object) -> bool:
        return event == "call" and frame.f_code is body.__code__

    def work_on(model: Any) -> Any:
        return steady_of(model) if work == "steady" else minutes(model)

    model = Rated(**BASE)
    model.heater_capacity = np.float16(3001)
    with pytest.raises(TypeError, match="^the heater rating must be a Python float$"):
        work_on(model)
    hook = make(super(Rated, model).validate_configuration, 0, entered)  # calls the base check with no frame between
    doing = "takes its steady snapshot" if work == "steady" else "runs"
    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        with pytest.raises(RuntimeError, match=f"^Rated cannot be checked here while it {doing}: within the work "):
            work_on(model)
    finally:
        sys.setprofile(previous)
    assert type(model.heater_capacity) is np.float16
    assert _CLAIMED == {} and _SETTING == {} and _MODEL_WORK.running is None and _MODEL_WORK.checking is None


@pytest.mark.parametrize("slots", [False, True], ids=["dictionary", "slots"])
@pytest.mark.parametrize("parent", ["reused-slot", "overriding"])
def test_a_field_restoring_the_inherited_method_stays_a_method_past_a_parent_s_slot_or_override(parent, slots):
    """A dataclass battery declares ``discharge`` a field of instances with TMHP's own method as its default, below a
    slotted dataclass parent whose field gives ``print`` (the battery reuses that slot) or below a parent that
    overrides the method (the battery gets a slot of its own).  The field holds the method its base class supplied,
    with or without slots, so the battery is rejected as it is built and again once the method is saved bound to it,
    at inspection and when a model is made, and the battery given is left as it was."""
    import dataclasses

    from enex_analysis.solar_site import reject_own_methods

    @dataclasses.dataclass(slots=True)
    class Printing(EnergyStorageSystem):
        """A slotted battery whose ``discharge`` field gives ``print``."""

        discharge: Callable[..., Any] = print  # type: ignore[assignment]

    class Overriding(EnergyStorageSystem):
        """A battery that overrides ``discharge`` and calls TMHP's."""

        def discharge(self, *args: Any, **kwargs: Any) -> Any:
            return super().discharge(*args, **kwargs)

    base: Any = Printing if parent == "reused-slot" else Overriding

    @dataclasses.dataclass(slots=slots)  # type: ignore[literal-required]
    class Battery(base):  # type: ignore[valid-type,misc]
        """A battery whose ``discharge`` field takes TMHP's method as its default."""

        discharge: Callable[..., Any] = EnergyStorageSystem.discharge

    battery = Battery(SOC_init=0.5)
    assert battery.discharge is EnergyStorageSystem.discharge
    where = "holds discharge in a slot" if slots else "has its own discharge"
    message = f"^ess {where} over its class's method "
    for _ in ("as built", "saved bound"):
        with pytest.raises(TypeError, match=message):
            reject_own_methods("ess", battery)
        with pytest.raises(TypeError, match=message):
            EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)
        battery.discharge = EnergyStorageSystem.discharge.__get__(battery)
        assert copy.copy(battery).discharge.__self__ is battery
    assert battery.SOC_ess == 0.5


@pytest.mark.parametrize("slots", [False, True], ids=["dictionary", "slots"])
def test_a_battery_reusing_a_parent_s_slot_keeps_its_own_callable_default_as_its_value(slots):
    """A class keeps ``repr`` under ``log``, a slotted dataclass parent repeats it as the default of its field, and the
    battery redeclares the field with ``print``.  With slots the battery reuses the parent's slot and keeps its
    default only in its own field, yet the value is the battery's data, as without slots: the battery runs as the
    stock one, its copy holds ``print`` and its state of charge is left as given."""
    import dataclasses

    @dataclasses.dataclass
    class Logging(EnergyStorageSystem):
        """A battery whose class keeps a function under ``log``."""

        log: ClassVar[Callable[..., Any]] = repr

    @dataclasses.dataclass(slots=True)
    class Repeating(Logging):
        """A slotted battery whose ``log`` field repeats the class's function as its default."""

        log: Callable[..., Any] = repr  # type: ignore[misc]

    @dataclasses.dataclass(slots=slots)  # type: ignore[literal-required]
    class Battery(Repeating):
        """A battery whose ``log`` field gives ``print``."""

        log: Callable[..., Any] = print  # type: ignore[misc]

    battery, stock = Battery(SOC_init=0.5), EnergyStorageSystem(SOC_init=0.5)
    assert ("log" in vars(Battery)) is not slots  # with slots the parent's slot serves
    assert battery.log is copy.copy(battery).log is print
    expected = one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=stock, **BASE))
    assert same_result(one_sunny_minute(EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)), expected)
    assert battery.SOC_ess == 0.5


@pytest.mark.parametrize("deletion", ["object", "own"])
def test_the_advice_on_a_saved_method_in_a_dictionary_subclass_is_what_deletes_it(deletion):
    """A battery's instance dictionary is a ``dict`` subclass whose ``__delitem__`` refuses and whose ``items`` is not
    to be read.  Inspection reads neither.  With ``object``'s ``__delattr__`` the advice is ``del ess.discharge``,
    which Python carries out on the dictionary itself; with a class that defines its own, ``del vars(ess)[...]``
    would call the subclass's deletion, so the advice names the dictionary's class and a rebuilt battery instead.
    Following the advice clears the battery."""
    from enex_analysis.solar_site import reject_own_methods

    calls: list[str] = []

    class Journal(dict):  # type: ignore[type-arg]
        """An instance dictionary with its own deletion and reading."""

        def __delitem__(self, key: Any) -> None:
            calls.append("delitem")
            raise KeyError("use the journal's own removal")

        def items(self) -> Any:
            calls.append("items")
            raise AssertionError("the dictionary's own reading is not called")

    class Kept(EnergyStorageSystem):
        """A battery whose attributes cannot be deleted through ``del``."""

        def __delattr__(self, name: str) -> None:
            raise AttributeError("deletion disabled")

    battery: Any = EnergyStorageSystem(SOC_init=0.5) if deletion == "object" else Kept(SOC_init=0.5)
    battery.__dict__ = Journal(dict(dict.items(vars(battery))))
    battery.discharge = battery.discharge
    if deletion == "object":
        advice = "delete it, e.g. del ess.discharge"
    else:
        advice = (
            "delete it from ess's instance dictionary as that dictionary's class, Journal, supports (its own "
            "deletion decides what del vars(ess)['discharge'] does), or give a new ess built without it"
        )
    with pytest.raises(
        TypeError, match="^ess has its own discharge over its class's method .*: " + re.escape(advice) + "$"
    ):
        reject_own_methods("ess", battery)
    assert calls == []
    if deletion == "object":
        del battery.discharge
    else:
        with pytest.raises(KeyError, match="use the journal's own removal"):
            del vars(battery)["discharge"]
        dict.__delitem__(vars(battery), "discharge")
    reject_own_methods("ess", battery)
    assert calls == ([] if deletion == "object" else ["delitem"])


def test_a_field_a_battery_only_inherits_is_the_method_of_a_class_that_overrides_it():
    """A dataclass battery inherits, without declaring it again, a field whose default is ``print`` from a dataclass
    parent, below a class that overrides the name with a method.  ``@dataclass`` sets no class attribute for a field
    a class only inherits, so the name is that class's method, and a bound method of it saved in the field is
    rejected."""
    import dataclasses

    from enex_analysis.solar_site import reject_own_methods

    @dataclasses.dataclass
    class Logging(EnergyStorageSystem):
        """A battery whose ``log`` field gives ``print``."""

        log: Callable[..., Any] = print

    class Overriding(Logging):
        """A battery whose class overrides ``log`` with a method."""

        def log(self, *args: Any) -> None:  # type: ignore[override]
            return None

    @dataclasses.dataclass
    class Battery(Overriding):
        """A battery that only inherits the ``log`` field."""

    battery = Battery(SOC_init=0.5)
    battery.log = Overriding.log.__get__(battery)  # type: ignore[method-assign]
    with pytest.raises(TypeError, match="^ess has its own log over its class's method "):
        reject_own_methods("ess", battery)


@pytest.mark.parametrize("slots", ["none", "empty"])
def test_a_field_whose_default_was_deleted_from_its_class_leaves_the_name_to_the_inherited_method(slots):
    """A dataclass battery without slots for its fields (none, or an empty ``__slots__`` written by hand) declares
    ``discharge`` a field with ``print`` as its default, and the default is then deleted from the class.  Python's
    lookup then finds TMHP's method under the name, so a bound method of it saved in the field is rejected, at
    inspection and when a model is made, and the battery given is left as it was: only a field kept in a slot
    (``@dataclass(slots=True)``) has its default read in place of the class attribute."""
    import dataclasses

    from enex_analysis.solar_site import reject_own_methods

    namespace: dict[str, Any] = {"__slots__": ()} if slots == "empty" else {}
    namespace |= {"__annotations__": {"discharge": Callable[..., Any]}, "discharge": print}
    battery_class: Any = dataclasses.dataclass(type("Battery", (EnergyStorageSystem,), namespace))
    del battery_class.discharge
    battery = battery_class(SOC_init=0.5)
    battery.discharge = EnergyStorageSystem.discharge.__get__(battery)
    assert copy.copy(battery).discharge.__self__ is battery
    message = "^ess has its own discharge over its class's method "
    with pytest.raises(TypeError, match=message):
        reject_own_methods("ess", battery)
    with pytest.raises(TypeError, match=message):
        EB_PV_ESS(pv=PhotovoltaicSystem(), ess=battery, **BASE)
    assert battery.SOC_ess == 0.5
