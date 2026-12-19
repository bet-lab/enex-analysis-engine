"""Solar clock and collector controls: required site and start time, protections, balances.

Every scenario that evaluates a collector or a PV array needs the model's
``site`` and ``start_time``: the sun is placed from them.  The collector runs
under TMHP's controller and protections — differential latch, storage limit,
boiling protection, drain-back freeze protection and stagnation lock-out — and
each protection set by the user changes what the collector does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tank_checks import NOON, RHO_C, flow, solar_clock
from test_tank_solar_pv import BASE, DAY, assert_closed, collector_energy_residual, daylight

from enex_analysis import dynamic_context as dc
from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.solar_assisted_gas_boiler import SolarAssistedGasBoiler
from enex_analysis.solar_site import BeamBelowHorizonWarning, MissingSolarClockError, Site
from enex_analysis.tmhp.subsystems import PhotovoltaicSystem, SolarThermalCollector

HOUR = 3600
NO_CLOCK = {k: v for k, v in BASE.items() if k not in ("site", "start_time")}


def steps(model, n: int, *, dt: int = 60, T_init: float, T0: float = 20.0, I_DN: float = 800.0, draws=(), **kw):
    """``n`` steps of constant weather; returns the result frame."""
    return model.analyze_dynamic(n * dt, dt, T_init, list(draws), [T0] * n, I_DN_schedule=[I_DN] * n, **kw)


def loop(collector: SolarThermalCollector, **kw) -> EB_STC_tank:
    """Electric boiler with a tank-loop collector, its heater off, at noon."""
    return EB_STC_tank(stc=collector, **(BASE | {"heater_capacity": 0.0} | kw))


# --------------------------------------------------------------- solar clock


@pytest.mark.parametrize(
    "make",
    [
        lambda kw: EB_STC_tank(stc=SolarThermalCollector(), **kw),
        lambda kw: EB_STC_preheat(stc=SolarThermalCollector(), **kw),
        lambda kw: EB_PV_ESS(pv=PhotovoltaicSystem(), **kw),
    ],
    ids=["eb-loop", "eb-preheat", "pv"],
)
@pytest.mark.parametrize("missing", ["site", "start_time"])
def test_electric_solar_models_require_site_and_start_time(make, missing):
    """site and start_time are required keywords: there is no default location or clock."""
    kw = dict(BASE)
    del kw[missing]
    with pytest.raises(TypeError, match=missing):
        make(kw)


@pytest.mark.parametrize(
    "make",
    [
        lambda kw: GasBoilerTank(stc=SolarThermalCollector(), dV_mix_w_out_max=1e-4, **kw),
        lambda kw: GasBoilerTank(stc=SolarThermalCollector(), stc_mode="mains_preheat", **kw),
        lambda kw: SolarAssistedGasBoiler(stc=SolarThermalCollector(), dV_mix_w_out_max=1e-4, **kw),
        lambda kw: ElectricBoiler(
            subsystems={"stc": dc.SolarCollectorTankLoop(SolarThermalCollector())}, **NO_CLOCK, **kw
        ),
    ],
    ids=["gas-loop", "gas-preheat", "solar-gas", "subsystem"],
)
@pytest.mark.parametrize(
    "given, missing",
    [({}, "site"), ({"site": Site(37.57, 126.98, 9.0)}, "start_time"), ({"start_time": NOON}, "site")],
    ids=["neither", "no-start", "no-site"],
)
def test_a_missing_site_or_start_time_is_a_named_error_at_construction(make, given, missing):
    """A collector without the model's site and start time stops the construction, naming what is missing."""
    with pytest.raises(MissingSolarClockError, match=rf"needs the model's site and start_time.*{missing}|{missing}"):
        make(given)


def test_a_model_without_a_collector_needs_no_site():
    """Non-solar models run as before without a site or start time."""
    df = ElectricBoiler(**NO_CLOCK).analyze_dynamic(120, 60, 45.0, [], [20.0, 20.0])
    assert df["solver_converged [-]"].all()
    assert GasBoilerTank().analyze_dynamic(120, 60, 45.0, [], [20.0, 20.0])["solver_converged [-]"].all()


@pytest.mark.parametrize(
    "bad, match",
    [
        ((91.0, 0.0, 0.0), "latitude"),
        ((0.0, -181.0, 0.0), "longitude"),
        ((0.0, 0.0, 15.0), "utc_offset_h"),
        ((True, 0.0, 0.0), "latitude"),
        (("37", 0.0, 0.0), "latitude"),
        ((float("nan"), 0.0, 0.0), "latitude"),
    ],
)
def test_site_values_are_checked(bad, match):
    with pytest.raises(ValueError, match=match):
        Site(*bad)


@pytest.mark.parametrize("start_time", ["not a time", 0, 3.5, True])
def test_a_start_time_that_is_no_calendar_time_is_rejected(start_time):
    with pytest.raises(ValueError, match="start_time"):
        loop(SolarThermalCollector(), start_time=start_time)


def test_a_site_that_is_no_site_is_rejected():
    with pytest.raises(TypeError, match="Site"):
        loop(SolarThermalCollector(), site=(37.57, 126.98, 9.0))


@pytest.mark.parametrize(
    "field, value", [("latitude", 35.0), ("longitude", 129.0), ("utc_offset_h", 8.0), ("start_time", "2026-01-01")]
)
def test_a_device_placed_elsewhere_conflicts_with_the_model_site(field, value):
    """A collector or PV array set to another place or clock than the model's is a named error, not overridden."""
    with pytest.raises(ValueError, match=field):
        loop(SolarThermalCollector(**{field: value}))
    with pytest.raises(ValueError, match=field):
        EB_PV_ESS(pv=PhotovoltaicSystem(**{field: value}), **BASE)


def test_a_device_at_the_model_site_is_accepted_and_left_unchanged():
    collector = SolarThermalCollector(latitude=37.57, longitude=126.98, utc_offset_h=9.0, start_time=NOON)
    steps(loop(collector), 2, T_init=40.0)
    default = SolarThermalCollector()
    model = loop(default)
    steps(model, 2, T_init=40.0)
    assert default.start_time is None and default.latitude == SolarThermalCollector().latitude


def test_the_start_time_moves_the_sun():
    """The same schedule run from midnight puts the noon sun twelve hours later."""
    noon = steps(loop(SolarThermalCollector()), 1, T_init=40.0)
    midnight = EB_STC_tank(stc=SolarThermalCollector(), **(DAY | {"heater_capacity": 0.0}))
    later = midnight.analyze_dynamic(13 * HOUR, HOUR, 40.0, [], [20.0] * 13, I_DN_schedule=[0.0] * 12 + [800.0]).iloc[
        -1
    ]
    assert later["I_sol_stc [W/m2]"] == pytest.approx(noon["I_sol_stc [W/m2]"].iloc[0], rel=0.05)


def test_beam_below_the_horizon_is_dropped_with_one_warning():
    """Beam irradiance given at night is TMHP's to drop; the run says so once, with the count and first time."""
    model = EB_STC_tank(stc=SolarThermalCollector(), **(DAY | {"heater_capacity": 0.0}))
    with pytest.warns(BeamBelowHorizonWarning, match=r"in 3 step\(s\), the first starting at 0 s") as record:
        df = steps(model, 3, T_init=40.0)
    assert len([w for w in record if issubclass(w.category, BeamBelowHorizonWarning)]) == 1
    np.testing.assert_allclose(df["I_sol_stc [W/m2]"], 0.0)
    assert not df["stc_active [-]"].any()


def test_pv_beam_below_the_horizon_warns_too():
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), **DAY)
    with pytest.warns(BeamBelowHorizonWarning, match="PV array"):
        df = steps(model, 2, T_init=45.0)
    np.testing.assert_allclose(df["E_pv_out [W]"], 0.0)


def test_no_warning_for_irradiance_after_sunset_below_the_threshold():
    """A beam of at most 1 W/m² at night (sensor noise) is dropped without a warning."""
    model = EB_STC_tank(stc=SolarThermalCollector(), **(DAY | {"heater_capacity": 0.0}))
    df = steps(model, 2, T_init=40.0, I_DN=1.0)
    assert not df["stc_active [-]"].any()


# ------------------------------------------------------- differential latch


def test_differential_start_needs_dT_stc_on():
    """The stopped pump starts when the idle collector is dT_stc_on above the tank; a larger dT_stc_on keeps it off."""
    r = steps(loop(SolarThermalCollector()), 1, T_init=40.0).iloc[0]
    assert r["stc_active [-]"]
    stag = r["T_stc_stag [°C]"]
    held = steps(loop(SolarThermalCollector(dT_stc_on=stag - 40.0 + 1.0)), 1, T_init=40.0).iloc[0]
    assert not held["stc_active [-]"] and held["E_stc_pump [W]"] == 0.0


def test_a_running_pump_latches_on_while_the_outlet_stays_dT_stc_off_above():
    """Once running, the pump keeps running on dT_stc_off alone, though the collector is no longer dT_stc_on above.

    With ``dT_stc_on = 60 K`` the pump starts at 800 W/m² (idle collector
    ~130 °C over a 40 °C tank).  At 400 W/m² the idle collector is ~84 °C, less
    than 60 K above the tank, but the running outlet stays more than
    ``dT_stc_off`` above it: the running pump stays on, a stopped one does not
    start.  With TMHP's default 6 K the stopped pump starts at 400 W/m² too.
    """
    latched = SolarThermalCollector(dT_stc_on=60.0)
    df = loop(latched).analyze_dynamic(120, 60, 40.0, [], [20.0, 20.0], I_DN_schedule=[800.0, 400.0])
    tank = df["T_tank_w_start [°C]"].iloc[1]
    assert df["stc_active [-]"].all()
    assert df["T_stc_stag [°C]"].iloc[1] - tank < latched.dT_stc_on
    assert df["T_stc_w_out [°C]"].iloc[1] - tank >= latched.dT_stc_off
    stopped = steps(loop(SolarThermalCollector(dT_stc_on=60.0)), 1, T_init=tank, I_DN=400.0).iloc[0]
    assert not stopped["stc_active [-]"]
    assert steps(loop(SolarThermalCollector()), 1, T_init=tank, I_DN=400.0)["stc_active [-]"].iloc[0]


def test_the_pump_stops_when_its_outlet_falls_below_dT_stc_off():
    """At 300 W/m² the running outlet would be less than dT_stc_off = 2 K above a 40 °C tank: the pump stops."""
    df = loop(SolarThermalCollector()).analyze_dynamic(120, 60, 40.0, [], [20.0, 20.0], I_DN_schedule=[800.0, 300.0])
    assert df["stc_active [-]"].tolist() == [True, False]
    lowered = SolarThermalCollector(dT_stc_off=0.5)
    df = loop(lowered).analyze_dynamic(120, 60, 40.0, [], [20.0, 20.0], I_DN_schedule=[800.0, 300.0])
    assert df["stc_active [-]"].tolist() == [True, True]


# ------------------------------------------------------------ storage limit


def test_storage_limit_holds_the_pump_off_near_T_stc_tank_max():
    """Within 0.1 K of T_stc_tank_max the collector does not start; a higher limit lets it run."""
    r = steps(loop(SolarThermalCollector()), 1, T_init=84.95).iloc[0]
    assert r["stc_limit_hold [-]"] and not r["stc_active [-]"]
    raised = steps(loop(SolarThermalCollector(T_stc_tank_max=95.0)), 1, T_init=84.95).iloc[0]
    assert not raised["stc_limit_hold [-]"] and raised["stc_active [-]"]


def test_storage_limit_stops_the_tank_at_the_limit_within_the_step():
    """A running loop that heats the tank to T_stc_tank_max stops there (TMHP's in-step ramp)."""
    collector = SolarThermalCollector(A_stc=8.0, T_stc_tank_max=70.0)
    df = steps(loop(collector, UA_tank=0.0), 24, dt=600, T_init=60.0)
    assert df["stc_active [-]"].iloc[0]
    assert df["T_tank_w [°C]"].max() <= 70.0 + 0.05 + 1e-9
    assert df["stc_limit_hold [-]"].any()
    assert_closed(df, loop(collector, UA_tank=0.0))


def test_storage_limit_restarts_only_two_kelvin_below_it():
    """After the limit is reached the pump stays off until the tank has cooled 2 K below it."""
    collector = SolarThermalCollector(T_stc_tank_max=70.0)
    model = loop(collector, UA_tank=30.0)
    df = steps(model, 40, dt=600, T_init=69.95)
    hold = df["stc_limit_hold [-]"].to_numpy()
    start = df["T_tank_w_start [°C]"].to_numpy()
    assert hold[0]
    # While held the start temperature is above 70 - 2 K; the first release is below it.
    released = np.flatnonzero(~hold)
    assert released.size, "the tank never cooled 2 K below the limit"
    first = released[0]
    assert (start[:first] >= 70.0 - 2.0 - 1e-9).all()
    assert start[first] < 70.0 - 2.0


# -------------------------------------------------------- boiling protection


def test_a_lower_boiling_limit_stops_the_loop():
    """T_stc_boil below the running outlet keeps the pump off; the default lets it run."""
    r = steps(loop(SolarThermalCollector()), 1, T_init=60.0).iloc[0]
    assert r["stc_active [-]"] and not r["stc_boil_protected [-]"]
    outlet = r["T_stc_pump_w_out [°C]"]
    lowered = SolarThermalCollector(T_stc_boil=outlet - 1.0, T_stc_tank_max=min(85.0, outlet - 1.5))
    held = steps(loop(lowered), 1, T_init=60.0).iloc[0]
    assert held["stc_boil_protected [-]"] and not held["stc_active [-]"]


# --------------------------------------------------------- freeze protection


def test_freeze_protection_drains_the_preheat_collector():
    """In frost the idle collector sits below T_stc_freeze: no flow, the mains enters the tank cold."""
    kw = BASE | {"T_sup_w_C": 1.0, "T_tank_w_in_C": 1.0}
    r = steps(
        EB_STC_preheat(stc=SolarThermalCollector(preheat_start_hour=0.0), **kw),
        1,
        T_init=50.0,
        T0=-5.0,
        I_DN=60.0,
        draws=[("00:00", "24:00", 0.5)],
    ).iloc[0]
    stag = r["T_stc_stag [°C]"]
    assert stag > 4.0 and r["stc_active [-]"] and not r["stc_freeze_protected [-]"]
    # A freeze limit above the stagnation temperature drains the collector.
    raised = SolarThermalCollector(preheat_start_hour=0.0, T_stc_freeze=stag + 1.0)
    held = steps(
        EB_STC_preheat(stc=raised, **kw), 1, T_init=50.0, T0=-5.0, I_DN=60.0, draws=[("00:00", "24:00", 0.5)]
    ).iloc[0]
    assert held["stc_freeze_protected [-]"] and not held["stc_active [-]"]
    assert held["T_tank_w_in [°C]"] == 1.0 and held["E_stc_pump [W]"] == 0.0


def test_freeze_protection_is_off_without_a_limit():
    kw = BASE | {"T_sup_w_C": 1.0, "T_tank_w_in_C": 1.0}
    collector = SolarThermalCollector(preheat_start_hour=0.0, T_stc_freeze=None)
    r = steps(
        EB_STC_preheat(stc=collector, **kw),
        1,
        T_init=50.0,
        T0=-15.0,
        I_DN=0.0,
        I_dH_schedule=[5.0],
        draws=[("00:00", "24:00", 0.5)],
    ).iloc[0]
    assert not r["stc_freeze_protected [-]"]
    default = steps(
        EB_STC_preheat(stc=SolarThermalCollector(preheat_start_hour=0.0), **kw),
        1,
        T_init=50.0,
        T0=-15.0,
        I_DN=0.0,
        I_dH_schedule=[5.0],
        draws=[("00:00", "24:00", 0.5)],
    ).iloc[0]
    assert default["stc_freeze_protected [-]"]


# ------------------------------------------------------ stagnation lock-out


def lockout_run(collector: SolarThermalCollector) -> pd.DataFrame:
    """Window closed for the first hour (the collector stagnates in strong sun), open for the second."""
    model = ElectricBoiler(
        subsystems={"stc": dc.SolarCollectorTankLoop(collector, schedule=[(1.0, 24.0)])},
        **(BASE | {"heater_capacity": 0.0}),
    )
    return steps(model, 12, dt=600, T_init=40.0, T0=25.0, I_DN=900.0)


def test_a_stagnating_collector_is_locked_out_until_it_cools():
    """Held off by its closed window at a stagnation temperature above T_stc_lockout, the collector stays off
    after the window opens, while it is within 10 K of the lock-out temperature."""
    df = lockout_run(SolarThermalCollector())
    first, second = df.iloc[:6], df.iloc[6:]
    assert (first["T_stc_stag [°C]"] >= 130.0).all()
    assert first["stc_stagnation_lockout [-]"].all()
    assert (second["T_stc_stag [°C]"] >= 120.0).all()
    assert second["stc_stagnation_lockout [-]"].all() and not second["stc_active [-]"].any()


@pytest.mark.parametrize("limit", [None, 150.0])
def test_without_or_above_the_lock_out_the_loop_runs_when_the_window_opens(limit):
    df = lockout_run(SolarThermalCollector(T_stc_lockout=limit))
    assert not df["stc_stagnation_lockout [-]"].any()
    assert not df.iloc[:6]["stc_active [-]"].any()
    assert df.iloc[6:]["stc_active [-]"].all()


# ---------------------------------------------- settings the placement rejects


@pytest.mark.parametrize("field, value", [("dT_stc_on", 10.0), ("dT_stc_off", 1.0), ("T_stc_lockout", 140.0)])
def test_mains_preheat_rejects_controller_settings_it_has_no_use_for(field, value):
    """The mains-preheat collector has no loop controller: a changed differential or lock-out would be ignored."""
    with pytest.raises(ValueError, match=rf"collector {field} = .* has no effect in the mains-preheat placement"):
        EB_STC_preheat(stc=SolarThermalCollector(**{field: value}), **BASE)
    with pytest.raises(ValueError, match=field):
        GasBoilerTank(stc=SolarThermalCollector(**{field: value}), stc_mode="mains_preheat", **solar_clock(NOON))


# ------------------------------------------------------------ several days


def test_three_summer_days_close_every_balance_while_the_protections_act():
    """A large collector on a small tank with little draw reaches the storage limit and stagnates; every row
    closes its tank, collector and exergy balances."""
    n, dt = 3 * 48, 1800
    irr = daylight(n, dt, peak=850.0)
    collector = SolarThermalCollector(A_stc=6.0)
    model = EB_STC_tank(stc=collector, **(DAY | {"heater_capacity": 0.0, "UA_tank": 1.0}))
    df = model.analyze_dynamic(
        n * dt, dt, 45.0, [("07:00", "07:30", 0.5)], np.full(n, 25.0), I_DN_schedule=irr, I_dH_schedule=0.15 * irr
    )
    assert df["stc_active [-]"].any() and df["stc_limit_hold [-]"].any()
    assert df["T_tank_w [°C]"].max() <= collector.T_stc_tank_max + 0.05 + 1e-9
    np.testing.assert_allclose(collector_energy_residual(df), 0.0, atol=1e-6)
    assert_closed(df, model)
    boundary = (
        df["X_tot [W]"]
        + df["X_sol_stc [W]"]
        + df["X_tank_w_in [W]"]
        + df["X_mix_sup_w_in [W]"]
        - df["X_mix_w_out [W]"]
        - df["X_tank_loss [W]"]
        - df["Xst_tank [W]"]
        - df["X_l_stc [W]"]
    )
    np.testing.assert_allclose(df[["Xc_tank [W]", "Xc_mix [W]", "Xc_stc [W]"]].sum(axis=1), boundary, atol=1e-6)
    assert df["Xc_stc [W]"].min() >= -1e-6
    # The tank receives what the loop delivers.
    G = RHO_C * flow(df, "dV_stc [m3/s]")
    delivered = G * (df["T_stc_pump_w_out [°C]"].fillna(0.0) - df["T_stc_w_in [°C]"].fillna(0.0))
    np.testing.assert_allclose(df["Q_sub_tank [W]"], delivered, atol=1e-6)
