"""Solar clock and collector controls: required site and start time, protections, balances.

Every scenario that evaluates a collector or a PV array needs the model's
``site`` and ``start_time``: the sun is placed from them.  The collector runs
under TMHP's controller and protections — differential latch, storage limit,
boiling protection, drain-back freeze protection and stagnation lock-out — and
each protection set by the user changes what the collector does.
"""

from __future__ import annotations

import dataclasses
import weakref
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from tank_checks import (
    MIDNIGHT,
    NOON_SUN_SITE_ARGS,
    RHO_C,
    SITE_ARGS,
    flow,
    iso9806_outlet_K,
    noon_sun_clock,
    solar_clock,
)
from test_tank_solar_pv import BASE, DAY, assert_closed, collector_energy_residual, daylight

from enex_analysis import dynamic_context as dc
from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.solar_assisted_gas_boiler import SolarAssistedGasBoiler
from enex_analysis.solar_site import BeamBelowHorizonWarning, MissingSolarClockError, Site, SolarClock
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
    [({}, "site"), ({"site": Site(37.57, 126.98, 9.0)}, "start_time"), ({"start_time": MIDNIGHT}, "site")],
    ids=["neither", "no-start", "no-site"],
)
def test_a_missing_site_or_start_time_is_a_named_error_at_construction(make, given, missing):
    """A collector without the model's site and start time stops the construction, naming what is missing."""
    with pytest.raises(MissingSolarClockError, match=rf"needs the model's site and start_time.*{missing}|{missing}"):
        make(given)


@pytest.mark.parametrize(
    "make",
    [
        lambda start: EB_STC_tank(stc=SolarThermalCollector(), **(BASE | {"site": None, "start_time": start})),
        lambda start: EB_STC_preheat(stc=SolarThermalCollector(), **(BASE | {"site": None, "start_time": start})),
        lambda start: EB_PV_ESS(pv=PhotovoltaicSystem(), **(BASE | {"site": None, "start_time": start})),
        lambda start: GasBoilerTank(stc=SolarThermalCollector(), dV_mix_w_out_max=1e-4, start_time=start),
        lambda start: SolarAssistedGasBoiler(stc=SolarThermalCollector(), dV_mix_w_out_max=1e-4, start_time=start),
        lambda start: ElectricBoiler(
            subsystems={"stc": dc.SolarCollectorTankLoop(SolarThermalCollector())}, **NO_CLOCK, start_time=start
        ),
    ],
    ids=["eb-loop", "eb-preheat", "pv", "gas-loop", "solar-gas", "subsystem"],
)
def test_a_solar_model_without_a_site_reports_the_site_or_the_aware_time_it_cannot_read(make):
    """No site: a naive midnight leaves the site to be reported missing; an aware time (its local standard time needs
    the site's offset) or a naive time that is not midnight is rejected first."""
    with pytest.raises(MissingSolarClockError, match="needs the model's site"):
        make(MIDNIGHT)
    with pytest.raises(ValueError, match="carries a time zone.*give the model site=, which a model with a collector"):
        make(pd.Timestamp("2026-06-21 00:00", tz="UTC"))
    with pytest.raises(ValueError, match="must be local standard midnight"):
        make("2026-06-21 12:00")


@pytest.mark.parametrize(
    "make",
    [
        lambda site, start: EB_STC_tank(stc=SolarThermalCollector(), **(BASE | {"site": site, "start_time": start})),
        lambda site, start: EB_PV_ESS(pv=PhotovoltaicSystem(), **(BASE | {"site": site, "start_time": start})),
        lambda site, start: GasBoilerTank(stc=SolarThermalCollector(), site=site, start_time=start),
        lambda site, start: GasBoilerTank(site=site, start_time=start),
        lambda site, start: ElectricBoiler(**NO_CLOCK, site=site, start_time=start),
    ],
    ids=["eb-loop", "pv", "gas-loop", "gas", "electric"],
)
@pytest.mark.parametrize("start", [MIDNIGHT, pd.Timestamp("2026-06-21 00:00", tz="UTC")], ids=["naive", "aware"])
def test_a_site_that_is_no_site_is_a_type_error_before_the_start_time_is_read(make, start):
    """With or without a device that needs the sun, and whatever the start time, a site of another type is rejected
    first, as a plain TypeError (not the missing-input subclass)."""
    with pytest.raises(TypeError, match="^site must be an enex_analysis.solar_site.Site, got str$") as caught:
        make("Seoul", start)
    assert type(caught.value) is TypeError


def test_a_site_reassigned_to_another_type_is_rejected_at_the_next_run():
    model = ElectricBoiler(**NO_CLOCK)
    model.site = "Seoul"
    with pytest.raises(TypeError, match="^site must be an enex_analysis.solar_site.Site, got str$"):
        model.analyze_dynamic(120, 60, 45.0, [], [20.0, 20.0])


#: A Site kept alive for the live proxy below.
KEPT_SITE = Site(*dataclasses.astuple(BASE["site"]))


class ClassRaises:
    """An object whose ``__class__`` raises when read."""

    @property  # type: ignore[misc]
    def __class__(self) -> Any:  # type: ignore[override]
        raise RuntimeError("class read")


class PretendSite:
    """An object that reports ``Site`` as its class and carries a Site's fields."""

    latitude, longitude, utc_offset_h = dataclasses.astuple(BASE["site"])

    @property  # type: ignore[misc]
    def __class__(self) -> Any:  # type: ignore[override]
        return Site


class NameRaises(type):
    """A metaclass whose classes raise when their ``__name__`` is read."""

    @property
    def __name__(cls) -> str:  # type: ignore[override]
        raise RuntimeError("name read")


class Nameless(metaclass=NameRaises):
    """An object of a class whose name raises when read."""


def expired_proxy() -> Any:
    """A :func:`weakref.proxy` to a Site that no longer exists."""
    site = Site(*dataclasses.astuple(BASE["site"]))
    proxy = weakref.proxy(site)
    del site
    return proxy


#: Objects that are no Site by their own type, and the type name the error gives for each.
NO_SITES = {
    "live-proxy": (lambda: weakref.proxy(KEPT_SITE), weakref.ProxyType.__name__),
    "expired-proxy": (expired_proxy, weakref.ProxyType.__name__),
    "class-raises": (ClassRaises, "ClassRaises"),
    "pretend-site": (PretendSite, "PretendSite"),
    "name-raises": (Nameless, "Nameless"),
}


@pytest.mark.parametrize("odd", list(NO_SITES), ids=list(NO_SITES))
@pytest.mark.parametrize("start", [MIDNIGHT, None], ids=["midnight", "no-start"])
@pytest.mark.parametrize(
    "make",
    [
        lambda site, start: EB_STC_tank(stc=SolarThermalCollector(), **(BASE | {"site": site, "start_time": start})),
        lambda site, start: GasBoilerTank(stc=SolarThermalCollector(), site=site, start_time=start),
        lambda site, start: GasBoilerTank(site=site, start_time=start),
        lambda site, start: ElectricBoiler(**NO_CLOCK, site=site, start_time=start),
    ],
    ids=["eb-loop", "gas-loop", "gas", "electric"],
)
def test_a_site_is_judged_by_its_own_type_without_running_its_code(make, start, odd):
    """A proxy (live or expired), an object whose ``__class__`` raises or claims Site, and a class whose name raises:
    each is the plain TypeError naming its own type, before the start time is read or reported missing."""
    factory, name = NO_SITES[odd]
    with pytest.raises(TypeError, match=f"^site must be an enex_analysis.solar_site.Site, got {name}$") as caught:
        make(factory(), start)
    assert type(caught.value) is TypeError


@pytest.mark.parametrize("odd", list(NO_SITES), ids=list(NO_SITES))
def test_the_clock_and_the_helper_judge_a_site_by_its_own_type_after_a_missing_input(odd):
    """``SolarClock.require`` and ``calc_stc_performance`` report a missing input first, then the site's own type."""
    from enex_analysis.enex_functions import calc_stc_performance

    factory, name = NO_SITES[odd]
    message = f"^site must be an enex_analysis.solar_site.Site, got {name}$"
    with pytest.raises(MissingSolarClockError, match="needs the model's start_time"):
        SolarClock.require(factory(), None, "test")
    with pytest.raises(TypeError, match=message) as caught:
        SolarClock.require(factory(), MIDNIGHT, "test")
    assert type(caught.value) is TypeError
    with pytest.raises(TypeError, match=message) as caught:
        calc_stc_performance(
            800.0,
            100.0,
            313.0,
            293.15,
            collector=SolarThermalCollector(),
            time_s=0.0,
            site=factory(),
            start_time=MIDNIGHT,
        )
    assert type(caught.value) is TypeError


@pytest.mark.parametrize("call", ["steady", "dynamic"])
def test_a_site_reassigned_to_a_proxy_is_rejected_at_the_next_snapshot_or_run(call):
    model = GasBoilerTank(site=KEPT_SITE)
    model.site = weakref.proxy(KEPT_SITE)
    with pytest.raises(
        TypeError, match=f"^site must be an enex_analysis.solar_site.Site, got {weakref.ProxyType.__name__}$"
    ):
        if call == "steady":
            model.analyze_steady(45.0, 20.0, 1000.0)
        else:
            model.analyze_dynamic(120, 60, 45.0, [], [20.0, 20.0])


@pytest.mark.parametrize("call", ["validate", "steady", "dynamic"])
@pytest.mark.parametrize(
    "make",
    [
        lambda: EB_STC_tank(stc=SolarThermalCollector(), **BASE),
        lambda: EB_PV_ESS(pv=PhotovoltaicSystem(), **BASE),
        lambda: GasBoilerTank(
            stc=SolarThermalCollector(), dV_mix_w_out_max=1e-4, site=BASE["site"], start_time=MIDNIGHT
        ),
        lambda: SolarAssistedGasBoiler(
            stc=SolarThermalCollector(), dV_mix_w_out_max=1e-4, site=BASE["site"], start_time=MIDNIGHT
        ),
    ],
    ids=["eb-loop", "pv", "gas-loop", "solar-gas"],
)
def test_a_cleared_site_reports_an_aware_start_time_before_the_missing_site(make, call):
    """The clock order of every check: with ``site=None`` an aware start time is the ValueError (its local time needs
    the site's offset); a naive midnight leaves the device to report the missing site."""
    model = make()
    model.site = None

    def run() -> object:
        if call == "validate":
            return model.validate_configuration()
        if call == "steady":
            return model.analyze_steady(45.0, 20.0, 1000.0)
        return model.analyze_dynamic(120, 60, 45.0, [], [20.0, 20.0])

    model.start_time = pd.Timestamp("2026-06-21 03:00", tz="UTC")
    with pytest.raises(ValueError, match="carries a time zone"):
        run()
    model.start_time = MIDNIGHT
    with pytest.raises(MissingSolarClockError, match="needs the model's site"):
        run()


class LocalSite(Site):
    """A subclass of Site, which is a Site."""


def test_a_subclass_of_site_is_a_site():
    """A Site subclass runs the frame of the Site with the same values, bit for bit."""

    def run(site: Site) -> pd.DataFrame:
        model = EB_STC_tank(stc=SolarThermalCollector(), **(BASE | {"site": site}))
        return model.analyze_dynamic(600, 600, 45.0, [], [20.0], I_DN_schedule=[800.0], I_dH_schedule=[100.0])

    pd.testing.assert_frame_equal(run(LocalSite(*dataclasses.astuple(BASE["site"]))), run(BASE["site"]))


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
    collector = SolarThermalCollector(latitude=37.57, longitude=126.98, utc_offset_h=-3.0, start_time=MIDNIGHT)
    steps(loop(collector), 2, T_init=40.0)
    default = SolarThermalCollector()
    model = loop(default)
    steps(model, 2, T_init=40.0)
    assert default.start_time is None and default.latitude == SolarThermalCollector().latitude


def test_the_noon_sun_clock_is_the_noon_sun_of_seoul():
    """The short constant-irradiance runs start at midnight of a clock 12 h behind KST (``noon_sun_clock``).

    That midnight is the instant of noon KST, so a run on it sees exactly the
    sun a KST run sees twelve hours after its own midnight.
    """
    noon_sun = steps(loop(SolarThermalCollector()), 1, dt=HOUR, T_init=40.0).iloc[0]
    midnight = EB_STC_tank(stc=SolarThermalCollector(), **(DAY | {"heater_capacity": 0.0}))
    later = midnight.analyze_dynamic(13 * HOUR, HOUR, 40.0, [], [20.0] * 13, I_DN_schedule=[0.0] * 12 + [800.0]).iloc[
        -1
    ]
    assert noon_sun["I_sol_stc [W/m2]"] > 700.0
    assert later["I_sol_stc [W/m2]"] == pytest.approx(noon_sun["I_sol_stc [W/m2]"], rel=1e-9)


MODELS_WITH_A_CLOCK = {
    "eb-loop": lambda kw: EB_STC_tank(stc=SolarThermalCollector(), **(NO_CLOCK | kw)),
    "eb-preheat": lambda kw: EB_STC_preheat(stc=SolarThermalCollector(), **(NO_CLOCK | kw)),
    "pv": lambda kw: EB_PV_ESS(pv=PhotovoltaicSystem(), **(NO_CLOCK | kw)),
    "gas-preheat": lambda kw: GasBoilerTank(stc=SolarThermalCollector(), stc_mode="mains_preheat", **kw),
    "solar-gas": lambda kw: SolarAssistedGasBoiler(stc=SolarThermalCollector(), dV_mix_w_out_max=1e-4, **kw),
}


@pytest.mark.parametrize("make", list(MODELS_WITH_A_CLOCK.values()), ids=list(MODELS_WITH_A_CLOCK))
@pytest.mark.parametrize(
    "start_time, local",
    [
        ("2026-06-21 12:00", "12:00:00"),
        ("2026-06-21 00:00:01", "00:00:01"),
        ("2026-06-21 00:00:00.5", "00:00:00.500000"),
        (pd.Timestamp("2026-06-21 00:00", tz="UTC"), "09:00:00"),
        ("2026-06-21 00:00+02:00", "07:00:00"),
    ],
    ids=["noon", "one-second", "half-second", "aware-utc", "aware-offset"],
)
def test_a_start_time_that_is_not_local_midnight_is_rejected(make, start_time, local):
    """Every schedule counts the hour of day from second 0 as local midnight, so start_time must be midnight.

    An aware start time is read in the site's standard time (UTC+9 here),
    as its day of year is: midnight UTC is 09:00 there.
    """
    with pytest.raises(ValueError, match="start_time must be local standard midnight") as raised:
        make(solar_clock() | {"start_time": start_time})
    assert f"{start_time!r}" in str(raised.value) and f"which is {local} local standard time" in str(raised.value)


def morning(model) -> pd.DataFrame:
    """Ten hourly steps from midnight, the beam given from 06:00 (after sunrise in June at both test sites)."""
    return model.analyze_dynamic(10 * HOUR, HOUR, 40.0, [], [20.0] * 10, I_DN_schedule=[0.0] * 6 + [800.0] * 4)


@pytest.mark.parametrize(
    "start_time",
    [
        MIDNIGHT,
        pd.Timestamp("2026-06-20 15:00", tz="UTC"),
        pd.Timestamp("2026-06-21 00:00", tz="Asia/Seoul"),
        "2026-06-21T00:00:00+09:00",
    ],
    ids=["naive", "aware-utc", "aware-seoul", "aware-text"],
)
def test_an_aware_start_time_at_local_midnight_is_the_naive_midnight(start_time):
    """A timezone-aware start time is converted to the site's standard time; at midnight it runs as the naive one."""
    ref = morning(EB_STC_tank(stc=SolarThermalCollector(), **(DAY | {"heater_capacity": 0.0})))
    model = EB_STC_tank(stc=SolarThermalCollector(), **(DAY | {"heater_capacity": 0.0, "start_time": start_time}))
    pd.testing.assert_frame_equal(morning(model), ref, check_exact=True)
    assert ref["I_sol_stc [W/m2]"].iloc[6:].gt(0.0).all() and ref["stc_active [-]"].iloc[8:].all()


def test_daylight_saving_time_does_not_move_local_standard_midnight():
    """00:00 summer time (UTC+2) is 23:00 standard time at UTC+1: rejected; 01:00 summer time is midnight."""
    berlin = Site(52.52, 13.40, 1.0)
    kw = NO_CLOCK | {"site": berlin, "heater_capacity": 0.0}
    with pytest.raises(ValueError, match="which is 23:00:00 local standard time"):
        EB_STC_tank(stc=SolarThermalCollector(), **kw, start_time=pd.Timestamp("2026-06-21 00:00", tz="Europe/Berlin"))
    aware = EB_STC_tank(
        stc=SolarThermalCollector(), **kw, start_time=pd.Timestamp("2026-06-21 01:00", tz="Europe/Berlin")
    )
    naive = EB_STC_tank(stc=SolarThermalCollector(), **kw, start_time="2026-06-21 00:00")
    pd.testing.assert_frame_equal(morning(aware), morning(naive), check_exact=True)


MODELS_WITHOUT_A_SOLAR_DEVICE = {
    "electric": lambda kw: ElectricBoiler(**(NO_CLOCK | kw)),
    "gas": lambda kw: GasBoilerTank(**kw),
    "solar-gas-without-collector": lambda kw: SolarAssistedGasBoiler(dV_mix_w_out_max=1e-4, **kw),
}


@pytest.mark.parametrize("make", list(MODELS_WITHOUT_A_SOLAR_DEVICE.values()), ids=list(MODELS_WITHOUT_A_SOLAR_DEVICE))
@pytest.mark.parametrize(
    "clock, local",
    [
        ({"start_time": "2026-06-21 12:00"}, "12:00:00"),
        ({"site": Site(*SITE_ARGS), "start_time": "2026-06-21 00:00:01"}, "00:00:01"),
        ({"site": Site(*SITE_ARGS), "start_time": pd.Timestamp("2026-06-21 00:00", tz="UTC")}, "09:00:00"),
    ],
    ids=["naive-without-site", "naive-with-site", "aware-with-site"],
)
def test_a_model_without_a_solar_device_checks_a_given_start_time_too(make, clock, local):
    """start_time has one meaning in every model: one given to a model that needs no sun must still be midnight."""
    with pytest.raises(ValueError, match="start_time must be local standard midnight") as raised:
        make(clock)
    assert f"which is {local} local standard time" in str(raised.value)


@pytest.mark.parametrize("make", list(MODELS_WITHOUT_A_SOLAR_DEVICE.values()), ids=list(MODELS_WITHOUT_A_SOLAR_DEVICE))
def test_a_model_without_a_solar_device_accepts_midnight_or_no_start_time(make):
    make({})
    make({"start_time": MIDNIGHT})
    make({"site": Site(*SITE_ARGS), "start_time": pd.Timestamp("2026-06-20 15:00", tz="UTC")})


def test_an_aware_start_time_without_a_site_cannot_be_read_in_local_standard_time():
    """Without site there is no utc_offset_h to read an aware start time in: it is rejected, a naive midnight is not."""
    with pytest.raises(ValueError, match="start_time = .* carries a time zone.*give the model site="):
        ElectricBoiler(**NO_CLOCK, start_time=pd.Timestamp("2026-06-21 00:00", tz="UTC"))


def test_a_start_time_changed_after_construction_is_checked_at_the_next_run_without_a_collector():
    model = ElectricBoiler(**NO_CLOCK)
    model.analyze_dynamic(HOUR, HOUR, 40.0, [], [20.0])
    model.start_time = "2026-06-21 06:00"
    with pytest.raises(ValueError, match="start_time must be local standard midnight"):
        model.analyze_dynamic(HOUR, HOUR, 40.0, [], [20.0])


def test_a_start_time_changed_after_construction_is_checked_at_the_next_run():
    model = loop(SolarThermalCollector())
    steps(model, 1, T_init=40.0)
    model.start_time = "2026-06-21 06:00"
    with pytest.raises(ValueError, match="start_time must be local standard midnight"):
        steps(model, 1, T_init=40.0)


def test_a_device_start_time_that_is_not_midnight_is_rejected():
    with pytest.raises(ValueError, match="collector start_time must be local standard midnight"):
        loop(SolarThermalCollector(start_time="2026-06-21 12:00"))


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


@pytest.mark.parametrize(
    "field, value",
    [("dT_stc_on", 10.0), ("dT_stc_off", 1.0), ("T_stc_lockout", 140.0), ("E_stc_pump", 80.0), ("dV_stc_w", 1e-4)],
)
def test_mains_preheat_rejects_settings_it_has_no_use_for(field, value):
    """The mains-preheat collector carries the makeup, driven by the mains, with no pump and no loop controller:
    a changed differential, lock-out, pump power or loop flow would be ignored."""
    with pytest.raises(ValueError, match=rf"collector {field} = .* has no effect in the mains-preheat placement"):
        EB_STC_preheat(stc=SolarThermalCollector(**{field: value}), **BASE)
    with pytest.raises(ValueError, match=field):
        GasBoilerTank(stc=SolarThermalCollector(**{field: value}), stc_mode="mains_preheat", **noon_sun_clock())


# ------------------------------------------------ mains preheat hydraulics


def preheat_adapter(**kw) -> tuple[dc.SolarCollectorMainsPreheat, dc.StepContext, float]:
    """A mains-preheat collector on the noon-sun clock, a one-minute piece of 800 W/m² beam, and its absorbed
    irradiance S [W/m²] (TMHP's transposition; the outlet is then the closed form of the balance)."""
    adapter = dc.SolarCollectorMainsPreheat(SolarThermalCollector(preheat_start_hour=0.0, **kw))
    adapter.bind_clock(SolarClock.require(Site(*NOON_SUN_SITE_ARGS), MIDNIGHT, "test"))
    ctx = dc.StepContext(
        n=0,
        current_time_s=0.0,
        current_hour=0.0,
        hour_of_day=0.0,
        T0=20.0,
        T0_K=293.15,
        activation_flags={},
        T_tank_w_K=318.15,
        tank_level=1.0,
        dV_mix_w_out=1e-4,
        I_DN=800.0,
        I_dH=0.0,
        T_sup_w_K=288.15,
        dt_s=60.0,
    )
    placed = adapter.placed
    S = float(placed.absorbed_irradiance(placed.plane_irradiance(800.0, 0.0, 0.0, 60.0)))
    return adapter, ctx, S


def flow_for_outlet(stc: SolarThermalCollector, S: float, T_out_C: float) -> float:
    """Makeup flow [m³/s] at which the closed-form outlet from 15 °C mains and 20 °C air is ``T_out_C``."""
    root: float = brentq(
        lambda dV: iso9806_outlet_K(stc, S, 288.15, 293.15, dV) - (T_out_C + 273.15), 1e-8, 1e-2, xtol=1e-18, rtol=1e-14
    )
    return root


def start(dV_start: float | None) -> dc.ControlState:
    return dc.ControlState(is_on=False, Q_heat_source=0.0, dV_tank_w_in_ctrl=None, dV_tank_w_in_start=dV_start)


def test_the_preheat_collector_starts_from_the_makeup_flow_of_the_start_of_step_tank():
    """The collector is put in line when, at the makeup flow the start-of-step tank implies, its outlet lies
    below T_stc_tank_max (TMHP's ``_feed_flow`` probe); the service request itself does not decide."""
    adapter, ctx, S = preheat_adapter()
    f85 = flow_for_outlet(adapter.collector, S, 85.0)
    on = adapter.step(ctx, start(1.01 * f85), 60.0, 288.15)
    assert on["stc_active"] and not on["limit_hold"] and callable(on["T_tank_w_in_override_K"])
    held = adapter.step(ctx, start(0.99 * f85), 60.0, 288.15)
    assert not held["stc_active"] and held["limit_hold"] and held["T_tank_w_in_override_K"] is None
    idle = adapter.step(ctx, start(0.0), 60.0, 288.15)
    assert not idle["stc_active"] and not idle["limit_hold"] and idle["T_tank_w_in_override_K"] is None
    for state in (on, held, idle):
        assert state["E_subsystem"] == 0.0 and state["Q_contribution"] == 0.0
    with pytest.raises(ValueError, match="dV_tank_w_in_start"):
        adapter.step(ctx, start(None), 60.0, 288.15)


@pytest.mark.parametrize(
    "T_out, share", [(70.0, 1.0), (85.0, 1.0), (85.01, 0.8), (85.02, 0.6), (85.05, 0.0), (90.0, 0.0)]
)
def test_the_in_line_share_ramps_the_feed_to_the_mains_above_the_storage_limit(T_out, share):
    """At every candidate makeup flow the feed is ``T_mains + s (T_out − T_mains)``, ``s`` falling from 1 to 0
    over 0.05 K above T_stc_tank_max (TMHP's ``_preheat``); ``T_out`` is the closed form at that flow."""
    adapter, ctx, S = preheat_adapter()
    state = adapter.step(ctx, start(1e-4), 60.0, 288.15)
    dV = flow_for_outlet(adapter.collector, S, T_out)
    feed = state["T_tank_w_in_override_K"](330.0, dV)
    assert feed - 273.15 == pytest.approx(15.0 + share * (T_out - 15.0), abs=1e-7)
    assert state["T_tank_w_in_override_K"](330.0, 0.0) == 288.15


def test_a_makeup_that_falls_within_the_step_bypasses_the_collector_for_part_of_it():
    """A strong heater warms the tank within the hour, so the valve draws less makeup than at the start: the
    collector, in line at the start-of-step flow, passes the storage limit at the solved flow and is bypassed
    for the rest of the step.  ``stc_duty`` is that in-line share; the feed, flow and heat follow from it."""
    stc = SolarThermalCollector(preheat_start_hour=0.0)
    model = EB_STC_preheat(stc=stc, **(BASE | {"heater_capacity": 6000.0}))
    r = model.analyze_dynamic(
        HOUR, HOUR, 45.0, [("00:00", "24:00", 0.05695)], [20.0], I_DN_schedule=[800.0], T_sup_w_schedule=[15.0]
    ).iloc[0]
    s = r["stc_duty [-]"]
    assert 0.0 < s < 1.0 and r["stc_active [-]"] and r["stc_limit_hold [-]"]
    T_out = r["T_stc_w_out [°C]"]
    assert s == pytest.approx(1.0 - (T_out - stc.T_stc_tank_max) / 0.05, abs=1e-9)
    dV_in = r["dV_tank_w_in [m3/s]"]
    assert T_out == pytest.approx(
        iso9806_outlet_K(stc, r["Q_sol_stc [W]"] / (s * stc.A_stc), 288.15, 293.15, dV_in) - 273.15, abs=1e-9
    )
    assert r["T_tank_w_in [°C]"] == pytest.approx(15.0 + s * (T_out - 15.0), abs=1e-9)
    assert r["dV_stc [m3/s]"] == pytest.approx(s * dV_in, rel=1e-12)
    assert r["E_stc_pump [W]"] == 0.0
    df = r.to_frame().T.infer_objects()
    np.testing.assert_allclose(collector_energy_residual(df), 0.0, atol=1e-9)
    assert_closed(df, model)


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
