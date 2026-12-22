"""Shared helpers of enex_functions: collector equation (A12) and lumped tank update (A15)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from enex_analysis.enex_functions import calc_stc_performance, update_tank_temperature
from enex_analysis.solar_site import BeamBelowHorizonWarning, MissingSolarClockError, Site
from enex_analysis.tmhp.constants import c_w, rho_w
from enex_analysis.tmhp.subsystems import SolarThermalCollector

RHO_C = rho_w * c_w


# --------------------------------------------------------- A12 collector

SEOUL = Site(37.57, 126.98, 9.0)


def _flat_collector(**kw) -> SolarThermalCollector:
    """Horizontal collector without incidence losses: its plane sees exactly the diffuse-horizontal sky."""
    return SolarThermalCollector(
        A_stc=2.0, stc_tilt=0.0, b0_stc=0.0, K_d_stc=1.0, eta0_stc=0.8, a1_stc=3.5, a2_stc=0.015, **kw
    )


@pytest.mark.parametrize("T_in", [288.15, 313.15, 333.15])
def test_collector_helper_follows_the_iso_9806_mean_temperature_equation(T_in):
    """calc_stc_performance solves A[η0·G − a1·y − a2·y|y|] = ṁc(T_out − T_in) with y = (T_in + T_out)/2 − T0.

    Under 400 W/m² of diffuse sky only, the horizontal collector's plane
    receives exactly 400 W/m², so the absorbed heat is 2 m² × 0.8 × 400 W/m²
    = 640 W.  The quadratic in ``y`` is solved here on its own.
    """
    T0, G_flow, E_pump = 293.15, RHO_C * 1e-4, 50.0
    r = calc_stc_performance(
        0.0,
        400.0,
        T_in,
        T0,
        collector=_flat_collector(E_stc_pump=E_pump),
        site=SEOUL,
        start_time="2026-06-21 00:00",
        time_s=12 * 3600.0,
        dV_stc=1e-4,
    )
    A, eta0, a1, a2, S = 2.0, 0.8, 3.5, 0.015, 0.8 * 400.0
    # ṁc(T_out − T_in) = 2ṁc(y − (T_in − T0)), so A·a2·y|y| + (2ṁc + A·a1)·y − (A·S + 2ṁc·(T_in − T0)) = 0.
    c = A * S + 2.0 * G_flow * (T_in - T0)
    roots = np.roots([np.sign(c) * A * a2, 2.0 * G_flow + A * a1, -c])
    y = float(next(z.real for z in roots if abs(z.imag) < 1e-12 and z.real * c >= 0))
    T_out = 2.0 * (T0 + y) - T_in
    assert r["I_sol_stc"] == pytest.approx(400.0, rel=1e-12)
    assert r["Q_sol_stc"] == pytest.approx(A * eta0 * 400.0, rel=1e-12)
    assert r["T_stc_w_out_K"] == pytest.approx(T_out, rel=1e-12)
    assert r["T_stc_pump_w_out_K"] == pytest.approx(T_out + E_pump / G_flow, rel=1e-12)
    assert r["Q_l_stc"] == pytest.approx(A * (a1 * y + a2 * y * abs(y)), rel=1e-9)
    # Collector energy closes: absorbed = useful + loss.
    assert r["Q_sol_stc"] == pytest.approx(G_flow * (r["T_stc_w_out_K"] - T_in) + r["Q_l_stc"], rel=1e-9)


def test_collector_helper_places_the_sun_from_site_and_start_time():
    """The same beam is absorbed at noon and dropped, with a warning, at midnight; time_s moves the clock."""
    collector = SolarThermalCollector()
    kw = dict(collector=collector, site=SEOUL, start_time="2026-06-21 00:00")
    noon = calc_stc_performance(800.0, 0.0, 313.15, 293.15, time_s=12 * 3600.0, **kw)
    assert noon["I_sol_stc"] > 700.0
    with pytest.warns(BeamBelowHorizonWarning, match="below the horizon"):
        night = calc_stc_performance(800.0, 0.0, 313.15, 293.15, time_s=0.0, **kw)
    assert night["I_sol_stc"] == 0.0


@pytest.mark.parametrize("start_time", ["2026-06-21 12:00", "2026-06-21 00:00:01"])
def test_collector_helper_takes_a_start_time_only_at_local_midnight(start_time):
    """start_time has one meaning everywhere: the local standard midnight of second 0, as for the models."""
    kw = dict(collector=SolarThermalCollector(), site=SEOUL, time_s=12 * 3600.0)
    with pytest.raises(ValueError, match="start_time must be local standard midnight"):
        calc_stc_performance(800.0, 0.0, 313.15, 293.15, start_time=start_time, **kw)
    # 15:00 UTC of the day before is midnight at the site's UTC+9.
    aware = calc_stc_performance(800.0, 0.0, 313.15, 293.15, start_time="2026-06-20 15:00+00:00", **kw)
    naive = calc_stc_performance(800.0, 0.0, 313.15, 293.15, start_time="2026-06-21 00:00", **kw)
    assert aware["I_sol_stc"] == naive["I_sol_stc"] > 700.0


def test_collector_helper_needs_site_and_start_time():
    """Without a site or start time there is no sun position, and the error names the missing input."""
    with pytest.raises(MissingSolarClockError, match="site"):
        calc_stc_performance(
            800.0,
            0.0,
            313.15,
            293.15,
            collector=SolarThermalCollector(),
            site=None,
            start_time="2026-06-21 00:00",
            time_s=0.0,
        )
    with pytest.raises(MissingSolarClockError, match="start_time"):
        calc_stc_performance(
            800.0, 0.0, 313.15, 293.15, collector=SolarThermalCollector(), site=SEOUL, start_time=None, time_s=0.0
        )


# ------------------------------------------------------ A15 tank update


@pytest.mark.parametrize("dt", [60.0, 3600.0, 4 * 3600.0, 1e6])
def test_tank_update_is_exact_and_monotone_for_large_steps(dt):
    """The lumped update follows the exact constant-input solution, without oscillation."""
    C = RHO_C * 0.01
    T_new = update_tank_temperature(333.15, 0.0, 10.0, 293.15, C, dt)
    expected = 293.15 + 40.0 * math.exp(-10.0 * dt / C)
    assert T_new == pytest.approx(expected, rel=1e-12)
    assert 293.15 <= T_new <= 333.15
    assert update_tank_temperature(300.0, 100.0, 0.0, 293.15, C, dt) == pytest.approx(300.0 + 100.0 * dt / C)


# The default collector at noon in Seoul on the June solstice: inlet 313 K, ambient 293.15 K, a 600 s step.
NOON = dict(I_DN_stc=800.0, I_dH_stc=100.0, T_stc_w_in_K=313.0, time_s=43200.0, dt_s=600.0, dV_stc=4e-5)


def _noon(**over) -> dict:
    """The helper's result for :data:`NOON` with ``over`` replacing arguments; any warning is an error."""
    args = NOON | over
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result: dict = calc_stc_performance(
            args.pop("I_DN_stc"),
            args.pop("I_dH_stc"),
            args.pop("T_stc_w_in_K"),
            293.15,
            collector=SolarThermalCollector(),
            site=SEOUL,
            start_time="2026-06-21 00:00",
            **args,
        )
    return result


@pytest.mark.parametrize("cast", [np.float16, np.float32], ids=lambda t: t.__name__)
@pytest.mark.parametrize("name", list(NOON))
def test_a_numpy_scalar_argument_gives_the_result_of_its_python_float(name, cast):
    """A NumPy scalar argument is used as its exact ``float(x)``, not in its own precision.

    In float16, TMHP's day-of-year conversion of ``dt_s = 600`` overflowed
    (a noon beam dropped as below the horizon) and its balance on a float16
    inlet or flow returned a reversed or NaN heat.  The expectation is
    independent of TMHP's own balance: the absorbed heat minus the ISO 9806
    loss ``A (a1 y + a2 y|y|)``, ``y = (T_in + T_out)/2 − T0``, equals the
    heat the flow carries ``ρ c V̇ (T_out − T_in)``, and the noon plane of a
    tilted collector under an 800 W/m² beam exceeds 700 W/m².
    """
    x = cast(NOON[name])
    given = _noon(**{name: x})
    exact = _noon(**{name: float(x)})
    assert given == exact
    collector = SolarThermalCollector()
    T_in, T_out, dV = float(given["T_stc_w_in_K"]), given["T_stc_w_out_K"], float(NOON["dV_stc"])
    if name == "dV_stc":
        dV = float(x)
    y = 0.5 * (T_in + T_out) - 293.15
    loss = collector.A_stc * (collector.a1_stc * y + collector.a2_stc * y * abs(y))
    assert given["Q_sol_stc"] - loss == pytest.approx(RHO_C * dV * (T_out - T_in), rel=1e-9)
    assert given["I_sol_stc"] > 700.0


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"T_stc_w_in_K": 0.0}, "T_stc_w_in_K must"),
        ({"T_stc_w_in_K": np.timedelta64(313, "s")}, "T_stc_w_in_K must be a real number"),
        ({"I_DN_stc": -1.0}, r"I_DN_stc must be >= 0 W/m2"),
        ({"I_dH_stc": float("nan")}, "I_dH_stc must be finite"),
        ({"I_dH_stc": "100"}, "I_dH_stc must be a real number"),
        ({"time_s": float("inf")}, "time_s must be finite"),
        ({"dt_s": 0.0}, "dt_s must be finite and positive"),
        ({"dt_s": np.float16(-600)}, "dt_s must be finite and positive"),
        ({"dt_s": 10**400}, "dt_s must be a real number within the float range"),
        ({"dV_stc": 0.0}, "dV_stc must be positive and finite"),
        ({"dV_stc": float("nan")}, "dV_stc must be finite"),
    ],
    ids=lambda v: str(v) if isinstance(v, dict) else None,
)
def test_an_invalid_scalar_argument_is_a_named_value_error(over, match):
    """Each scalar argument is checked as the models check the same quantity, and the message names it."""
    with pytest.raises(ValueError, match=match):
        _noon(**over)


def test_the_optional_step_width_and_flow_may_be_none():
    """``dt_s = None`` takes the sun at ``time_s``; ``dV_stc = None`` the collector's loop flow."""
    instant = _noon(dt_s=None, dV_stc=None)
    assert instant["T_stc_w_out_K"] > 313.0
