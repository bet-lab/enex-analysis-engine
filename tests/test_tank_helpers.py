"""Shared helpers of enex_functions: collector equation (A12) and lumped tank update (A15)."""

from __future__ import annotations

import math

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
