"""Shared helpers of enex_functions: collector equation (A12) and lumped tank update (A15)."""

from __future__ import annotations

import math

import pytest

from enex_analysis.enex_functions import calc_stc_performance, update_tank_temperature
from enex_analysis.tmhp.constants import c_w, rho_w
from enex_analysis.tmhp.subsystems import SolarThermalCollector

RHO_C = rho_w * c_w


# --------------------------------------------------------- A12 collector


@pytest.mark.parametrize("T_in", [288.15, 313.15, 333.15])
def test_local_collector_helper_matches_documented_equation(T_in):
    """calc_stc_performance follows the documented exponential outlet equation."""
    args = dict(
        A_stc_pipe=2.0, alpha_stc=0.95, h_o_stc=15.0, h_r_stc=2.0, k_ins_stc=0.03, x_air_stc=0.01, x_ins_stc=0.05
    )
    r = calc_stc_performance(800.0, 100.0, T_in, 293.15, **args, dV_stc=1e-4, E_pump=50.0)
    G = RHO_C * 1e-4
    AU = 2.0 * SolarThermalCollector().calc_overall_heat_transfer_coeff()
    xi = math.exp(-AU / G)
    q_sol = 900.0 * 2.0 * 0.95
    expected = xi * T_in + (1 - xi) * 293.15 + (1 - xi) * q_sol / AU
    assert r["T_stc_w_out_K"] == pytest.approx(expected, rel=1e-12)
    assert r["T_stc_w_final_K"] == pytest.approx(expected + 50.0 / G, rel=1e-12)
    assert r["Q_sol_stc"] == pytest.approx(q_sol)
    # Collector energy closes: absorbed = useful + loss.
    assert r["Q_sol_stc"] == pytest.approx(G * (r["T_stc_w_out_K"] - T_in) + r["Q_l_stc"], rel=1e-9)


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
