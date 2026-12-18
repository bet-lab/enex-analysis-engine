"""Construction, conductance and energy-balance contracts for StratifiedTankTDMA."""

import decimal
import math
import os
import subprocess
import sys
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import enex_analysis.tank_stratification_model as tank_module
from enex_analysis.tank_stratification_model import StratifiedTankTDMA, calc_node_UA_arr
from enex_analysis.tmhp.constants import c_w, k_w, rho_w

# Geometry used throughout: 1 m tall, 0.2 m inner radius, steel shell, foam insulation.
GEOMETRY = {
    "H": 1.0,
    "r0": 0.2,
    "x_shell": 0.005,
    "x_ins": 0.05,
    "k_shell": 25.0,
    "k_ins": 0.03,
    "h_w": 500.0,
    "h_o": 15.0,
    "C_d_mix": 0.1,
}
T_MAINS = 288.15
T_AMB = 293.15


def make_tank(n, **overrides):
    """Build a tank with the shared geometry and ``n`` layers."""
    params = {**GEOMETRY, **overrides}
    return StratifiedTankTDMA(N=n, **params)


def analytic_total_ua(H, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o):
    """Whole-tank UA [W/K]: side wall in parallel with two identical end discs.

    Side: inner film, two cylindrical conduction shells and outer film in series
    over the full height. Ends: inner film and shell over the inner disc area,
    insulation and outer film over the outer disc area, in series.
    """
    r1 = r0 + x_shell
    r2 = r1 + x_ins
    r_side = (
        1.0 / (h_w * 2.0 * math.pi * r0 * H)
        + math.log(r1 / r0) / (2.0 * math.pi * k_shell * H)
        + math.log(r2 / r1) / (2.0 * math.pi * k_ins * H)
        + 1.0 / (h_o * 2.0 * math.pi * r2 * H)
    )
    a_in = math.pi * r0**2
    a_out = math.pi * r2**2
    r_cap = 1.0 / (h_w * a_in) + x_shell / (k_shell * a_in) + x_ins / (k_ins * a_out) + 1.0 / (h_o * a_out)
    return 1.0 / r_side + 2.0 / r_cap, 1.0 / r_cap


def stored_power(tank, T, T_next, dt):
    """Rate of change of stored sensible heat [W] over one step."""
    return float(np.sum(tank.C * tank.V * (T_next - T)) / dt)


# ---------------------------------------------------------------------------
# C1: construction against the pinned TMHP helper and per-node UA layout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 10])
def test_total_ua_matches_independent_cylinder_and_end_caps(n):
    """Per-node UA sums to the analytic side-plus-two-caps conductance."""
    tank = make_tank(n)
    expected_total, _ = analytic_total_ua(**{k: v for k, v in GEOMETRY.items() if k != "C_d_mix"})
    assert tank.UA.shape == (n,)
    assert np.all(tank.UA > 0.0)
    np.testing.assert_allclose(tank.UA.sum(), expected_total, rtol=1e-12)


def test_end_caps_are_added_once_to_end_nodes():
    """Interior nodes carry side conductance only; each end node adds one cap."""
    n = 6
    tank = make_tank(n)
    _, ua_cap = analytic_total_ua(**{k: v for k, v in GEOMETRY.items() if k != "C_d_mix"})
    side = tank.UA[1:-1]
    np.testing.assert_allclose(side, side[0], rtol=1e-14)
    np.testing.assert_allclose(tank.UA[0] - side[0], ua_cap, rtol=1e-12)
    np.testing.assert_allclose(tank.UA[-1] - side[0], ua_cap, rtol=1e-12)


@pytest.mark.parametrize("n", [0, -1, 2.5])
def test_invalid_layer_count_is_rejected(n):
    """N must be a positive integer."""
    with pytest.raises(ValueError, match="N"):
        make_tank(n)


INVALID_GEOMETRY = [
    pytest.param("H", 1 + 2j, "complex", id="complex-H"),
    pytest.param("k_shell", np.complex128(25 + 9j), "complex", id="numpy-complex-k_shell"),
    pytest.param("r0", np.complex128(0.2), "complex", id="numpy-complex-r0"),
    pytest.param("H", np.array([1.0, 1.0]), "H", id="array-H"),
    pytest.param("h_w", True, "h_w must hold real numbers", id="bool-h_w"),
    pytest.param("h_o", np.bool_(True), "h_o must hold real numbers", id="numpy-bool-h_o"),
    pytest.param("H", np.array(True), "H must hold real numbers", id="zero-dim-bool-array-H"),
    pytest.param("r0", np.array(True, dtype=object), "r0 must hold real numbers", id="zero-dim-object-bool-r0"),
    pytest.param("H", 2**60 + 1, "exactly", id="non-representable-H"),
    pytest.param("x_ins", math.nan, "x_ins", id="nan-x_ins"),
    pytest.param("H", 0.0, "H must be a positive", id="zero-H"),
    pytest.param("r0", -0.2, "r0 must be a positive", id="negative-r0"),
    pytest.param("x_shell", -0.001, "x_shell must be a non-negative", id="negative-x_shell"),
    pytest.param("x_ins", -0.001, "x_ins must be a non-negative", id="negative-x_ins"),
    pytest.param("k_shell", 0.0, "k_shell must be a positive", id="zero-k_shell"),
    pytest.param("k_ins", -0.03, "k_ins must be a positive", id="negative-k_ins"),
    pytest.param("h_w", -1e-11, "h_w must be a positive", id="negative-h_w"),
    pytest.param("h_o", 0.0, "h_o must be a positive", id="zero-h_o"),
    pytest.param("r0", 1e-200, "ua_cap = 0.0", id="radius-end-disc-conductance-underflows"),
    pytest.param("r0", 1e200, "no finite wall conductance", id="radius-area-overflows"),
]


@pytest.mark.parametrize(("name", "value", "match"), INVALID_GEOMETRY)
def test_invalid_geometry_is_rejected_by_both_entry_points(name, value, match):
    """Dimensions, conductivities and films are normalized to positive finite floats first.

    Formerly np.complex128 kept its real part with a warning, 1 + 2j leaked a
    TypeError, and r0 = 1e-200 a ZeroDivisionError.
    """
    geometry = {k: v for k, v in GEOMETRY.items() if k != "C_d_mix"}
    with pytest.raises(ValueError, match=match):
        calc_node_UA_arr(N=3, **{**geometry, name: value})
    with pytest.raises(ValueError, match=match):
        make_tank(3, **{name: value})


def test_end_node_conductance_that_overflows_is_rejected():
    """Side wall and cap are finite but their sum at a single node (side + 2 caps) is not."""
    huge = {"H": 1.0, "r0": 11.5, "x_shell": 0.0, "x_ins": 0.0, "k_shell": 1e308, "k_ins": 1e308}
    huge.update(h_w=4e305, h_o=4e305)
    assert np.isfinite(calc_node_UA_arr(N=2, **huge)).all()
    with pytest.raises(ValueError, match="UA = inf"):
        calc_node_UA_arr(N=1, **huge)
    with pytest.raises(ValueError, match="UA = inf"):
        make_tank(1, **huge)


@pytest.mark.parametrize(
    ("r0", "match"),
    [
        (1e151, "capacity = inf"),
        # (2 r0)² overflows, π r0² ≈ 1.54e308 does not: A is finite, the capacity is not.
        (7e153, r"capacity = inf J/K \(exact value about 2\.14795e\+314"),
        (8e153, r"A = inf m\^2 \(exact value about 2\.01062e\+308"),
    ],
)
def test_constructor_rejects_a_tank_whose_capacity_overflows(r0, match):
    """calc_node_UA_arr accepts these radii; the cross-section or the node heat capacity overflows."""
    geometry = {k: v for k, v in GEOMETRY.items() if k != "C_d_mix"}
    assert np.isfinite(calc_node_UA_arr(N=3, **{**geometry, "r0": r0})).all()
    with pytest.raises(ValueError, match=match):
        make_tank(3, r0=r0)


@pytest.mark.parametrize("small", [1e-10, 1e-13])
@pytest.mark.parametrize("name", ["k_shell", "k_ins", "h_w", "h_o"])
def test_small_conductivity_and_film_reach_side_wall_and_end_discs_alike(name, small):
    """A tiny conductivity or film coefficient, each on its own, enters side wall and end discs unchanged.

    The pinned TMHP side-wall helper, no longer called here, replaced values below
    1e-10 by 1e-10 on the side wall only; 1e-13 checks that no such floor remains
    for any of the four (a floor on one of them alone inflates the side UA about 1000x).
    """
    geometry = {k: v for k, v in GEOMETRY.items() if k != "C_d_mix"}
    tank = make_tank(3, **{name: small})
    expected, _ = analytic_total_ua(**{**geometry, name: small})
    np.testing.assert_allclose(tank.UA.sum(), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "convert",
    [np.float16, np.float32, np.float64, Fraction],
    ids=["float16", "float32", "float64", "Fraction"],
)
def test_low_precision_geometry_computes_in_double(convert):
    """H = np.float16(1) used to overflow the capacity in half precision; now it is 1.0 exactly."""
    reference = make_tank(3)
    tank = make_tank(3, H=convert(1), x_shell=convert(0.5) / 64)
    expected = make_tank(3, x_shell=0.5 / 64)
    np.testing.assert_array_equal(tank.UA, expected.UA)
    assert (tank.V, tank.dh, tank.A) == (expected.V, expected.dh, expected.A)
    assert type(tank.H) is float and type(tank.V) is float
    T = [320.0, 315.0, 310.0]
    np.testing.assert_array_equal(
        tank.update_tank_temp(T, 60.0, 290.0, 0.0, 293.0, 281.0),
        expected.update_tank_temp(T, 60.0, 290.0, 0.0, 293.0, 281.0),
    )
    assert reference.V == expected.V


# ---------------------------------------------------------------------------
# C2: external loop uses one time level at both ports
# ---------------------------------------------------------------------------

LOOP_CASES = [
    pytest.param(1, 5, id="top-out-bottom-return"),
    pytest.param(5, 1, id="bottom-out-top-return"),
    pytest.param(2, 4, id="interior-downward"),
    pytest.param(4, 3, id="adjacent-upward"),
]


@pytest.mark.parametrize("dV_use", [0.0, 1.5e-4], ids=["no-draw", "draw"])
@pytest.mark.parametrize(("out_node", "in_node"), LOOP_CASES)
@pytest.mark.parametrize("dt", [60.0, 300.0, 900.0])
def test_adiabatic_loop_balance_closes(out_node, in_node, dV_use, dt):
    """Stored power equals heater + Q_loop + G_use (T_in - T_top_next)."""
    tank = make_tank(5)
    tank.UA = np.zeros(5)  # adiabatic walls
    T = np.linspace(333.15, 293.15, 5)
    heater, q_loop = 1500.0, 2500.0
    T_next = tank.update_tank_temp(
        T,
        dt,
        T_MAINS,
        dV_use,
        T_AMB,
        T_AMB,
        heater_node=2,
        heater_capacity=heater,
        loop_outlet_node=out_node,
        loop_inlet_node=in_node,
        dV_loop=1.0e-4,
        Q_loop=q_loop,
    )
    advected = c_w * rho_w * dV_use * (T_MAINS - T_next[0])
    supplied = heater + q_loop + advected
    scale = max(abs(heater), abs(q_loop), abs(advected), tank.C * tank.V * np.ptp(T) / dt)
    assert abs(stored_power(tank, T, T_next, dt) - supplied) <= 1e-9 * scale


def test_closed_loop_without_heat_neither_creates_nor_destroys_energy():
    """The P19 case: 60→20 °C, 6 L/min, 300 s, no heat. Formerly ±3763.52 W."""
    tank = make_tank(5)
    tank.UA = np.zeros(5)
    T = np.linspace(333.15, 293.15, 5)
    for out_node, in_node in ((1, 5), (5, 1)):
        T_next = tank.update_tank_temp(T, 300.0, T_MAINS, 0.0, T_AMB, T_AMB, None, None, out_node, in_node, 1.0e-4, 0.0)
        assert abs(stored_power(tank, T, T_next, 300.0)) < 1e-7
        assert T.min() - 1e-9 <= T_next.min() and T_next.max() <= T.max() + 1e-9


def test_loop_balance_with_wall_losses():
    """With real UA the balance closes once the implicit wall loss is included."""
    tank = make_tank(8)
    T = np.linspace(340.0, 290.0, 8)
    dt, dV_use = 600.0, 1.0e-4
    T_next = tank.update_tank_temp(T, dt, T_MAINS, dV_use, T_AMB, T_AMB, 7, 2000.0, 1, 8, 2.0e-4, 3000.0)
    loss = float(np.sum(tank.UA * (T_next - T_AMB)))
    advected = c_w * rho_w * dV_use * (T_MAINS - T_next[0])
    residual = stored_power(tank, T, T_next, dt) - (2000.0 + 3000.0 + advected - loss)
    assert abs(residual) < 1e-7


# ---------------------------------------------------------------------------
# Contracts: no sources, draw only, single node, input validation
# ---------------------------------------------------------------------------


@settings(max_examples=40, derandomize=True, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=15),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    dt=st.floats(min_value=1.0, max_value=7200.0),
)
def test_isolated_tank_conserves_energy_and_stays_bounded(n, seed, dt):
    """Adiabatic, no flow, no heater: energy constant and no new extrema."""
    tank = make_tank(n)
    tank.UA = np.zeros(n)
    T = np.random.default_rng(seed).uniform(280.0, 360.0, size=n)
    T_next = tank.update_tank_temp(T, dt, T_MAINS, 0.0, T_AMB, T_AMB)
    assert abs(stored_power(tank, T, T_next, dt)) <= 1e-9 * tank.C * tank.V * n * 80.0 / dt
    assert T_next.min() >= T.min() - 1e-9
    assert T_next.max() <= T.max() + 1e-9


@settings(max_examples=40, derandomize=True, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=15),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    dt=st.floats(min_value=1.0, max_value=7200.0),
    dV_use=st.floats(min_value=1e-6, max_value=5e-4),
)
def test_draw_only_energy_change_equals_advected_enthalpy(n, seed, dt, dV_use):
    """Adiabatic draw: stored power equals G_use (T_in - T_top_next)."""
    tank = make_tank(n)
    tank.UA = np.zeros(n)
    T = np.random.default_rng(seed).uniform(290.0, 350.0, size=n)
    T_next = tank.update_tank_temp(T, dt, T_MAINS, dV_use, T_AMB, T_AMB)
    advected = c_w * rho_w * dV_use * (T_MAINS - T_next[0])
    scale = max(abs(advected), tank.C * tank.V * n * 60.0 / dt)
    assert abs(stored_power(tank, T, T_next, dt) - advected) <= 1e-9 * scale
    assert T_next.min() >= T_MAINS - 1e-9
    assert T_next.max() <= T.max() + 1e-9


def test_single_node_tank_matches_closed_form_implicit_step():
    """N = 1 is a well-mixed node: backward-Euler step with heater, draw and loss."""
    tank = make_tank(1)
    T = np.array([330.0])
    dt, dV_use, heater = 120.0, 5e-5, 1000.0
    G = c_w * rho_w * dV_use
    cap = tank.C * tank.V / dt
    expected = (cap * T[0] + tank.UA[0] * T_AMB + heater + G * T_MAINS) / (cap + tank.UA[0] + G)
    T_next = tank.update_tank_temp(T, dt, T_MAINS, dV_use, T_AMB, T_AMB, 1, heater)
    np.testing.assert_allclose(T_next, [expected], rtol=1e-13)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"heater_node": 6, "heater_capacity": 100.0}, "heater_node"),
        ({"heater_node": 0, "heater_capacity": 100.0}, "heater_node"),
        ({"loop_outlet_node": 2, "loop_inlet_node": 2, "dV_loop": 1e-4}, "loop"),
        ({"loop_outlet_node": 1, "loop_inlet_node": 9, "dV_loop": 1e-4}, "loop"),
        ({"loop_outlet_node": 1, "loop_inlet_node": 5, "dV_loop": -1e-4}, "dV_loop"),
        ({"Q_loop": 500.0}, "Q_loop"),
        ({"dV_loop": 1e-4}, "loop"),
    ],
)
def test_invalid_step_inputs_raise_instead_of_dropping_terms(kwargs, match):
    """Inputs that would silently lose a source or sink are rejected."""
    tank = make_tank(5)
    T = np.full(5, 320.0)
    with pytest.raises(ValueError, match=match):
        tank.update_tank_temp(T, 60.0, T_MAINS, 0.0, T_AMB, T_AMB, **kwargs)


def test_negative_draw_and_wrong_profile_length_raise():
    """Draw must be non-negative and T must have one entry per node."""
    tank = make_tank(5)
    with pytest.raises(ValueError, match="dV_use"):
        tank.update_tank_temp(np.full(5, 320.0), 60.0, T_MAINS, -1e-5, T_AMB, T_AMB)
    with pytest.raises(ValueError, match="T"):
        tank.update_tank_temp(np.full(4, 320.0), 60.0, T_MAINS, 0.0, T_AMB, T_AMB)


# ---------------------------------------------------------------------------
# Node-by-node energy balance, assembled here from the physics
# ---------------------------------------------------------------------------


def node_energy_residuals(
    tank, T, T_next, dt, T_in, dV_use, T_amb, heater_node, heater, out_node, in_node, dV_loop, Q_loop
):
    """Return each node's backward-Euler energy residual [W] and its term scale [W].

    Residual_i = C·V·(T'_i - T_i)/dt - (conduction + wall + heater + draw + loop)
    with every term written from the physical description, not from the solver:

    - conduction between neighbours with K_eff = k_eff(T_upper, T_lower)·A/dh
      evaluated on the old profile; k_eff may not fall below the molecular
      conductivity k_w, since buoyant mixing can only add to conduction;
    - wall loss UA_i (T_amb - T'_i);
    - draw: mains water enters the bottom node, every node receives the water
      of the node below it and the top node is drawn off;
    - loop: water leaves at ``out_node`` and returns at ``in_node`` with
      T'_out + Q_loop / G_loop; inside the tank each node between the two ports
      receives the stream from its neighbour on the return side.
    """
    n = T.size
    terms = np.zeros((n, 6))  # storage, conduction, wall, heater, draw, loop
    terms[:, 0] = tank.C * tank.V * (T_next - T) / dt
    for i in range(n - 1):
        k_eff = tank.effective_conductivity(T[i], T[i + 1])
        assert k_eff >= k_w, f"k_eff between nodes {i + 1} and {i + 2} is {k_eff} < k_w = {k_w}"
        flux = k_eff * tank.A / tank.dh * (T_next[i + 1] - T_next[i])  # into node i from node i+1
        terms[i, 1] += flux
        terms[i + 1, 1] -= flux
    terms[:, 2] = tank.UA * (T_amb - T_next)
    if heater_node is not None:
        terms[heater_node - 1, 3] = heater
    G_use = c_w * rho_w * dV_use
    upstream = np.r_[T_next[1:], T_in]  # node i receives water from node i + 1; the bottom from mains
    terms[:, 4] = G_use * (upstream - T_next)
    if dV_loop > 0.0:
        G = c_w * rho_w * dV_loop
        ret, out = in_node - 1, out_node - 1
        step = 1 if out > ret else -1
        terms[ret, 5] += G * (T_next[out] + Q_loop / G - T_next[ret])
        for k in range(ret + step, out + step, step):
            terms[k, 5] += G * (T_next[k - step] - T_next[k])
    residual = terms[:, 0] - terms[:, 1:].sum(axis=1)
    scale = np.abs(terms).max(axis=1)
    return residual, scale


NODE_LOOP_CASES = [
    pytest.param(None, None, 0.0, 0.0, id="no-loop"),
    pytest.param(1, 6, 2.0e-4, 3000.0, id="top-out-bottom-return"),
    pytest.param(6, 1, 1.5e-4, -2000.0, id="bottom-out-top-return"),
    pytest.param(2, 5, 1.0e-4, 1500.0, id="interior-downward"),
    pytest.param(5, 2, 1.0e-4, 0.0, id="interior-upward-no-heat"),
    pytest.param(4, 3, 3.0e-4, 2500.0, id="adjacent-upward"),
    pytest.param(3, 4, 3.0e-4, 2500.0, id="adjacent-downward"),
]


@pytest.mark.parametrize(("out_node", "in_node", "dV_loop", "Q_loop"), NODE_LOOP_CASES)
@pytest.mark.parametrize("dV_use", [0.0, 1.2e-4], ids=["no-draw", "draw"])
@pytest.mark.parametrize("dt", [30.0, 600.0])
def test_every_node_balance_closes(out_node, in_node, dV_loop, Q_loop, dV_use, dt):
    """Each node, not only the sum, satisfies its own backward-Euler energy balance.

    The profile has stable and unstable pairs so k_eff covers both branches;
    wall losses, heater, draw and loop all act in the same step.
    """
    tank = make_tank(6)
    T = np.array([335.0, 340.0, 320.0, 318.0, 300.0, 305.0])
    heater_node, heater = 3, 1800.0
    T_next = tank.update_tank_temp(
        T, dt, T_MAINS, dV_use, T_AMB, T_AMB, heater_node, heater, out_node, in_node, dV_loop, Q_loop
    )
    residual, scale = node_energy_residuals(
        tank, T, T_next, dt, T_MAINS, dV_use, T_AMB, heater_node, heater, out_node, in_node, dV_loop, Q_loop
    )
    assert np.all(np.abs(residual) <= 1e-9 * scale), residual


@pytest.mark.parametrize(
    ("T_upper", "T_lower"),
    [(330.0, 330.0), (340.0, 300.0), (300.0, 300.001), (300.0, 300.5), (300.0, 340.0)],
    ids=["equal", "stable", "unstable-conduction", "unstable-laminar", "unstable-turbulent"],
)
def test_effective_conductivity_never_drops_below_molecular(T_upper, T_lower):
    """Mixing can only add to molecular conduction: k_eff >= k_w in every regime."""
    tank = make_tank(10)
    k_eff = tank.effective_conductivity(T_upper, T_lower)
    assert k_eff >= k_w
    if T_lower - T_upper > 1.0:
        assert k_eff > 2.0 * k_w  # buoyancy-driven convection dominates


# ---------------------------------------------------------------------------
# Inputs that would otherwise be dropped, truncated or turned into NaN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param({"heater_capacity": 1500.0}, "heater_node", id="capacity-without-node"),
        pytest.param({"heater_node": 5.9, "heater_capacity": 1500.0}, "heater_node", id="fractional-heater-node"),
        pytest.param({"heater_node": True, "heater_capacity": 1500.0}, "heater_node", id="bool-heater-node"),
        pytest.param({"heater_node": "3", "heater_capacity": 1500.0}, "heater_node", id="string-heater-node"),
        pytest.param(
            {"loop_outlet_node": 1.5, "loop_inlet_node": 5, "dV_loop": 1e-4}, "loop_outlet_node", id="fractional-outlet"
        ),
        pytest.param(
            {"loop_outlet_node": 1, "loop_inlet_node": 4.2, "dV_loop": 1e-4}, "loop_inlet_node", id="fractional-inlet"
        ),
        pytest.param({"loop_outlet_node": 1, "loop_inlet_node": 5, "dV_loop": np.nan}, "dV_loop", id="nan-loop-flow"),
        pytest.param({"loop_outlet_node": 1, "loop_inlet_node": 5, "dV_loop": np.inf}, "dV_loop", id="inf-loop-flow"),
        pytest.param(
            {"loop_outlet_node": 1, "loop_inlet_node": 5, "dV_loop": 1e-4, "Q_loop": np.nan}, "Q_loop", id="nan-Q_loop"
        ),
        pytest.param({"heater_node": 2, "heater_capacity": np.nan}, "heater_capacity", id="nan-heater"),
        pytest.param({"heater_node": 2, "heater_capacity": np.inf}, "heater_capacity", id="inf-heater"),
    ],
)
def test_ambiguous_or_non_finite_step_inputs_raise(kwargs, match):
    """A heater without a node, fractional node numbers and NaN flows are rejected."""
    tank = make_tank(5)
    with pytest.raises(ValueError, match=match):
        tank.update_tank_temp(np.full(5, 320.0), 60.0, T_MAINS, 0.0, T_AMB, T_AMB, **kwargs)


@pytest.mark.parametrize(
    ("position", "value", "match"),
    [
        (1, np.nan, "dt"),
        (1, np.inf, "dt"),
        (2, np.nan, "T_in"),
        (3, np.nan, "dV_use"),
        (3, np.inf, "dV_use"),
        (4, np.nan, "T_amb"),
        (4, -np.inf, "T_amb"),
    ],
)
def test_non_finite_scalar_arguments_raise(position, value, match):
    """dt, T_in, dV_use and T_amb must be finite numbers."""
    tank = make_tank(5)
    args = [np.full(5, 320.0), 60.0, T_MAINS, 0.0, T_AMB, T_AMB]
    args[position] = value
    with pytest.raises(ValueError, match=match):
        tank.update_tank_temp(*args)


def test_non_finite_profile_raises():
    """A NaN in the temperature profile is rejected before it spreads through the solve."""
    tank = make_tank(5)
    T = np.full(5, 320.0)
    T[2] = np.nan
    with pytest.raises(ValueError, match="T must"):
        tank.update_tank_temp(T, 60.0, T_MAINS, 0.0, T_AMB, T_AMB)


@pytest.mark.parametrize(
    "node",
    [5, 5.0, np.int64(5), np.float64(5.0)],
    ids=["int", "float", "np-int", "np-float"],
)
def test_integer_valued_node_numbers_are_accepted(node):
    """Python and NumPy integers and integer-valued floats select the same node."""
    tank = make_tank(5)
    T = np.full(5, 320.0)
    reference = tank.update_tank_temp(T, 60.0, T_MAINS, 0.0, T_AMB, T_AMB, 5, 1500.0, 1, 5, 1e-4, 500.0)
    actual = tank.update_tank_temp(T, 60.0, T_MAINS, 0.0, T_AMB, T_AMB, node, 1500.0, 1, node, 1e-4, 500.0)
    np.testing.assert_array_equal(actual, reference)


def test_zero_heater_capacity_without_node_is_allowed():
    """0 W (or None) without a heater node drops nothing and stays valid."""
    tank = make_tank(5)
    T = np.full(5, 320.0)
    base = tank.update_tank_temp(T, 60.0, T_MAINS, 0.0, T_AMB, T_AMB)
    np.testing.assert_array_equal(tank.update_tank_temp(T, 60.0, T_MAINS, 0.0, T_AMB, T_AMB, None, 0.0), base)


# ---------------------------------------------------------------------------
# Effective conductivity against hand-calculated reference values
# ---------------------------------------------------------------------------

# Hand calculation (verify-C3/keff_hand.py), independent of effective_conductivity():
#   ν = μ/ρ = 1e-3/1000, α = k/(ρ c) = 0.606/(1000·4186), dh = H/N = 1 m / 10,
#   Ra = g β |ΔT| dh³ / (ν α) = 1.4027037326732676e7 · |ΔT|  (g = 9.81, β = 2.07e-4),
#   ΔT = T_lower - T_upper; Ra_c = 1708;
#   stable (ΔT < 0):        Nu = 1 + 0.1 (Ra / Ra_c)^0.25
#   unstable or ΔT = 0:     Nu = 1 (Ra < 1e3), 0.2 Ra^0.25 (Ra < 1e7), 0.1 Ra^0.33 (Ra ≥ 1e7)
#   k_eff = k_w · Nu with k_w = 0.606 W/(m·K).
# ΔT values are exact binary fractions, so T_lower - T_upper is computed without rounding.
K_EFF_REFERENCE = [
    pytest.param(330.0, 330.0, 0.606, id="dT=0"),
    pytest.param(300.0, 300.0 + 2.0**-15, 0.606, id="unstable-conduction-Ra=428"),
    pytest.param(300.0, 300.0 + 2.0**-13, 0.7796445046367336, id="unstable-laminar-Ra=1712"),
    pytest.param(300.0, 300.5, 6.237156037093869, id="unstable-laminar-Ra=7.01e6"),
    pytest.param(300.0, 300.75, 12.58176604928976, id="unstable-turbulent-Ra=1.05e7"),
    pytest.param(300.0, 340.0, 46.735961910951836, id="unstable-turbulent-Ra=5.61e8"),
    pytest.param(300.0 + 2.0**-10, 300.0, 0.7079805046137506, id="stable-Ra=1.37e4"),
    pytest.param(340.0, 300.0, 2.0567986526400963, id="stable-Ra=5.61e8"),
]


@pytest.mark.parametrize(("T_upper", "T_lower", "expected"), K_EFF_REFERENCE)
def test_effective_conductivity_matches_hand_calculated_correlation(T_upper, T_lower, expected):
    """k_eff of every branch equals the docstring correlation evaluated by hand."""
    tank = make_tank(10)
    assert tank.dh == 0.1
    np.testing.assert_allclose(tank.effective_conductivity(T_upper, T_lower), expected, rtol=1e-12)


def test_node_balance_uses_the_reference_conductivity():
    """One step with a single unstable turbulent pair moves heat as K_eff from the hand value.

    Two adiabatic nodes, no flow: (C V/dt)(T'_0 - T_0) = K (T'_1 - T'_0) with
    K = k_eff · A / dh and k_eff from K_EFF_REFERENCE, solved here in closed form.
    """
    tank = make_tank(2, H=0.2)  # dh = 0.1 m as in the reference table
    tank.UA = np.zeros(2)
    T = np.array([300.0, 340.0])
    dt = 600.0
    cap = tank.C * tank.V / dt
    K = 46.735961910951836 * tank.A / 0.1
    # cap (T'_0 - T_0) = K (T'_1 - T'_0); cap (T'_1 - T_1) = -K (T'_1 - T'_0)
    delta = (T[1] - T[0]) / (1.0 + 2.0 * K / cap)
    mean = T.mean()
    expected = np.array([mean - delta / 2.0, mean + delta / 2.0])
    np.testing.assert_allclose(tank.update_tank_temp(T, dt, T_MAINS, 0.0, T_AMB, T_AMB), expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# Complex, NaN and unused-but-given inputs; instance state after a failed step
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "T",
    [
        pytest.param(np.full(5, 315 + 3j), id="complex-array"),
        pytest.param(np.full(5, complex(315, np.nan)), id="nan-imaginary"),
        pytest.param([315 + 3j] * 5, id="python-complex-list"),
        pytest.param(np.array([np.complex128(315 + 3j)] * 5, dtype=object), id="numpy-complex-object-array"),
        pytest.param(np.full(5, 315 + 0j), id="zero-imaginary"),
    ],
)
def test_complex_profile_is_rejected(T):
    """The imaginary part used to be dropped (with a ComplexWarning) and a normal profile returned."""
    tank = make_tank(5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="complex"):
            tank.update_tank_temp(T, 60.0, T_MAINS, 0.0, T_AMB, T_AMB)


@pytest.mark.parametrize(
    ("position", "value", "match"),
    [
        (1, np.complex128(60.0), "dt"),
        (2, 288.0 + 1j, "T_in"),
        (3, np.array(0.0 + 0j), "dV_use"),
        (4, np.complex64(293.0), "T_amb"),
        (5, np.nan, "T0"),
        (5, np.inf, "T0"),
        (5, 293.0 + 0j, "T0"),
        (1, True, "dt must hold real numbers"),
        (1, np.array(True), "dt must hold real numbers"),
        (1, np.array(True, dtype=object), "dt must hold real numbers"),
        (3, np.False_, "dV_use must hold real numbers"),
    ],
)
def test_complex_or_non_finite_scalars_are_rejected(position, value, match):
    """Every scalar, T0 included, goes through the same real-number validator (bool is not a number)."""
    tank = make_tank(5)
    args = [np.full(5, 320.0), 60.0, T_MAINS, 0.0, T_AMB, T_AMB]
    args[position] = value
    with pytest.raises(ValueError, match=match):
        tank.update_tank_temp(*args)


@pytest.mark.parametrize(
    "UA",
    [np.full(5, 1.0 + 1j), np.r_[1.0, np.nan, 1.0, 1.0, 1.0], np.r_[1.0, -1.0, 1.0, 1.0, 1.0], np.ones(4)],
    ids=["complex", "nan", "negative", "wrong-shape"],
)
def test_invalid_wall_conductance_is_rejected(UA):
    """A replaced self.UA is validated like the other array input."""
    tank = make_tank(5)
    tank.UA = UA
    with pytest.raises(ValueError, match="UA"):
        tank.update_tank_temp(np.full(5, 320.0), 60.0, T_MAINS, 0.0, T_AMB, T_AMB)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param({"loop_outlet_node": 0, "loop_inlet_node": 5}, "loop_outlet_node", id="outlet-0"),
        pytest.param({"loop_outlet_node": 1, "loop_inlet_node": 5.9}, "loop_inlet_node", id="fractional-inlet"),
        pytest.param({"loop_outlet_node": 9, "loop_inlet_node": 1}, "loop_outlet_node", id="outlet-out-of-range"),
        pytest.param({"loop_outlet_node": True}, "loop_outlet_node", id="bool-outlet"),
        pytest.param({"loop_inlet_node": "2"}, "loop_inlet_node", id="string-inlet"),
    ],
)
def test_loop_nodes_are_validated_even_without_loop_flow(kwargs, match):
    """Given node numbers are checked although dV_loop = 0 makes them unused."""
    tank = make_tank(5)
    with pytest.raises(ValueError, match=match):
        tank.update_tank_temp(np.full(5, 320.0), 60.0, T_MAINS, 0.0, T_AMB, T_AMB, **kwargs)


def test_valid_loop_nodes_without_flow_change_nothing():
    """In-range loop nodes with zero flow leave the step identical to no loop."""
    tank = make_tank(5)
    T = np.linspace(330.0, 300.0, 5)
    base = tank.update_tank_temp(T, 60.0, T_MAINS, 0.0, T_AMB, T_AMB)
    with_nodes = tank.update_tank_temp(T, 60.0, T_MAINS, 0.0, T_AMB, T_AMB, loop_outlet_node=1, loop_inlet_node=5)
    np.testing.assert_array_equal(with_nodes, base)


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        pytest.param({"loop_outlet_node": 2, "loop_inlet_node": 2, "dV_loop": 2e-4}, "distinct", id="equal-loop-nodes"),
        pytest.param(
            {"loop_outlet_node": 2, "loop_inlet_node": 7, "dV_loop": 2e-4}, "loop_inlet_node", id="inlet-out-of-range"
        ),
        pytest.param({"T0": np.nan}, "T0", id="nan-T0"),
        pytest.param({"T": np.full(5, 315 + 3j)}, "complex", id="complex-profile"),
        pytest.param({"heater_capacity": 500.0, "heater_node": None}, "heater_node", id="heater-without-node"),
        # Adiabatic, no flow, dt = 1e300: C·V/dt is lost against the conduction terms when
        # the coefficients are assembled, so the solver rejects row 0, after every input check.
        pytest.param(
            {"dt": 1e300, "dV_use": 0.0, "UA": np.zeros(5)},
            "row 0 of the matrix is not strictly diagonally dominant",
            id="solver-rejects",
        ),
    ],
)
def test_failed_step_leaves_cached_state_unchanged(bad, match):
    """G_use, G_loop, k_eff, K_eff and T0 change only when a step succeeds.

    The failing call uses another profile and another T0, so publishing either
    before the solve would show; the solver's rejection is a ValueError.
    """
    tank = make_tank(5)
    tank.update_tank_temp(np.linspace(340.0, 300.0, 5), 60.0, T_MAINS, 1e-4, T_AMB, 280.0, 1, 0.0, 1, 5, 1e-4, 0.0)
    before = {name: np.copy(getattr(tank, name)) for name in ("G_use", "G_loop", "k_eff", "K_eff", "T0")}
    args = {"T": np.linspace(300.0, 350.0, 5), "T0": 285.0, "heater_node": 1, "heater_capacity": 0.0}
    args.update({"dt": 30.0, "dV_use": 3e-4, **bad})
    if "UA" in args:
        tank.UA = args["UA"]
    with pytest.raises(ValueError, match=match) as raised:
        tank.update_tank_temp(
            args["T"],
            args["dt"],
            T_MAINS,
            args["dV_use"],
            T_AMB,
            args["T0"],
            args["heater_node"],
            args["heater_capacity"],
            args.get("loop_outlet_node"),
            args.get("loop_inlet_node"),
            args.get("dV_loop", 0.0),
            0.0,
        )
    assert raised.type is ValueError  # np.linalg.LinAlgError is a ValueError subclass
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(tank, name), value, err_msg=name)


def test_successful_step_caches_each_flow_and_the_reference_temperature():
    """G_use and G_loop are cached from their own flows, k_eff and K_eff from the old profile."""
    tank = make_tank(5)
    T = np.linspace(340.0, 300.0, 5)
    tank.update_tank_temp(T, 60.0, T_MAINS, 1e-4, T_AMB, 279.0, None, None, 1, 5, 2.5e-4, 0.0)
    assert tank.G_use == c_w * rho_w * 1e-4
    assert tank.G_loop == c_w * rho_w * 2.5e-4
    assert tank.T0 == 279.0
    expected = [tank.effective_conductivity(T[i], T[i + 1]) for i in range(4)]
    np.testing.assert_array_equal(tank.k_eff, expected)
    np.testing.assert_array_equal(tank.K_eff, np.array(expected) * tank.A / tank.dh)


@pytest.mark.parametrize(
    "node",
    [Fraction(3, 2), np.timedelta64(1, "ns"), np.timedelta64(1, "D"), np.datetime64(1, "D"), Fraction(2, 1) + 0.5],
    ids=["fraction", "timedelta-ns", "timedelta-days", "datetime", "fraction-plus-float"],
)
@pytest.mark.parametrize("which", ["heater_node", "loop_outlet_node", "loop_inlet_node"])
def test_durations_and_fractional_reals_are_not_node_numbers(node, which):
    """np.timedelta64(1, 'ns') is a NumPy integer and used to select node 1; Fraction(3, 2) raised TypeError."""
    tank = make_tank(3)
    kwargs = {"heater_node": 2, "heater_capacity": 100.0, "loop_outlet_node": 1, "loop_inlet_node": 3}
    kwargs[which] = node
    with pytest.raises(ValueError, match=which):
        tank.update_tank_temp([320.0, 315.0, 310.0], 60.0, T_MAINS, 0.0, T_AMB, T_AMB, dV_loop=1e-4, **kwargs)


def test_equal_loop_nodes_without_flow_are_only_range_checked():
    """With dV_loop = 0 the loop is absent; equal in-range node numbers change nothing."""
    tank = make_tank(3)
    T = [320.0, 315.0, 310.0]
    base = tank.update_tank_temp(T, 60.0, T_MAINS, 0.0, T_AMB, T_AMB)
    np.testing.assert_array_equal(tank.update_tank_temp(T, 60.0, T_MAINS, 0.0, T_AMB, T_AMB, None, 0.0, 2, 2), base)


@pytest.mark.parametrize("dt", [1e200, 1e300])
def test_single_node_has_no_coupling_to_lose_at_extreme_dt(dt):
    """N = 1 keeps its margin C·V/dt at any dt; adiabatic and without flow it keeps its temperature."""
    tank = make_tank(1)
    tank.UA = np.zeros(1)
    np.testing.assert_allclose(tank.update_tank_temp([345.0], dt, T_MAINS, 0.0, T_AMB, T_AMB), [345.0], rtol=1e-15)
    multi = make_tank(2)
    multi.UA = np.zeros(2)
    with pytest.raises(ValueError, match="row 0 of the matrix is not strictly diagonally dominant"):
        multi.update_tank_temp([345.0, 300.0], dt, T_MAINS, 0.0, T_AMB, T_AMB)


def test_first_failed_step_sets_no_cache():
    """A tank whose first step fails has no cached flow terms at all."""
    tank = make_tank(5)
    with pytest.raises(ValueError):
        tank.update_tank_temp(np.full(5, 320.0), 60.0, T_MAINS, 1e-4, T_AMB, T_AMB, None, None, 1, 1, 1e-4, 0.0)
    for name in ("G_use", "G_loop", "k_eff", "K_eff", "T0"):
        assert not hasattr(tank, name), name


# ---------------------------------------------------------------------------
# Fourth review: layer count types, lost wall resistances, the tall-tank
# correlation, and volumes checked against the fixture geometry
# ---------------------------------------------------------------------------

NON_INTEGER_LAYER_COUNTS = [
    pytest.param(True, id="bool"),
    pytest.param(np.True_, id="numpy-bool"),
    pytest.param(np.timedelta64(3, "ns"), id="timedelta-ns"),
    pytest.param(np.timedelta64(3, "D"), id="timedelta-days"),
    pytest.param(np.timedelta64("NaT", "ns"), id="timedelta-NaT"),
    pytest.param(np.datetime64(3, "D"), id="datetime"),
]


@pytest.mark.parametrize("n", NON_INTEGER_LAYER_COUNTS)
def test_booleans_durations_and_dates_are_not_layer_counts(n):
    """np.timedelta64(3, 'ns') is a NumPy integer and used to build three layers; 3 days leaked TypeError."""
    geometry = {k: v for k, v in GEOMETRY.items() if k != "C_d_mix"}
    with pytest.raises(ValueError, match="N must be an integer number of layers"):
        calc_node_UA_arr(N=n, **geometry)
    with pytest.raises(ValueError, match="N must be an integer number of layers"):
        make_tank(n)


def reference_node_ua(H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o):
    """(side, cap) [W/K] from exact rationals: no product, sum or radius is rounded.

    π is the float ``math.pi``; each logarithm ln(1 + x/r) is ``math.log1p`` of the
    correctly rounded ratio, so a thickness far below the radius keeps its resistance.
    """
    pi = Fraction(math.pi)
    r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o = map(Fraction, (r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o))
    r1 = r0 + x_shell
    r2 = r1 + x_ins
    dz = Fraction(H) / N

    def ln_ratio(x, r):
        q = x / r
        if q < Fraction(1, 2**60):  # float(q) may round to 0; two series terms leave an error below q^3
            return q - q * q / 2
        if q > 2**1000:  # float(q) may overflow; ln(1 + q) = ln q to far below an ulp
            return Fraction(math.log(float(x)) - math.log(float(r)))
        return Fraction(math.log1p(float(q)))

    r_side = (
        1 / (h_w * 2 * pi * r0 * dz)
        + ln_ratio(x_shell, r0) / (2 * pi * k_shell * dz)
        + ln_ratio(x_ins, r1) / (2 * pi * k_ins * dz)
        + 1 / (h_o * 2 * pi * r2 * dz)
    )
    a_in, a_out = pi * r0**2, pi * r2**2
    r_cap = 1 / (h_w * a_in) + x_shell / (k_shell * a_in) + x_ins / (k_ins * a_out) + 1 / (h_o * a_out)
    return float(1 / r_side), float(1 / r_cap)


LOST_RESISTANCE_GEOMETRIES = [
    # k_shell · π r0² overflows: the shell resistance of each end disc used to vanish (UA 1.8x).
    pytest.param(
        {"H": 1.0, "N": 3, "r0": 1e100, "x_shell": 1e100, "x_ins": 0.0, "k_shell": 1e110, "k_ins": 1.0}
        | {"h_w": 1e10, "h_o": 1e10},
        id="end-cap-product-overflows",
    ),
    # r0 + x_shell rounds back to r0: the whole side shell used to vanish (side UA 501x).
    pytest.param(
        {"H": 3.0, "N": 3, "r0": 1.0, "x_shell": 1e-16, "x_ins": 0.0, "k_shell": 1e-10, "k_ins": 1.0}
        | {"h_w": 1e9, "h_o": 1e9},
        id="thin-shell-vanishes-in-radius",
    ),
    # r0 + x_shell rounds up by one ulp: the shell resistance used to be 1.67x too large.
    pytest.param(
        {"H": 3.0, "N": 3, "r0": 1.0, "x_shell": 0.6 * 2.0**-52, "x_ins": 0.0, "k_shell": 1e-10, "k_ins": 1.0}
        | {"h_w": 1e9, "h_o": 1e9},
        id="thin-shell-rounds-up",
    ),
    # x_shell / r0 = 1e-20 < 2^-60: ln(1 + q) is q itself to far below an ulp.
    pytest.param(
        {"H": 3.0, "N": 3, "r0": 1.0, "x_shell": 1e-20, "x_ins": 0.0, "k_shell": 1e-10, "k_ins": 1.0}
        | {"h_w": 1e10, "h_o": 1e10},
        id="shell-ratio-below-2^-60",
    ),
    # x_shell / r0 = 1e302 > 2^1000: ln q is taken from the exact numerator and denominator (and dominates).
    pytest.param(
        {"H": 1.0, "N": 3, "r0": 1e-150, "x_shell": 1e152, "x_ins": 0.0, "k_shell": 1e144, "k_ins": 1.0}
        | {"h_w": 1e300, "h_o": 1e300},
        id="shell-ratio-above-2^1000",
    ),
    # x_shell / r0 = 1e309 is beyond the largest float; its logarithm (713) is not, and dominates.
    pytest.param(
        {"H": 1.0, "N": 3, "r0": 1e-153, "x_shell": 1e156, "x_ins": 0.0, "k_shell": 1e148, "k_ins": 1.0}
        | {"h_w": 1e300, "h_o": 1e300},
        id="shell-ratio-beyond-the-largest-float",
    ),
    # x_shell / r0 = 5e-424 rounds to 0 as a float; its resistance q / k_shell = 1e-100 equals the film's.
    pytest.param(
        {"H": 3.0, "N": 3, "r0": 1e100, "x_shell": 5e-324, "x_ins": 0.0, "k_shell": 5e-324, "k_ins": 1.0}
        | {"h_w": 1.0, "h_o": 1.0},
        id="shell-ratio-rounds-to-zero",
    ),
    # x_shell / r0 = 2^-41, between the two series cutoffs: ln(1 + q) differs from q by 1024 ulps of q
    # (2048 ulps of log1p(q), since q = 2^-41 is a binade boundary).
    pytest.param(
        {"H": 3.0, "N": 3, "r0": 1.0, "x_shell": 2.0**-41, "x_ins": 0.0, "k_shell": 1e-10, "k_ins": 1.0}
        | {"h_w": 1e10, "h_o": 1e10},
        id="shell-ratio-between-the-series-and-log1p",
    ),
    # The same for the insulation over the shell.
    pytest.param(
        {"H": 3.0, "N": 3, "r0": 1.0, "x_shell": 0.0, "x_ins": 1e-16, "k_shell": 1.0, "k_ins": 1e-10}
        | {"h_w": 1e9, "h_o": 1e9},
        id="thin-insulation-vanishes-in-radius",
    ),
]


@pytest.mark.parametrize("geometry", LOST_RESISTANCE_GEOMETRIES)
def test_wall_conductance_keeps_every_resistance(geometry):
    """All true resistances are normal doubles; none may be dropped by an intermediate rounding."""
    side, cap = reference_node_ua(**geometry)
    ua = calc_node_UA_arr(**geometry)
    np.testing.assert_allclose(ua[1], side, rtol=1e-14)
    np.testing.assert_allclose(ua[0], side + cap, rtol=1e-14)
    tank = StratifiedTankTDMA(**geometry, C_d_mix=0.1)
    np.testing.assert_array_equal(tank.UA, ua)


def test_thin_shell_witness_values():
    """Hand values of the review: 6.270644019e6 W/K side (not 3.14e9) and 1.39626e210 W/K per end disc."""
    thin = {"H": 3.0, "N": 3, "r0": 1.0, "x_shell": 1e-16, "x_ins": 0.0, "k_shell": 1e-10, "k_ins": 1.0}
    expected_side = 2 * math.pi / (2e-9 + math.log1p(1e-16) / 1e-10)
    np.testing.assert_allclose(calc_node_UA_arr(**thin, h_w=1e9, h_o=1e9)[1], expected_side, rtol=1e-14)
    huge = {"H": 1.0, "N": 3, "r0": 1e100, "x_shell": 1e100, "x_ins": 0.0, "k_shell": 1e110, "k_ins": 1.0}
    ua = calc_node_UA_arr(**huge, h_w=1e10, h_o=1e10)
    np.testing.assert_allclose(ua[0] - ua[1], math.pi * 1e200 / (1e-10 + 1e-10 + 0.25e-10), rtol=1e-14)


def test_ordinary_geometry_agrees_with_the_pinned_tmhp_side_wall():
    """The side wall is the TMHP formula; for ordinary dimensions both evaluations agree to rounding."""
    from enex_analysis.tmhp.heat_transfer import calc_UA_tank_arr

    g = {k: v for k, v in GEOMETRY.items() if k != "C_d_mix"}
    r1, r2, dz = g["r0"] + g["x_shell"], g["r0"] + g["x_shell"] + g["x_ins"], g["H"] / 4
    tmhp = calc_UA_tank_arr(
        [2 * g["r0"], 2 * r1], [2 * r1, 2 * r2], [dz, dz], [g["k_shell"], g["k_ins"]], g["h_w"], g["h_o"]
    )
    np.testing.assert_allclose(calc_node_UA_arr(N=4, **g)[1:3], tmhp, rtol=1e-14)


def test_subnormal_height_gives_a_correctly_rounded_conductance():
    """H = 1e-320: the side conductance is a subnormal, not 0; the constructor rejects the subnormal dh."""
    geometry = {k: v for k, v in GEOMETRY.items() if k != "C_d_mix"}
    side, cap = reference_node_ua(N=3, **{**geometry, "H": 1e-320})
    ua = calc_node_UA_arr(N=3, **{**geometry, "H": 1e-320})
    assert 0.0 < side < 2.0**-1022 and ua[1] == side and ua[0] == side + cap
    with pytest.raises(ValueError, match=r"dh = 3\.335e-321 m \(exact value about 3\.33330e-321 m\)"):
        make_tank(3, H=1e-320)


def test_uniform_tall_tank_needs_no_correlation():
    """H = 1e104, N = 2: dh³ overflows, but a uniform profile has ΔT = 0 and k_eff = k_w exactly."""
    tank = make_tank(2, H=1e104)
    assert tank.effective_conductivity(320.0, 320.0) == k_w
    T_next = tank.update_tank_temp([320.0, 320.0], 60.0, 295.0, 0.0, 320.0, 280.0)
    np.testing.assert_allclose(T_next, [320.0, 320.0], rtol=1e-15)
    np.testing.assert_array_equal(tank.k_eff, [k_w])


def test_unrepresentable_rayleigh_number_raises_value_error_naming_the_inputs():
    """Ra = g β ΔT dh³ / (ν α) ≈ 3e322 for ΔT = 10 K and dh = 5e103 m: no float holds it."""
    tank = make_tank(2, H=1e104)
    with pytest.raises(ValueError, match=r"T_upper = 320\.0.*T_lower = 330\.0.*dh = 5e\+103"):
        tank.effective_conductivity(320.0, 330.0)
    with pytest.raises(ValueError, match="Rayleigh"):
        tank.update_tank_temp([320.0, 330.0], 60.0, 295.0, 0.0, 320.0, 280.0)
    assert not hasattr(tank, "k_eff")


def test_rayleigh_number_rounding_to_infinity_is_refused_even_when_its_floating_evaluation_is_finite():
    """At T_upper = 365.9653630278274 K the floating Ra is 1.7976931348623155e308 but the exact Ra rounds to inf.

    One float lower the exact Ra is 1.7976931348623143e308 and the stable correlation applies.
    """
    tank = make_tank(2, H=1.1583537593248565e99)
    upper = 365.9653630278274
    dT = 300.0 - upper
    assert abs(tank.g * tank.beta * dT) * (tank.dh * tank.dh * tank.dh) / (tank.nu * tank.alpha) <= sys.float_info.max
    with pytest.raises(ValueError, match=r"Rayleigh.*T_upper = 365\.9653630278274"):
        tank.effective_conductivity(upper, 300.0)
    lower_upper = math.nextafter(upper, 0.0)
    ra = float(stored_rayleigh(tank, lower_upper, 300.0))
    assert ra == 1.7976931348623143e308
    k = tank.effective_conductivity(lower_upper, 300.0)
    np.testing.assert_allclose(k, k_w * (1.0 + 0.1 * (ra / 1708) ** 0.25), rtol=1e-15)


@pytest.mark.parametrize("stable", [False, True], ids=["unstable", "stable"])
def test_rayleigh_number_is_evaluated_when_only_dh_cubed_overflows(stable):
    """dh = 1e103 m: dh³ overflows, Ra ≈ 8e305 does not, for either order of the pair (Ra uses |ΔT|).

    Lower warmer: the turbulent branch. Upper warmer: the stable branch at the
    same Ra, 2.8e74 W/(m K); a signed Ra would fall back to molecular 0.606.
    """
    from enex_analysis.tmhp.constants import beta, g, mu_w

    tank = make_tank(2, H=2e103)
    upper, lower = 320.0, math.nextafter(320.0, math.inf)
    if stable:
        upper, lower = lower, upper
    nu, alpha = Fraction(mu_w) / Fraction(rho_w), Fraction(k_w) / (Fraction(rho_w) * Fraction(c_w))
    ra = Fraction(g) * Fraction(beta) * abs(Fraction(lower) - Fraction(upper)) * Fraction(tank.dh) ** 3 / (nu * alpha)
    assert float(ra) > 1e300
    expected = k_w * (1.0 + 0.1 * (float(ra) / 1708) ** 0.25) if stable else k_w * 0.1 * float(ra) ** 0.33
    np.testing.assert_allclose(tank.effective_conductivity(upper, lower), expected, rtol=1e-13)


def test_overflowing_conduction_coefficient_raises_value_error_naming_the_pair():
    """k_eff is finite, but k_eff · A / dh is not: rejected before the solver sees an infinite coefficient."""
    tank = make_tank(3, r0=1e105, x_shell=0.0, x_ins=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no NumPy overflow warning on the way
        with pytest.raises(ValueError, match="K_eff.*nodes 2 and 3") as info:
            tank.update_tank_temp([300.0, 300.0, 1e290], 60.0, 295.0, 0.0, 300.0, 280.0)
    message = str(info.value)
    k = tank.effective_conductivity(300.0, 1e290)
    assert "exceeds the largest float (its exact value too)" in message
    assert f"k_eff = {k!r} W/(m K), A = {tank.A!r} m^2, dh = {tank.dh!r} m" in message


def test_layer_volume_and_reference_conductance_follow_the_fixture_geometry():
    """V = π r0² H / N per node, N V = π r0² H in all, K = k_w π r0² / (H / N)."""
    n = 5
    tank = make_tank(n)
    area, dz = math.pi * GEOMETRY["r0"] ** 2, GEOMETRY["H"] / n
    assert math.isclose(tank.A, area, rel_tol=1e-15)
    assert math.isclose(tank.dh, dz, rel_tol=1e-15)
    assert math.isclose(tank.V, area * dz, rel_tol=1e-14)
    assert math.isclose(n * tank.V, area * GEOMETRY["H"], rel_tol=1e-14)
    assert math.isclose(tank.K, k_w * area / dz, rel_tol=1e-14)
    assert math.isclose(tank.C, c_w * rho_w, rel_tol=0.0)


def test_heater_step_stores_its_power_in_the_physical_volume():
    """Adiabatic five-layer tank, 1000 W for 60 s: ρ c π r0² (H/N) Σ ΔT / dt = 1000 W.

    The capacity is taken from the fixture, not from the tank, so a wrong layer
    volume (A · H instead of A · H / N stores 200 W) cannot cancel out.
    """
    n, dt, power = 5, 60.0, 1000.0
    tank = make_tank(n)
    tank.UA = np.zeros(n)
    T = np.full(n, 300.0)
    T_next = tank.update_tank_temp(T, dt, 300.0, 0.0, 300.0, 300.0, 1, power)
    capacity = c_w * rho_w * math.pi * GEOMETRY["r0"] ** 2 * GEOMETRY["H"] / n
    assert math.isclose(capacity * math.fsum(T_next - T) / dt, power, rel_tol=1e-9)


def test_rounded_tank_matrix_can_lose_dominance_or_fail_the_growth_check():
    """Exactly assembled the matrix is dominant; the floating one need not be (update_tank_temp docstring)."""
    tank = make_tank(2)
    tank.UA = np.zeros(2)
    with pytest.raises(ValueError, match="row 0 of the matrix is not strictly diagonally dominant"):
        tank.update_tank_temp([320.0, 320.0], 60.0, 295.0, 1e16, 290.0, 280.0)
    single = make_tank(1)
    single.UA = np.zeros(1)
    assert 1e305 < single.C * single.V / 1e-300 < sys.float_info.max
    with pytest.raises(ValueError, match="right-hand side is too large"):
        single.update_tank_temp([320.0], 1e-300, 295.0, 0.0, 290.0, 280.0)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        pytest.param({"r0": 1e-160, "h_w": 1e-10}, "ua_cap = 0.0", id="end-disc-conductance-underflows"),
        pytest.param({"H": 1e-315, "h_o": 1e-10}, "ua_side = 0.0", id="side-conductance-underflows"),
    ],
)
def test_conductance_that_rounds_to_zero_is_refused_even_if_the_node_sum_is_positive(overrides, match):
    """π r0² h_w ≈ 3e-330 and 2π r2 dz h_o ≈ 1.6e-325 round to 0 W/K; the other part stays positive."""
    geometry = {k: v for k, v in GEOMETRY.items() if k != "C_d_mix"}
    with pytest.raises(ValueError, match=match):
        calc_node_UA_arr(N=3, **{**geometry, **overrides})


# ---------------------------------------------------------------------------
# Supported domain: normal cross-section, layer height, volume and capacity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        # π r0² H ≈ 3.1e-324 m³ rounds to 5e-324; a heater step formerly stored 64 % of its power.
        pytest.param({"H": 1e-108, "r0": 1e-108}, r"V = 5e-324 m\^3 \(exact value about 3\.14159e-324", id="volume"),
        # π r0² ≈ 7.1e-324 m²; r0² alone rounded to 0 and was reported as a_in = 0.0.
        pytest.param({"r0": 1.5e-162}, r"A = 5e-324 m\^2 \(exact value about 7\.06858e-324", id="cross-section"),
        pytest.param({"H": 5e-324}, r"dh = 5e-324 m \(exact value about 4\.94066e-324", id="layer-height"),
    ],
)
def test_subnormal_derived_geometry_is_outside_the_supported_domain(overrides, match):
    """The wall conductances are exact and positive; the tank refuses a subnormal A, dh or V, giving its exact value."""
    geometry = {k: v for k, v in GEOMETRY.items() if k != "C_d_mix"}
    assert np.all(calc_node_UA_arr(N=1, **{**geometry, **overrides}) > 0.0)
    with pytest.raises(ValueError, match=match):
        make_tank(1, **overrides)


@pytest.mark.parametrize("narrow", [False, True], ids=["inexact-and-rounded-trapped", "also-prec-1-and-Emax-1"])
def test_diagnostics_do_not_depend_on_the_callers_decimal_context(narrow):
    """H = r0 = 1e-108: the same ValueError and message under a caller context that traps Inexact and Rounded.

    The exact value in the message was formatted in the caller's context, so
    a trap raised decimal.Inexact instead of the ValueError.
    """
    with pytest.raises(ValueError) as default:
        make_tank(1, H=1e-108, r0=1e-108)
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.Inexact] = ctx.traps[decimal.Rounded] = True
        if narrow:
            ctx.prec, ctx.Emax, ctx.Emin = 1, 1, -1
        with pytest.raises(ValueError) as caller:
            make_tank(1, H=1e-108, r0=1e-108)
    assert type(caller.value) is type(default.value) is ValueError
    assert str(caller.value) == str(default.value)
    assert "V = 5e-324 m^3 (exact value about 3.14159e-324 m^3)" in str(default.value)


def test_diagnostics_do_not_depend_on_the_decimal_context_at_import(tmp_path):
    """Importing the module under ROUND_CEILING must not change the rounding of the exact values it reports."""
    geometry = {**GEOMETRY, "H": 1e-108, "r0": 1e-108}
    script = (
        "import decimal; decimal.getcontext().rounding = decimal.ROUND_CEILING; "
        "from enex_analysis.tank_stratification_model import StratifiedTankTDMA as T; "
        f"g = {geometry!r}; "
        "decimal.setcontext(decimal.Context())\n"
        "try:\n    T(N=1, **g)\nexcept ValueError as e:\n    print(e)"
    )
    # The child imports the same copy of the package as this test, installed or from the source tree.
    root = str(Path(tank_module.__file__).resolve().parents[1])
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": root},
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "V = 5e-324 m^3 (exact value about 3.14159e-324 m^3)" in completed.stdout


def test_subnormal_reference_conductance_is_allowed():
    """K = k_w A / dh is not used by the balance: r0 = 1e-151, H = 1e10 gives K ≈ 1.9e-312 W/K, still a valid tank."""
    tank = make_tank(1, H=1e10, r0=1e-151)
    assert 0.0 < tank.K < 2.0**-1022 and tank.V > 2.0**-1022
    T_next = tank.update_tank_temp([300.0], 60.0, 290.0, 0.0, 290.0, 280.0)
    assert np.all(np.isfinite(T_next))


# One node, H = r0 = 1e-102 m, bare wall with films 1e-104: A, dh, V, C·V ≈ 1.3e-299 J/K and
# UA ≈ 6.3e-308 W/K are all normal floats.
STORAGE_TANK = {"H": 1e-102, "r0": 1e-102, "x_shell": 0.0, "x_ins": 0.0, "k_shell": 1.0, "k_ins": 1.0}
STORAGE_TANK |= {"h_w": 1e-104, "h_o": 1e-104}


@pytest.mark.parametrize(
    ("n", "overrides", "dt", "stored", "exact"),
    [
        # Formerly 290 K (the ambient) instead of the closed-form 310.93 K, with T = 1e18 K.
        pytest.param(1, STORAGE_TANK, 1e25, "0.0", "1.31507e-324", id="rounds-to-zero"),
        # Formerly 525.90 K instead of 499.30 K.
        pytest.param(1, STORAGE_TANK, 1e24, "1.5e-323", "1.31507e-323", id="rounds-to-subnormal"),
        # The exact value is reported below the float range, not clipped to 0.
        pytest.param(1, STORAGE_TANK, 1e120, "0.0", "1.31507e-419", id="deep-exponent"),
        # Every node is checked, not only a single one.
        pytest.param(2, STORAGE_TANK, 1e25, "0.0", "6.57535e-325", id="two-nodes-round-to-zero"),
        pytest.param(2, {}, 5e-324, "inf", "5.32347e+328", id="overflows"),
    ],
)
def test_storage_coefficient_that_is_not_a_normal_float_is_refused(n, overrides, dt, stored, exact):
    """C·V/dt must be a positive normal float, like C·V; the message names the nodes, C·V/dt, C·V and dt."""
    tank = make_tank(n, **overrides)
    capacity = tank.C * tank.V
    assert min(tank.A, tank.dh, tank.V, capacity, *tank.UA) >= sys.float_info.min
    nodes = "node 1" if n == 1 else f"nodes 1 to {n}"
    with pytest.raises(ValueError) as info:
        tank.update_tank_temp([1e18] * n, dt, 290.0, 0.0, 290.0, 290.0)
    message = str(info.value)
    assert f"storage coefficient C*V/dt of {nodes} is {stored} W/K (exact value about {exact} W/K)" in message
    assert f"C*V = {capacity!r} J/K and dt = {dt!r} s" in message
    assert "positive normal float" in message
    assert not hasattr(tank, "K_eff")  # nothing cached by the failed step


@pytest.mark.parametrize("where", ["T", "T0"])
def test_an_integer_too_long_to_display_is_refused_by_name(where):
    """10**4500 exceeds Python's int-to-str digit limit: the message still names the argument."""
    huge = 10**4500
    T, T0 = ([huge], 290.0) if where == "T" else ([300.0], huge)
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)  # CPython's default, whatever the environment set
    try:
        with pytest.raises(ValueError, match=rf"^{where} .*an integer of 14949 bits \(too long to display\)"):
            make_tank(1).update_tank_temp(T, 600.0, 290.0, 0.0, 290.0, T0)
    finally:
        sys.set_int_max_str_digits(limit)


class _LoudInt(int):
    """An ``int`` whose own ``repr`` raises."""

    def __repr__(self):
        raise RuntimeError("repr unavailable")


def test_an_int_subclass_whose_repr_fails_is_refused_by_name():
    """Beyond the digit limit the size is still reported; otherwise the type, never a leaked RuntimeError."""
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        with pytest.raises(ValueError, match=r"^T0 must be a finite real number, got an integer of 14949 bits"):
            make_tank(1).update_tank_temp([300.0], 600.0, 290.0, 0.0, 290.0, _LoudInt(10**4500))
    finally:
        sys.set_int_max_str_digits(limit)
    shown = r"a _LoudInt value that cannot be displayed \(repr raised RuntimeError\)"
    with pytest.raises(ValueError, match=rf"^x_shell must be a non-negative finite number, got {shown}$"):
        make_tank(1, x_shell=_LoudInt(-1))


def test_equal_loop_nodes_are_reported_by_their_validated_numbers():
    """The message shows the 1-based node numbers after validation, not the caller's objects."""
    with pytest.raises(ValueError, match=r"^loop nodes must be distinct; got outlet=1, inlet=1$"):
        make_tank(2).update_tank_temp(
            [340.0, 300.0], 60.0, 290.0, 0.0, 290.0, 280.0, None, None, _LoudInt(1), 1.0, 2e-4
        )


def test_a_temperature_profile_with_a_long_structured_field_title_is_refused_by_name():
    """A structured ``T`` whose field title is beyond the digit limit is refused naming ``T``."""
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        T = np.zeros(1, dtype=[((10**5000, "x"), "f8")])
        with pytest.raises(
            ValueError, match=r"^T must hold real numbers, got dtype a \w+ value that cannot be displayed"
        ):
            make_tank(1).update_tank_temp(T, 600.0, 290.0, 0.0, 290.0, 290.0)
    finally:
        sys.set_int_max_str_digits(limit)


# Each step sets all five cached fields; the refused step changes T0 and the flows.
CACHE_CASES = {
    # One node at the storage underflow: both flows 0 and no node pairs.
    "one-node-underflow": (
        STORAGE_TANK,
        ([300.0], 3600.0, 290.0, 0.0, 290.0, 280.0),
        ([300.0], 1e25, 290.0, 1e-310, 290.0, 290.0),
    ),
    # Two ordinary nodes with a draw and a loop from node 1 to node 2: every field is non-zero.
    "two-nodes-with-flows": (
        {},
        ([340.0, 300.0], 60.0, 290.0, 1e-4, 290.0, 280.0, None, None, 1, 2, 2e-4),
        # The refused profile is reversed: conductances computed from it differ from the cached ones.
        ([300.0, 340.0], 5e-324, 290.0, 0.0, 290.0, 290.0),
    ),
}


@pytest.mark.parametrize("case", CACHE_CASES)
def test_refused_step_after_a_successful_one_keeps_the_cached_state(case):
    """A step refused for its storage coefficient leaves T0, G_use, G_loop, k_eff and K_eff of the last good step."""
    overrides, good, refused = CACHE_CASES[case]
    n = len(good[0])
    tank = make_tank(n, **overrides)
    tank.update_tank_temp(*good)
    names = ("T0", "G_use", "G_loop", "k_eff", "K_eff")
    cached = {name: np.copy(getattr(tank, name)) for name in names}
    if n == 2:
        assert tank.G_use > 0.0 and tank.G_loop > 0.0
        assert np.all(tank.k_eff > 0.0) and np.all(tank.K_eff > 0.0)
    with pytest.raises(ValueError, match=r"storage coefficient C\*V/dt of node"):
        tank.update_tank_temp(*refused)
    for name in names:
        np.testing.assert_array_equal(getattr(tank, name), cached[name], err_msg=name)
    assert tank.T0 == 280.0


def test_storage_coefficient_at_the_smallest_normal_float_matches_the_one_node_closed_form():
    """At the largest dt with C·V/dt = 2⁻¹⁰²² the step solves (C·V/dt + UA) T' = C·V/dt · T + UA T_amb.

    The reference is (C π r0² H T + dt UA T_amb) / (C π r0² H + dt UA) in exact
    rationals; one representable dt later C·V/dt is subnormal and refused.
    """
    tank = make_tank(1, **STORAGE_TANK)
    capacity = tank.C * tank.V
    dt = 591023385.4776245
    assert capacity / dt == sys.float_info.min
    T, T_amb = 1e18, 290.0
    T_next = tank.update_tank_temp([T], dt, 290.0, 0.0, T_amb, 290.0)
    heat_capacity = Fraction(rho_w) * Fraction(c_w) * Fraction(math.pi) * Fraction(1e-102) ** 3
    wall = Fraction(dt) * Fraction(tank.UA[0])
    expected = (heat_capacity * Fraction(T) + wall * Fraction(T_amb)) / (heat_capacity + wall)
    assert 2.6e17 < float(expected) < 2.7e17  # storage and wall terms of the same order
    assert math.isclose(T_next[0], float(expected), rel_tol=1e-14)
    past = math.nextafter(dt, math.inf)
    assert capacity / past < sys.float_info.min
    with pytest.raises(ValueError, match=r"C\*V/dt of node 1 is 2\.225073858507201e-308 W/K"):
        tank.update_tank_temp([T], past, 290.0, 0.0, T_amb, 290.0)


def test_smallest_scale_tank_stores_its_heater_power():
    """H = r0 = 1e-102 m: V = π r0² H ≈ 3.1e-306 m³ is normal and the stored power matches the heater.

    The heat capacity ρ c π r0² H is computed here in exact rationals, not from the tank's V.
    """
    H = r0 = 1e-102
    tank = make_tank(1, H=H, r0=r0)
    tank.UA = np.zeros(1)
    dt, power = 1e-300, 10.0
    T_next = tank.update_tank_temp([300.0], dt, 300.0, 0.0, 300.0, 300.0, 1, power)
    capacity = Fraction(rho_w) * Fraction(c_w) * Fraction(math.pi) * Fraction(r0) ** 2 * Fraction(H)
    stored = capacity * (Fraction(T_next[0]) - 300) / Fraction(dt)
    assert 0.5 < T_next[0] - 300.0 < 1.0
    assert math.isclose(float(stored), power, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# effective_conductivity validates its arguments like the step's inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("T_upper", "T_lower", "match"),
    [
        pytest.param(True, 310.0, "T_upper", id="bool"),
        pytest.param(310.0, np.bool_(False), "T_lower", id="numpy-bool"),
        pytest.param(np.timedelta64(1, "ns"), 0.0, "T_upper", id="duration"),
        pytest.param(np.complex128(310 + 1j), 310.0, "T_upper", id="numpy-complex"),
        pytest.param(310.0, 300 + 0j, "T_lower", id="complex"),
        pytest.param(np.ma.masked, 310.0, "T_upper", id="masked"),
        pytest.param(np.inf, 0.0, "T_upper", id="infinite"),
        pytest.param(310.0, math.nan, "T_lower", id="nan"),
        pytest.param("310", 300.0, "T_upper", id="string"),
        pytest.param(Fraction(1, 3), 300.0, "T_upper", id="inexact-fraction"),
    ],
)
def test_effective_conductivity_validates_its_arguments(T_upper, T_lower, match):
    """The public method refuses what update_tank_temp refuses in T, naming the argument."""
    tank = make_tank(2)
    with pytest.raises(ValueError, match=match):
        tank.effective_conductivity(T_upper, T_lower)


def test_effective_conductivity_accepts_exact_real_numbers_of_any_type():
    tank = make_tank(2)
    expected = tank.effective_conductivity(310.0, 320.5)
    for upper, lower in [(310, np.float64(320.5)), (np.int32(310), Fraction(641, 2)), (np.float32(310), 320.5)]:
        assert tank.effective_conductivity(upper, lower) == expected


# ---------------------------------------------------------------------------
# The correlation at the exact Rayleigh number of the stored doubles
# ---------------------------------------------------------------------------


def stored_rayleigh(tank, T_upper, T_lower):
    """Exact Ra = g β |ΔT| dh³ / (ν α) of the stored doubles ν = μ/ρ and α = k/(ρ c), as a Fraction."""
    from enex_analysis.tmhp.constants import beta, g, mu_w

    nu, alpha = Fraction(mu_w / rho_w), Fraction(k_w / (rho_w * c_w))
    dT = abs(Fraction(T_lower) - Fraction(T_upper))
    return Fraction(g) * Fraction(beta) * dT * Fraction(tank.dh) ** 3 / (nu * alpha)


def correlation(ra, stable):
    """k_eff [W/(m K)] of the documented correlation; the regime is decided on the exact ``ra``."""
    if stable:
        return k_w * (1.0 + 0.1 * (float(ra) / 1708) ** 0.25)
    if ra < 1000:
        return k_w
    return k_w * (0.2 * float(ra) ** 0.25 if ra < 10**7 else 0.1 * float(ra) ** 0.33)


# Two-node tanks (H = 2 dh) whose Ra lies within a few ulps of a cutoff. The floating
# expression g β ΔT dh³ / (ν α) rounds each of the first four to the other side of the
# cutoff. The last two lie below the cutoff, but their exact Ra rounds to the cutoff
# itself: the regime is decided on the unrounded value.
RA_CUTOFF_WITNESSES = [
    pytest.param(0.0065821030831359414, 302.0, 1000, True, 1.0, id="just-below-1e3-conduction"),
    pytest.param(0.0031643451144572933, 318.0, 1000, False, 0.2 * 1000**0.25, id="just-above-1e3-laminar"),
    pytest.param(0.047564476539173145, 353.0, 10**7, True, 0.2 * 1e7**0.25, id="just-below-1e7-laminar"),
    pytest.param(0.08033604544784478, 311.0, 10**7, False, 0.1 * 1e7**0.33, id="just-above-1e7-turbulent"),
    pytest.param(0.0035269033669807276, 313.0, 1000, True, 1.0, id="rounds-up-to-1e3-conduction"),
    pytest.param(0.14180711215673888, 302.0, 10**7, True, 0.2 * 1e7**0.25, id="rounds-up-to-1e7-laminar"),
]


def test_fast_rayleigh_error_bound_holds_with_the_rounding_up_to_the_smallest_normal():
    """The fast-path bound of ``_effective_conductivity``, checked in exact rationals.

    An operation whose result rounds to a normal float errs by at most
    v = u/(1-u), not u: an exact result halfway below 2⁻¹⁰²² rounds up to it.
    Seven such factors multiply Ra and one divides it; both one-sided bounds
    stay below 2⁻⁴⁹, eight times inside the 2⁻⁴⁶ band.
    """
    from enex_analysis.tank_stratification_model import _RA_BAND
    from enex_analysis.tmhp.constants import beta, g

    u = Fraction(1, 2**53)
    v = u / (1 - u)
    assert v == Fraction(1, 2**53 - 1)
    assert (1 + v) ** 7 / (1 - v) - 1 < Fraction(1, 2**49)
    assert 1 - (1 - v) ** 7 / (1 + v) < Fraction(1, 2**49)
    assert Fraction(_RA_BAND) == 8 * Fraction(1, 2**49)
    # dh = 0.5, ΔT = 8.765870805230593e-305 K: |p| dh³ is exactly halfway between the largest
    # subnormal and 2⁻¹⁰²², and rounds up with relative error v.
    tank = make_tank(2, H=1.0)
    p = tank.g * tank.beta * 8.765870805230593e-305
    assert tank.g * tank.beta == g * beta and p == 1.780059086805761e-307 and tank.dh == 0.5
    exact = Fraction(p) * Fraction(tank.dh) ** 3
    tiny = Fraction(sys.float_info.min)
    assert exact == tiny - Fraction(1, 2**1075)
    assert p * (tank.dh * tank.dh * tank.dh) == sys.float_info.min
    assert (tiny - exact) / exact == v > u
    doc = StratifiedTankTDMA._effective_conductivity.__doc__
    assert "v = u / (1 - u)" in doc and "(1+v)⁷/(1-v) - 1" in doc and "1 - (1-v)⁷/(1+v)" in doc


def test_fast_path_guarantees_the_regime_and_not_the_last_bits():
    """At H = 1, N = 2, [300, 318] K the fast path selects the exact Ra's regime (turbulent).

    Its k_eff is within a few ulps of the correlation at the exact Ra rounded
    once, not necessarily equal: that is all the docstring promises there.
    """
    tank = make_tank(2)
    ra = stored_rayleigh(tank, 300.0, 318.0)
    assert ra > 10**7  # far from every band: the fast path decides
    k = tank.effective_conductivity(300.0, 318.0)
    reference = correlation(ra, stable=False)
    assert abs(k - reference) <= 4 * math.ulp(reference)
    np.testing.assert_allclose(k, k_w * 0.1 * float(ra) ** 0.33, rtol=1e-15)


@pytest.mark.parametrize(("H", "T_lower", "cutoff", "below", "nusselt"), RA_CUTOFF_WITNESSES)
def test_regime_at_a_cutoff_follows_the_exact_rayleigh_number(H, T_lower, cutoff, below, nusselt):
    """The regime is the exact Ra's; a step moves heat by the K_eff of that regime.

    Adiabatic two-node step without flow: the mean temperature stays and the
    half difference decays as cap / (cap + 2K), K = k_eff π r0² / dh, computed
    here from the fixture. A wrong regime moved the nodes by up to 3.4 K.
    """
    tank = make_tank(2, H=H)
    tank.UA = np.zeros(2)
    T = [300.0, T_lower]
    ra = stored_rayleigh(tank, *T)
    assert abs(ra / cutoff - 1) < 1e-15 and (ra < cutoff) == below
    k = correlation(ra, stable=False)
    np.testing.assert_allclose(k, k_w * nusselt, rtol=1e-14)  # the regime the exact Ra selects
    assert tank.effective_conductivity(*T) == k
    dt, dh = 60.0, H / 2
    cap = rho_w * c_w * math.pi * GEOMETRY["r0"] ** 2 * dh / dt
    K = k * math.pi * GEOMETRY["r0"] ** 2 / dh
    half = (T_lower - 300.0) / 2 * cap / (cap + 2 * K)
    mean = (300.0 + T_lower) / 2
    T_next = tank.update_tank_temp(T, dt, 300.0, 0.0, 300.0, 300.0)
    np.testing.assert_allclose(T_next, [mean - half, mean + half], rtol=1e-13)
    np.testing.assert_array_equal(tank.k_eff, [k])


@pytest.mark.parametrize(
    ("H", "T_upper", "T_lower"),
    [
        pytest.param(2e-108, 1e308, 300.0, id="dh-cubed-underflows"),
        pytest.param(2e102, 5e-324, 0.0, id="g-beta-dT-underflows"),
        pytest.param(2e-106, 1e308, 300.0, id="dh-cubed-subnormal"),
        pytest.param(2e102, 1e-320, 0.0, id="g-beta-dT-subnormal"),
    ],
)
def test_stable_pair_whose_intermediate_underflows_uses_the_exact_rayleigh_number(H, T_upper, T_lower):
    """Ra is normal, but dh³ or g β ΔT is zero (1e-324, g β · 5e-324) or subnormal (1e-318, -2e-323).

    A zero gave k_w instead of the stable correlation; a subnormal loses bits
    (k_eff 5.2e-9 and 1.1e-5 too low here).
    """
    tank = make_tank(2, H=H)
    ra = stored_rayleigh(tank, T_upper, T_lower)
    assert 1e-9 < ra < 1e7
    k = tank.effective_conductivity(T_upper, T_lower)
    assert k > k_w
    np.testing.assert_allclose(k, correlation(ra, stable=True), rtol=1e-15)


def test_conduction_coefficient_is_finite_when_only_k_times_A_overflows():
    """H = 2e90, N = 2, r0 = 2e105: k_eff A overflows, k_eff A / dh ≈ 8.13e220 W/K does not.

    The step uses the exactly evaluated quotient; the result is the closed-form
    two-node solution with that coefficient.
    """
    tank = make_tank(2, H=2e90, r0=2e105, x_shell=0.0, x_ins=0.0)
    tank.UA = np.zeros(2)
    T, dt = [300.0, 1e26], 1e80
    k = correlation(stored_rayleigh(tank, *T), stable=False)
    assert math.isinf(k * tank.A) and tank.effective_conductivity(*T) == k
    K = float(Fraction(k) * Fraction(tank.A) / Fraction(tank.dh))
    np.testing.assert_allclose(K, 8.131698213463044e220, rtol=1e-15)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        T_next = tank.update_tank_temp(T, dt, 300.0, 0.0, 300.0, 300.0)
    assert tank.K_eff[0] == K
    cap = Fraction(rho_w * c_w) * Fraction(math.pi) * Fraction(2e105) ** 2 * Fraction(1e90) / Fraction(dt)
    # (cap + K) x0 - K x1 = cap T0 and -K x0 + (cap + K) x1 = cap T1, solved exactly
    Kx = Fraction(K)
    det = (cap + Kx) ** 2 - Kx**2
    x0 = ((cap + Kx) * cap * Fraction(T[0]) + Kx * cap * Fraction(T[1])) / det
    x1 = (Kx * cap * Fraction(T[0]) + (cap + Kx) * cap * Fraction(T[1])) / det
    assert float(x0) > 1e19  # conduction moved 1.5e19 K into the top node
    np.testing.assert_allclose(T_next, [float(x0), float(x1)], rtol=0.0, atol=1e-13 * T[1])  # normwise


def solve_exactly(lower, main, upper, rhs):
    """Solve the tri-diagonal system in exact rationals (Thomas algorithm, no rounding)."""
    main, rhs = list(main), list(rhs)
    for i in range(1, len(main)):
        f = lower[i - 1] / main[i - 1]
        main[i] -= f * upper[i - 1]
        rhs[i] -= f * rhs[i - 1]
    x = [rhs[-1] / main[-1]]
    for i in range(len(main) - 2, -1, -1):
        x.insert(0, (rhs[i] - upper[i] * x[0]) / main[i])
    return x


def test_mixed_pairs_keep_their_own_conduction_coefficients_when_one_overflows():
    """H = 3e90, N = 3, r0 = 2e105, T = [300, 300, 1e26] K: only pair (2, 3) overflows k_eff A.

    Pair (1, 2) has ΔT = 0 and the floating K = k_w A / dh ≈ 7.6152e120 W/K;
    pair (2, 3) the exact quotient ≈ 8.1317e220 W/K. A two-node tank cannot
    tell the pairs apart: with the coefficients swapped the middle node stayed
    at 300 K instead of rising to 1.5459e19 K.
    """
    tank = make_tank(3, H=3e90, r0=2e105, x_shell=0.0, x_ins=0.0)
    tank.UA = np.zeros(3)
    T, dt = [300.0, 300.0, 1e26], 1e80
    k = correlation(stored_rayleigh(tank, T[1], T[2]), stable=False)
    assert math.isinf(k * tank.A) and tank.effective_conductivity(T[1], T[2]) == k
    K = [k_w * tank.A / tank.dh, float(Fraction(k) * Fraction(tank.A) / Fraction(tank.dh))]
    np.testing.assert_allclose(K, [7.6152205923e120, 8.1316982135e220], rtol=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        T_next = tank.update_tank_temp(T, dt, 300.0, 0.0, 300.0, 300.0)
    assert tank.K_eff.tolist() == K
    # (cap I + L) x = cap T with L the conduction Laplacian of K; cap from the exact geometry
    cap = Fraction(rho_w * c_w) * Fraction(math.pi) * Fraction(2e105) ** 2 * Fraction(3e90) / 3 / Fraction(dt)
    a, b = (Fraction(x) for x in K)
    x = solve_exactly([-a, -b], [cap + a, cap + a + b, cap + b], [-a, -b], [cap * Fraction(t) for t in T])
    np.testing.assert_allclose(float(x[1]), 1.5458666582e19, rtol=1e-10)
    np.testing.assert_allclose(T_next, [float(v) for v in x], rtol=1e-14)


def test_mixed_pairs_in_descending_order_keep_their_own_conduction_coefficients():
    """T = [300, 1e26, 1e26] K: now pair (1, 2) takes the exact quotient and pair (2, 3) the floating K.

    The coefficients must stay with their pairs in this order too: with the
    pairs sorted by coefficient the top node stayed at 300 K instead of rising
    to 1.5459e19 K.
    """
    tank = make_tank(3, H=3e90, r0=2e105, x_shell=0.0, x_ins=0.0)
    tank.UA = np.zeros(3)
    T, dt = [300.0, 1e26, 1e26], 1e80
    k = correlation(stored_rayleigh(tank, T[0], T[1]), stable=False)
    K = [float(Fraction(k) * Fraction(tank.A) / Fraction(tank.dh)), k_w * tank.A / tank.dh]
    np.testing.assert_allclose(K, [8.1316982135e220, 7.6152205923e120], rtol=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        T_next = tank.update_tank_temp(T, dt, 300.0, 0.0, 300.0, 300.0)
    assert tank.K_eff.tolist() == K
    cap = Fraction(rho_w * c_w) * Fraction(math.pi) * Fraction(2e105) ** 2 * Fraction(3e90) / 3 / Fraction(dt)
    a, b = (Fraction(x) for x in K)
    x = solve_exactly([-a, -b], [cap + a, cap + a + b, cap + b], [-a, -b], [cap * Fraction(t) for t in T])
    np.testing.assert_allclose(float(x[0]), 1.5458666582e19, rtol=1e-10)
    np.testing.assert_allclose(T_next, [float(v) for v in x], rtol=1e-14)


def test_smallest_normal_layer_height_is_inside_the_supported_domain():
    """dh = 2⁻¹⁰²² (N = 1, r0 = 0.65, bare wall, films 10) is a valid tank; one float lower dh is refused.

    V ≈ 2.95e-308 m³ is normal and K ≈ 3.61e307 W/K finite: the bound is inclusive.
    """
    params = {"r0": 0.65, "x_shell": 0.0, "x_ins": 0.0, "k_shell": 1.0, "k_ins": 1.0, "h_w": 10.0, "h_o": 10.0}
    tank = make_tank(1, H=sys.float_info.min, **params)
    assert tank.dh == sys.float_info.min
    assert min(tank.V, tank.C * tank.V) >= sys.float_info.min and 0.0 < tank.K < math.inf
    below = math.nextafter(sys.float_info.min, 0.0)
    with pytest.raises(ValueError, match=r"dh = 2\.225073858507201e-308 m \(exact value about 2\.22507e-308 m\)"):
        make_tank(1, H=below, **params)
