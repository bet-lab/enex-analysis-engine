"""Construction, conductance and energy-balance contracts for StratifiedTankTDMA."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from enex_analysis.tank_stratification_model import StratifiedTankTDMA
from enex_analysis.tmhp.constants import c_w, rho_w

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
