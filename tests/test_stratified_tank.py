"""Construction, conductance and energy-balance contracts for StratifiedTankTDMA."""

import math
import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from enex_analysis.tank_stratification_model import StratifiedTankTDMA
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
    ],
)
def test_complex_or_non_finite_scalars_are_rejected(position, value, match):
    """Every scalar, T0 included, goes through the same real-number validator."""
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
    "bad",
    [
        pytest.param({"loop_outlet_node": 2, "loop_inlet_node": 2, "dV_loop": 2e-4}, id="equal-loop-nodes"),
        pytest.param({"loop_outlet_node": 2, "loop_inlet_node": 7, "dV_loop": 2e-4}, id="inlet-out-of-range"),
        pytest.param({"T0": np.nan}, id="nan-T0"),
        pytest.param({"T": np.full(5, 315 + 3j)}, id="complex-profile"),
        pytest.param({"heater_capacity": 500.0, "heater_node": None}, id="heater-without-node"),
        # Adiabatic, no flow, dt = 1e300: the matrix tends to the singular conduction
        # Laplacian, so the step fails inside the solve, after every input check.
        pytest.param({"dt": 1e300, "dV_use": 0.0, "UA": np.zeros(5)}, id="singular-solve"),
    ],
)
def test_failed_step_leaves_cached_state_unchanged(bad):
    """G_use, G_loop, k_eff, K_eff and T0 change only when a step succeeds."""
    tank = make_tank(5)
    good = {"T": np.linspace(340.0, 300.0, 5), "T0": 280.0}
    tank.update_tank_temp(good["T"], 60.0, T_MAINS, 1e-4, T_AMB, good["T0"], 1, 0.0, 1, 5, 1e-4, 0.0)
    before = {name: np.copy(getattr(tank, name)) for name in ("G_use", "G_loop", "k_eff", "K_eff", "T0")}
    args = {**good, "heater_node": 1, "heater_capacity": 0.0, "dt": 30.0, "dV_use": 3e-4, **bad}
    if "UA" in args:
        tank.UA = args["UA"]
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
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
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(tank, name), value, err_msg=name)


def test_first_failed_step_sets_no_cache():
    """A tank whose first step fails has no cached flow terms at all."""
    tank = make_tank(5)
    with pytest.raises(ValueError):
        tank.update_tank_temp(np.full(5, 320.0), 60.0, T_MAINS, 1e-4, T_AMB, T_AMB, None, None, 1, 1, 1e-4, 0.0)
    for name in ("G_use", "G_loop", "k_eff", "K_eff", "T0"):
        assert not hasattr(tank, name), name
