"""Electric panel heater: idempotency and energy, entropy and exergy ledgers.

At the defaults the body entropy ledger used to miss closure by -1.81 W/K and
the destructions exceeded T0*Sgen by 495 W (body) and 34 W (surface). A second
``system_update`` added 273.15 K to T0 again (546.3 K).
"""

import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from enex_analysis.components.electric_heater import ElectricHeater

SERIES = ("Q_st", "Q_cond", "Q_conv", "Q_rad_hs", "Q_rad_rs", "S_g_hb", "S_g_hs", "X_c_hb", "X_c_hs")


def _scalars(model: object) -> dict[str, float]:
    return {k: v for k, v in vars(model).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def _heater(**inputs: float) -> ElectricHeater:
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    heater.system_update()
    return heater


def test_system_update_is_idempotent():
    heater = _heater()
    first = _scalars(heater)
    first_hb = list(heater.T_hb_list)
    heater.system_update()
    assert _scalars(heater) == first
    assert heater.T_hb_list == first_hb
    assert heater.T0 == ElectricHeater().T0


def test_changed_input_after_a_solve_equals_a_fresh_instance():
    reused = _heater()
    reused.T0 = 10.0
    reused.system_update()
    assert _scalars(reused) == _scalars(_heater(T0=10.0))


def _assert_ledgers(heater: ElectricHeater) -> None:
    T0 = heater.T0_K
    rows = zip(*(getattr(heater, f"{name}_list") for name in SERIES), strict=True)
    for q_st, q_cond, q_conv, q_rad_hs, q_rad_rs, s_g_hb, s_g_hs, x_c_hb, x_c_hs in rows:
        scale = heater.E_heater
        # First law: body and surface
        assert q_st + q_cond == pytest.approx(heater.E_heater, abs=1e-6 * scale)
        assert q_cond + q_rad_rs == pytest.approx(q_conv + q_rad_hs, abs=1e-6 * scale)
        # Second law and Gouy-Stodola
        assert s_g_hb >= 0.0
        assert s_g_hs >= 0.0
        assert x_c_hb == pytest.approx(T0 * s_g_hb, abs=1e-6 * scale)
        assert x_c_hs == pytest.approx(T0 * s_g_hs, abs=1e-6 * scale)


def test_default_ledgers_close_at_every_step():
    _assert_ledgers(_heater())


@settings(max_examples=12, derandomize=True, deadline=None)
@given(
    power=st.floats(min_value=200.0, max_value=2000.0),
    outdoor=st.floats(min_value=-15.0, max_value=20.0),
    room=st.floats(min_value=15.0, max_value=25.0),
    radiant=st.floats(min_value=10.0, max_value=25.0),
)
def test_ledgers_close_and_generation_is_nonnegative(power, outdoor, room, radiant):
    _assert_ledgers(_heater(E_heater=power, T0=outdoor, T_a_room=room, T_mr=radiant))


def test_balance_dictionaries_close():
    heater = _heater()
    for name, ledger in heater.energy_balance.items():
        assert sum(ledger["in"].values()) == pytest.approx(sum(ledger["out"].values()), rel=1e-6), name
    for name, ledger in heater.entropy_balance.items():
        produced = sum(ledger["in"].values()) + sum(ledger["gen"].values())
        assert produced == pytest.approx(sum(ledger["out"].values()), rel=1e-9), name
    for name, ledger in heater.exergy_balance.items():
        supplied = sum(ledger["in"].values()) - sum(ledger["con"].values())
        assert supplied == pytest.approx(sum(ledger["out"].values()), rel=1e-6, abs=1e-6), name


def test_the_first_step_uses_the_coefficient_of_the_initial_surface():
    """The first step's coefficient is that of ``T_init``, between the surface and room air.  With the body at
    80 C in a 20 C room it is not 0: evaluated at room air instead, the first step returned a 358.198 K surface and
    no convection, against 348.770 K and 396.06 W, while the final state moved by only 1.2e-5 K."""
    from scipy.optimize import brentq

    from enex_analysis.tmhp.constants import sigma
    from enex_analysis.tmhp.heat_transfer import calc_h_vertical_plate

    heater = _heater(T_init=80.0, dt=600.0)
    T_init, T_air, T_mr = 353.15, 293.15, 288.15
    h0 = calc_h_vertical_plate(T_init, T_air, heater.H)
    area = 2 * heater.H * heater.W
    a = heater.c * heater.rho * heater.H * heater.W * heater.D / heater.dt
    b = area * heater.k / (heater.D / 2)

    def residual(T_s):
        T_b = (heater.E_heater + a * T_init + b * T_s) / (a + b)
        return b * (T_b - T_s) + area * sigma * (T_mr**4 - T_s**4) - area * h0 * (T_s - T_air)

    first = brentq(residual, 250.0, 450.0, xtol=1e-12)
    assert h0 > 0.0
    assert heater.T_hs_list[0] == pytest.approx(first, abs=1e-9)
    assert heater.Q_conv_list[0] == pytest.approx(area * h0 * (first - T_air), rel=1e-9)
    assert heater.Q_conv_list[0] == pytest.approx(396.06014, rel=1e-6)


def test_convection_coefficient_uses_room_air():
    """The convective sink is room air, not the dead-state temperature."""
    from enex_analysis.tmhp.heat_transfer import calc_h_vertical_plate

    heater = _heater()
    previous_surface = heater.T_hs_list[-2]
    assert heater.h_cp == pytest.approx(calc_h_vertical_plate(previous_surface, heater.T_a_room_K, heater.H))
    assert math.isfinite(heater.X_eff)


@pytest.mark.parametrize(
    "inputs", [{}, {"E_heater": 200.0, "T_init": 55.0, "T0": 15.0}, {"E_heater": 1700.0, "T_init": 12.0, "T0": -15.0}]
)
def test_body_storage_entropy_is_the_exact_finite_step_value(inputs):
    """The isothermal body stores S = C*V*ln(T_new/T_old) per step.

    Q_st/T_hb also closes every ledger (destruction is then T0 times a
    different generation), so the ledgers alone do not pin the storage term.
    """
    heater = _heater(**inputs)
    capacity = heater.C * heater.V  # [J/K]
    previous = [heater.T_init_K, *heater.T_hb_list[:-1]]
    for s_st, t_new, t_old in zip(heater.S_st_list, heater.T_hb_list, previous, strict=True):
        assert s_st == pytest.approx(capacity * math.log(t_new / t_old) / heater.dt, rel=1e-12, abs=1e-15)
    # Summed over the transient the stored entropy telescopes to C*V*ln(T_end/T_init).
    stored = sum(heater.S_st_list) * heater.dt
    assert stored == pytest.approx(capacity * math.log(heater.T_hb_list[-1] / heater.T_init_K), rel=1e-9)
    # First step by hand: ln differs from dT/T_new by about dT/(2T), far above 1e-9.
    first_rise = heater.T_hb_list[0] - heater.T_init_K
    assert abs(first_rise) > 1e-3
    assert heater.S_st_list[0] != pytest.approx(heater.Q_st_list[0] / heater.T_hb_list[0], rel=1e-9)


@pytest.mark.parametrize(
    "inputs", [{}, {"E_heater": 200.0, "T_init": 55.0, "T0": 15.0}, {"E_heater": 1700.0, "T_init": 12.0, "T0": -15.0}]
)
def test_conduction_entropy_leaves_the_body_at_the_body_temperature(inputs):
    """The conduction layer belongs to the surface control volume.

    Its entropy generation Q_cond*(1/T_hs - 1/T_hb) therefore appears in S_g_hs,
    and the body loses S_cond = Q_cond/T_hb.  Using T_hs moved that generation
    into the body; the ledgers still closed.
    """
    heater = _heater(**inputs)
    capacity = heater.C * heater.V
    previous = [heater.T_init_K, *heater.T_hb_list[:-1]]
    rows = zip(
        heater.Q_cond_list,
        heater.S_cond_list,
        heater.S_g_hb_list,
        heater.T_hb_list,
        heater.T_hs_list,
        previous,
        strict=True,
    )
    for q_cond, s_cond, s_g_hb, t_hb, t_hs, t_old in rows:
        assert t_hb != t_hs
        assert s_cond == pytest.approx(q_cond / t_hb, rel=1e-12)
        # Body: no entropy with electricity in; storage and conduction out at T_hb.
        by_hand = capacity * math.log(t_hb / t_old) / heater.dt + q_cond / t_hb
        assert s_g_hb == pytest.approx(by_hand, rel=1e-9, abs=1e-12)
    # At the final (near steady) step all electricity is dissipated at T_hb.
    assert heater.S_g_hb_list[-1] == pytest.approx(heater.E_heater / heater.T_hb_list[-1], rel=1e-4)
    # The conduction layer's generation sits in the surface CV and is positive.
    final_layer = heater.Q_cond_list[-1] * (1 / heater.T_hs_list[-1] - 1 / heater.T_hb_list[-1])
    assert final_layer > 0


# --- NumPy inputs and the convergence guard -------------------------------------------------


def _body_residual(heater: ElectricHeater) -> float:
    """Largest first-law error of the body, ``|E - Q_st - Q_cond|``, over all steps [W]."""
    pairs = zip(heater.Q_st_list, heater.Q_cond_list, strict=True)
    return float(max(abs(heater.E_heater - q_st - q_cond) for q_st, q_cond in pairs))


@pytest.mark.parametrize("kind", [np.float32, np.float64, np.int64, np.float16], ids=lambda kind: kind.__name__)
def test_numpy_scalar_inputs_give_the_result_of_python_floats(kind):
    """A float32 ``E_heater`` made the body temperature float32 (Python floats are weak in NumPy 2):
    487 steps and a 1.59 W body energy error at the defaults instead of 837 steps and 2.7e-9 W.
    The inputs are converted to Python ``float``, so equal values give identical solutions.
    """
    values = {"E_heater": 1000.0, "T0": 0.0, "T_init": 20.0, "T_mr": 15.0, "dt": 10.0, "k": 50.0}
    narrow = _heater(**{name: kind(value) for name, value in values.items()})
    reference = _heater(**{name: float(kind(value)) for name, value in values.items()})
    assert len(narrow.time) == len(reference.time) > 900
    assert narrow.T_hb_list == reference.T_hb_list
    assert narrow.X_c_hs_list == reference.X_c_hs_list
    assert _scalars(narrow) == _scalars(reference)
    assert _body_residual(narrow) < 1e-6
    for name in values:
        assert type(getattr(narrow, name)) is float, name


@pytest.mark.parametrize("bad", ["1000", None, True, 1j])
def test_non_real_heater_input_raises_type_error(bad):
    heater = ElectricHeater()
    heater.E_heater = bad
    with pytest.raises(TypeError, match="E_heater"):
        heater.system_update()


def test_default_solution_is_converged_and_closes_the_body_energy_balance():
    heater = _heater()
    assert 900 < len(heater.time) < 1000
    assert _body_residual(heater) < 1e-6


def test_run_that_does_not_reach_steady_state_raises(monkeypatch):
    """The step cap used to print "time step is too short" and return a half-solved transient."""
    import enex_analysis.components.electric_heater as module

    monkeypatch.setattr(module, "_MAX_STEPS", 50)
    with pytest.raises(RuntimeError, match=r"steady state within 50 steps"):
        _heater()


def test_converged_temperature_with_an_unclosed_body_energy_balance_is_not_accepted(monkeypatch):
    """A stored power that has died away is not enough: the body balance must close as well."""
    import enex_analysis.components.electric_heater as module

    monkeypatch.setattr(module, "_MAX_STEPS", 1000)  # the stored power is below the threshold after 950 steps
    heater = _BiasedConduction()
    heater.bias = 0.01  # 100 times the 0.1 mW allowance of the default heater
    with pytest.raises(RuntimeError, match=r"body energy balance does not close"):
        heater.system_update()


# --- Steady state is decided from the storage rate, not from the step size -------------------


def _surface_loss(heater: ElectricHeater, t_s: float) -> float:
    """Steady heat loss of a surface at ``t_s`` [W]: ``A*(h(t_s)*(t_s - T_air) + sigma*eps*eps*(t_s**4 - T_mr**4))``.

    The convection coefficient is the model's own correlation evaluated at ``t_s``; everything else is
    written out here.
    """
    from enex_analysis.tmhp.heat_transfer import calc_h_vertical_plate

    area = 2 * heater.H * heater.W
    air, wall = heater.T_a_room_K, heater.T_mr_K
    h = float(calc_h_vertical_plate(t_s, air, heater.H))
    return float(area * (h * (t_s - air) + 5.67e-8 * heater.epsilon_hs * heater.epsilon_rs * (t_s**4 - wall**4)))


def _steady_body_temperature(heater: ElectricHeater, low: float = 250.0, high: float = 600.0) -> float:
    """Independent steady state [K] in the surface bracket ``[low, high]``: surface balance by bisection, then
    the conduction drop.

    At steady state ``E = _surface_loss(T_s)`` and the body is ``E/(A*K_cond)`` warmer than the surface.
    """
    area = 2 * heater.H * heater.W
    k_cond = heater.k / (heater.D / 2)
    for _ in range(200):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if _surface_loss(heater, mid) < heater.E_heater else (low, mid)
    return float(0.5 * (low + high) + heater.E_heater / (area * k_cond))


def _steady_surface_residual(heater: ElectricHeater) -> float:
    """``E_heater`` minus the steady surface loss at the returned surface temperature [W]."""
    return float(heater.E_heater - _surface_loss(heater, heater.T_hs))


def _convection_switch(heater: ElectricHeater) -> tuple[float, float]:
    """Adjacent surface temperatures [K] around the drop of the convection coefficient (Ra = 1e9).

    Found from the correlation itself: the coefficient grows with the surface temperature except at the
    branch switch, where it falls by about 0.16 W/m2K.
    """
    from enex_analysis.tmhp.heat_transfer import calc_h_vertical_plate

    air = heater.T_a_room_K

    def h(t_s: float) -> float:
        return float(calc_h_vertical_plate(t_s, air, heater.H))

    low = min((air + i / 10 for i in range(50, 450)), key=lambda t: h(t + 0.1) - h(t))
    high = low + 0.1
    for _ in range(60):
        mid = 0.5 * (low + high)
        if mid in (low, high):
            break
        low, high = (mid, high) if h(mid) > h(high) + 0.05 else (low, mid)
    assert h(low) - h(high) > 0.1
    return low, high


@pytest.mark.parametrize("dt", [1e-5, 1e-4, 1e-3])
def test_a_tiny_time_step_is_not_reported_as_steady_state(dt):
    """At ``dt = 1e-5`` s the per-step relative change was 2e-9, below the old 1e-8 test, so the march
    stopped after one step at 293.150001 K with 955 W of the 1000 W still stored (steady state 344.41 K).
    The criterion now uses the storage rate, which does not shrink with the step.
    """
    heater = ElectricHeater()
    heater.dt = dt
    with pytest.raises(RuntimeError, match=r"steady state within"):
        heater.system_update()


def test_a_small_power_with_a_small_step_is_not_reported_as_steady_state():
    """``E_heater = 80`` W, ``dt = 0.001`` s stopped after one step with 35.5 W (44 %) still stored."""
    heater = ElectricHeater()
    heater.dt = 0.001
    heater.E_heater = 80
    with pytest.raises(RuntimeError, match=r"steady state within"):
        heater.system_update()


@pytest.mark.parametrize("dt", [5.0, 10.0, 20.0, 50.0, 200.0])
@pytest.mark.parametrize("power", [80.0, 1000.0])
def test_returned_state_is_the_steady_state_for_any_step_size(dt, power):
    """The march ends within ``_STORAGE_RTOL`` of the power stored and at the independent steady state."""
    import enex_analysis.components.electric_heater as module

    heater = _heater(dt=dt, E_heater=power)
    assert abs(heater.Q_st) <= module._STORAGE_RTOL * heater.E_heater
    assert heater.T_hb == pytest.approx(_steady_body_temperature(heater), abs=1e-3)


def test_default_steady_state_is_344_412_kelvin():
    heater = _heater()
    assert heater.T_hb == pytest.approx(344.412144, abs=2e-3)
    assert abs(heater.Q_st) <= 1e-6 * heater.E_heater


@pytest.mark.parametrize("power", [0.0, -50.0, float("nan"), float("inf")])
def test_a_power_that_cannot_heat_is_rejected(power):
    """With no power the exergy efficiency divides by zero (ZeroDivisionError after the march, which never
    stores a ratio of 0 of nothing); a negative, NaN or infinite power has no steady state either."""
    heater = ElectricHeater()
    heater.E_heater = power
    with pytest.raises(ValueError, match="E_heater"):
        heater.system_update()


def test_storage_threshold_is_what_ends_the_march(monkeypatch):
    """A looser threshold ends the march sooner, a stricter one later: the threshold is in use."""
    import enex_analysis.components.electric_heater as module

    steps = {}
    for rtol in (1e-4, 1e-6, 1e-8):
        monkeypatch.setattr(module, "_STORAGE_RTOL", rtol)
        steps[rtol] = len(_heater().time)
    assert steps[1e-4] < steps[1e-6] < steps[1e-8]


class _BiasedConduction(ElectricHeater):
    """A heater whose recorded conduction heat is ``bias`` watts too high: the body ledger cannot close."""

    bias = 0.0

    @property
    def Q_cond(self):
        return self._q_cond

    @Q_cond.setter
    def Q_cond(self, value):
        self._q_cond = value + self.bias


@pytest.mark.parametrize("bias", [0.05, -0.05, 1.0])
def test_a_body_balance_that_does_not_close_is_rejected(bias, monkeypatch):
    """A ledger error of 50 mW (5e-5 of the power) is 500 times the 0.1 mW allowance of ``_BODY_RTOL`` times
    the power and must not be returned as steady state, whatever the storage rate."""
    import enex_analysis.components.electric_heater as module

    heater = _BiasedConduction()
    heater.bias = bias
    monkeypatch.setattr(module, "_MAX_STEPS", 1500)
    with pytest.raises(RuntimeError, match=r"body energy balance"):
        heater.system_update()


@pytest.mark.parametrize("bias", [0.0, 1e-7, -1e-7])
def test_a_rounding_sized_body_residual_is_accepted(bias):
    """The allowance is not zero: 0.1 uW is a thousandth of ``_BODY_RTOL`` times the power (0.1 mW)."""
    heater = _BiasedConduction()
    heater.bias = bias
    heater.system_update()
    assert heater.T_hb == pytest.approx(_steady_body_temperature(heater), abs=1e-3)


# --- Radiation entropy and exergy of the blackbody split, from hand values -------------------

SIGMA = 5.67e-8  # Stefan-Boltzmann constant used by the model [W/m2K4]


def _radiation_entropy(area: float, emissivity: float, t_kelvin: float, t0_kelvin: float) -> float:
    """``4/3 * eps * sigma * A * (T**3 - T0**3)``: entropy flow of blackbody radiation against ``T0`` [W/K]."""
    return 4.0 / 3.0 * emissivity * SIGMA * area * (t_kelvin**3 - t0_kelvin**3)


def test_incoming_room_surface_radiation_entropy_at_the_defaults_by_hand():
    """Default panel: A = 2*0.8*1.0 = 1.6 m2, eps = 1 * 1, T_mr = 288.15 K, T0 = 273.15 K.

    4/3 * 1.6 * 5.67e-8 * (288.15**3 - 273.15**3) = 4/3 * 9.072e-8 * 3.5453e6 = 0.4288 W/K.  A coefficient of 1.32
    or 1.334 instead of 4/3 moves it by 1 % or 0.05 %, far above the 1e-12 allowed here.
    """
    heater = _heater()
    by_hand = 4.0 / 3.0 * 1.6 * 5.67e-8 * (288.15**3 - 273.15**3)
    assert by_hand == pytest.approx(0.4288, abs=1e-4)  # sanity of the hand value
    assert heater.S_rad_rs == pytest.approx(by_hand, rel=1e-12)
    assert heater.S_rad_rs_list[-1] == pytest.approx(by_hand, rel=1e-12)
    assert heater.S_rad_rs == pytest.approx(_radiation_entropy(1.6, 1.0, 288.15, 273.15), rel=1e-12)


@pytest.mark.parametrize(
    "inputs",
    [{}, {"T_mr": 5.0, "T0": 10.0}, {"epsilon_hs": 0.9, "epsilon_rs": 0.8, "T0": -5.0, "E_heater": 600.0}],
)
def test_radiation_entropy_of_the_surface_and_the_room_follow_the_blackbody_formula(inputs):
    """Emitted (surface) and absorbed (room) radiation entropy, with the exchange factor eps_hs * eps_rs."""
    heater = _heater(**inputs)
    emissivity = heater.epsilon_hs * heater.epsilon_rs
    t0 = heater.T0 + 273.15
    assert heater.S_rad_rs == pytest.approx(_radiation_entropy(1.6, emissivity, heater.T_mr + 273.15, t0), rel=1e-12)
    assert heater.S_rad_hs == pytest.approx(_radiation_entropy(1.6, emissivity, heater.T_hs, t0), rel=1e-12)
    for t_hs, s_rad_hs in zip(heater.T_hs_list, heater.S_rad_hs_list, strict=True):
        assert s_rad_hs == pytest.approx(_radiation_entropy(1.6, emissivity, t_hs, t0), rel=1e-12)


def test_radiation_exergy_of_the_room_surfaces_by_hand():
    """X = Q - T0*S = A*eps*sigma*((T**4 - T0**4) - 4/3 * T0 * (T**3 - T0**3)) for the incoming radiation."""
    heater = _heater()
    t, t0 = 288.15, 273.15
    by_hand = 1.6 * 5.67e-8 * ((t**4 - t0**4) - 4.0 / 3.0 * t0 * (t**3 - t0**3))
    assert heater.X_rad_rs == pytest.approx(by_hand, rel=1e-9)


# --- A light body can store little power while the surface is still moving ---------------------


@pytest.mark.parametrize(
    ("power", "dt", "t_init"),
    [(564.8, 8576.0, 51.7), (1356.0, 24390.0, 148.3), (300.0, 5000.0, 30.0)],
)
def test_a_light_body_is_not_reported_as_steady_while_the_surface_still_moves(power, dt, t_init):
    """A thin plate (c = 50 J/kgK, D = 0.5 mm) with a long step stores little power at every step, so
    ``|Q_st| <= 1e-6 * E_heater`` held after 3 or 4 steps while the surface was still changing by 4 to 23 mK
    per step.  The convection coefficient of a step comes from the previous surface temperature, so the
    returned state was 0.35 and 1.7 mK away from the steady state.  The steady surface balance, with the
    coefficient re-evaluated at the returned surface temperature, must close as well.
    """
    heater = _heater(E_heater=power, dt=dt, T_init=t_init, c=50.0, D=0.0005)
    assert abs(heater.T_hb - _steady_body_temperature(heater)) < 1e-4
    assert abs(_steady_surface_residual(heater)) <= 1e-6 * power
    assert len(heater.time) > 3


# --- The heat balance does not depend on the exergy reference T0 -------------------------------


@pytest.mark.parametrize("dt", [10.0, 3600.0])
def test_temperatures_and_heat_flows_do_not_depend_on_the_exergy_reference(dt):
    """The surface balance used the gross terms ``rad*(T_mr**4 - T0**4)`` and ``rad*(T_hs**4 - T0**4)``.  At
    ``T0 = 1e6`` C each is about 9e16 W with a 16 W spacing, so the march solved another balance (surface
    344.137 K instead of 344.381 K) and the steady surface test cancelled to exactly 0 with 5.73 W missing.
    The balance now uses the net exchange ``rad*(T_mr - T_hs)*(T_mr + T_hs)*(T_mr**2 + T_hs**2)``; only the
    reported gross radiation, entropy and exergy terms depend on ``T0``."""
    runs = [_heater(dt=dt, T0=t0) for t0 in (0.0, 293.15, 1e6)]
    reference = runs[0]
    for heater in runs:
        for name in ("time", "T_hb_list", "T_hs_list", "Q_st_list", "Q_cond_list", "Q_conv_list"):
            assert getattr(heater, name) == getattr(reference, name), name
        assert heater.h_cp == reference.h_cp
        assert heater.T_hb == pytest.approx(_steady_body_temperature(heater), abs=1e-4)
        assert abs(_steady_surface_residual(heater)) <= 1e-6 * heater.E_heater
        t0 = heater.T0_K
        assert heater.Q_rad_rs == pytest.approx(1.6 * SIGMA * (heater.T_mr_K**4 - t0**4), rel=1e-12)
    assert runs[2].Q_rad_rs < -1e16  # the reported gross term still follows T0


# --- The convection coefficient drops by 4.7 % at Ra = 1e9 (bet-lab/TMHP#343) --------------------


def test_a_step_across_the_convection_switch_is_not_reported_as_steady():
    """At 398.244777 W (everything else default) the step that crossed the Ra = 1e9 switch moved the surface by
    0.25 uK and balanced its ledger with the coefficient of the previous surface temperature (3.502 W/m2K).
    The march stopped after 1196 steps at 315.4739650 K, 0.319 K below the steady state; at the returned
    surface the coefficient is 3.338 W/m2K and 5.86 W (1.47 %) of the input is missing from the surface loss.
    Above 398.244380742 W, the steady loss at the top of the lower branch, the only steady state is on the upper
    branch.
    """
    heater = _heater(E_heater=398.244777)
    assert heater.T_hs > _convection_switch(heater)[1]
    assert heater.T_hb == pytest.approx(_steady_body_temperature(heater), abs=1e-4)
    assert abs(_steady_surface_residual(heater)) <= 1e-6 * heater.E_heater


def test_one_long_step_that_lands_across_the_convection_switch_is_not_reported_as_steady():
    """Start 0.3 uK below the switch and choose the power so that one step of 1e6 s with the coefficient of the
    start lands 0.3 uK above it: that step stored 0.19 mW (5e-7 of the power), closed the body balance and
    moved the surface by 0.6 uK, so the march returned it after one step with 5.86 W of the input missing."""
    from enex_analysis.tmhp.heat_transfer import calc_h_vertical_plate

    probe = ElectricHeater()
    probe.system_update()
    air, wall = probe.T_a_room_K, probe.T_mr_K
    switch = _convection_switch(probe)[0]
    start, end, dt = switch - 3e-7, switch + 3e-7, 1e6
    coefficient = float(calc_h_vertical_plate(start, air, probe.H))  # the coefficient the first step uses
    target = 1.6 * (coefficient * (end - air) + 5.67e-8 * (end**4 - wall**4))  # surface loss after the step
    capacity, conductance = 500 * 7800 * 0.8 * 1.0 * 0.005, 1.6 * 50 / 0.0025  # C*V [J/K], A*K_cond [W/K]
    power = target + capacity / dt * (end + target / conductance - start)
    heater = _heater(T_init=start - 273.15, E_heater=power, dt=dt)
    assert len(heater.time) > 1
    assert heater.T_hb == pytest.approx(_steady_body_temperature(heater), abs=1e-4)
    assert abs(_steady_surface_residual(heater)) <= 1e-6 * heater.E_heater


def test_a_power_with_two_steady_states_returns_the_one_reached_from_the_start():
    """Between about 392.38 and 398.244 W the steady surface loss equals the input on both sides of the switch.
    At 395 W the march from 20 C ends on the lower branch (surface 315.2968 K) and from 80 C on the upper
    branch (315.6164 K); each is a steady state of the correlation."""
    cold = _heater(E_heater=395.0)
    hot = _heater(E_heater=395.0, T_init=80.0)
    low, high = _convection_switch(cold)
    assert cold.T_hs < low < high < hot.T_hs
    assert cold.T_hs == pytest.approx(315.2968, abs=1e-4)
    assert hot.T_hs == pytest.approx(315.6164, abs=1e-4)
    assert cold.T_hb == pytest.approx(_steady_body_temperature(cold, high=low), abs=1e-4)
    assert hot.T_hb == pytest.approx(_steady_body_temperature(hot, low=high), abs=1e-4)
    for heater in (cold, hot):
        assert abs(_steady_surface_residual(heater)) <= 1e-6 * heater.E_heater


@pytest.mark.parametrize(
    ("power", "t_init", "lower_branch", "error"),
    [(398.24443, 20.0, True, 0.3186), (392.38013, 80.0, False, 0.3204)],
)
def test_just_outside_the_two_steady_states_the_march_can_stop_on_the_branch_without_one(
    power, t_init, lower_branch, error
):
    """Documented behaviour, pinned here; revisit when the correlation jump is resolved (bet-lab/TMHP#343).

    The steady guarantee is residual-based.  398.24443 W is 49 uW above 398.244380742 W, the steady loss at the
    top of the lower branch, and 392.38013 W is 54 uW below 392.380184459 W, the loss at the bottom of the upper
    one: each has one steady state, on the other branch.  Both misses are inside the 1e-6 * E_heater allowance
    (0.39 mW) of the steady surface test, so a march that approaches the switch on the wrong branch meets all
    three criteria there and stops 0.319 K (0.320 K) from the unique steady state.
    """
    heater = _heater(E_heater=power, T_init=t_init)
    low, high = _convection_switch(heater)
    # The three residual criteria hold.
    capacity = heater.c * heater.rho * heater.H * heater.W * heater.D
    conductance = 2 * heater.H * heater.W * heater.k / (heater.D / 2)
    stored = capacity * (heater.T_hb - heater.T_hb_list[-2]) / heater.dt
    assert abs(stored) <= 1e-6 * power
    assert abs(power - stored - conductance * (heater.T_hb - heater.T_hs)) <= 1e-7 * power
    assert abs(_steady_surface_residual(heater)) <= 1e-6 * power
    # The result is on the branch that has no steady state for this input.
    if lower_branch:
        assert heater.T_hs <= low
        assert _surface_loss(heater, low) < power
        unique = _steady_body_temperature(heater, low=high)
    else:
        assert heater.T_hs >= high
        assert _surface_loss(heater, high) > power
        unique = _steady_body_temperature(heater, high=low)
    assert abs(heater.T_hb - unique) == pytest.approx(error, abs=5e-4)


_GRID = [
    {"E_heater": power, "dt": dt, **body}
    for power in (10.0, 1000.0, 3000.0)
    for dt in (30.0, 3600.0)
    for body in ({}, {"c": 50.0, "D": 0.0005})
] + [{"E_heater": 1000.0, "dt": 30.0, "T_init": 150.0}, {"E_heater": 600.0, "dt": 3600.0, "T_init": 150.0}]


@pytest.mark.parametrize("inputs", _GRID, ids=lambda inputs: ",".join(f"{k}={v:g}" for k, v in inputs.items()))
def test_returned_state_meets_the_three_criteria_by_hand_and_is_the_steady_state(inputs):
    """Recomputed here from the returned temperatures: the stored power of the last step is at most 1e-6 of
    the input, the body balance closes to 1e-7 of it, the steady surface balance at the returned surface
    temperature closes to 1e-6 of it, and the body is within 1 mK of the independent steady state."""
    heater = _heater(**inputs)
    power, dt = heater.E_heater, heater.dt
    capacity = heater.c * heater.rho * heater.H * heater.W * heater.D
    conductance = 2 * heater.H * heater.W * heater.k / (heater.D / 2)
    previous = heater.T_hb_list[-2] if len(heater.T_hb_list) > 1 else heater.T_init_K
    stored = capacity * (heater.T_hb - previous) / dt
    assert abs(stored) <= 1e-6 * power
    assert abs(power - stored - conductance * (heater.T_hb - heater.T_hs)) <= 1e-7 * power
    assert abs(_steady_surface_residual(heater)) <= 1e-6 * power
    assert heater.T_hb == pytest.approx(_steady_body_temperature(heater), abs=1e-3)


# --- The body balance closes to a fraction of the electric power --------------------------------


@pytest.mark.parametrize("power", [1.0, 1000.0])
def test_body_balance_tolerance_is_a_fraction_of_the_electric_power(power, monkeypatch):
    """The allowance used to be ``1000 eps`` times ``C*V/dt * T``: 20.3 MW at ``dt = 1e-13`` s.  It is now
    1e-7 of the power, whatever the step: a ledger error of 3e-7 of the power runs to the step limit and is
    rejected, one of 3e-8 is accepted."""
    import enex_analysis.components.electric_heater as module

    monkeypatch.setattr(module, "_MAX_STEPS", 1500)
    heater = _BiasedConduction()
    heater.E_heater = power
    heater.dt = 30.0
    heater.bias = 3e-7 * power
    with pytest.raises(RuntimeError, match=r"body energy balance does not close"):
        heater.system_update()
    assert len(heater.time) == 1500
    heater.bias = 3e-8 * power
    heater.system_update()
    assert len(heater.time) < 1500
    assert abs(heater.E_heater - heater.Q_st - heater.Q_cond) <= 1e-7 * power


@pytest.mark.parametrize(
    ("power", "dt", "steps"),
    [
        (0.001, 10.0, 2900),
        (0.001, 3600.0, 15),
        (0.001, 1e12, 10),
        (0.003, 10.0, 2771),
        (0.003, 3600.0, 15),
        (0.003, 1e12, 10),
        (0.01, 10.0, 2629),
        (0.01, 3600.0, 14),
        (0.01, 1e12, 10),
    ],
)
def test_a_power_below_the_conduction_sensitivity_of_the_body_temperature_solves(power, dt, steps):
    """One float64 spacing of the body temperature times the body-to-surface conductance, ``A*K_cond*ulp(T_hb) =
    1.8e-9`` W, exceeds the body tolerance ``1e-7 * E_heater`` below 18 mW (1e-10 W at 1 mW).  A check before each
    step once rejected every ``dt`` there; later the conduction heat ``A*K_cond*(T_hb - T_hs)`` of the rounded body
    temperature carried that noise into the body balance, and 1 mW solved at no step, 3 mW only at some.  The
    conduction heat is now evaluated without the body temperature, so only the storage term moves with it, and each
    of these runs closes the body balance and reaches the independent steady state."""
    heater = _heater(E_heater=power, dt=dt)
    assert len(heater.time) == steps
    assert abs(heater.E_heater - heater.Q_st - heater.Q_cond) <= 1e-7 * power
    assert 2 * heater.H * heater.W * heater.k / (heater.D / 2) * math.ulp(heater.T_hb) > 1e-7 * power
    assert heater.T_hb == pytest.approx(_steady_body_temperature(heater), abs=1e-3)


def test_a_step_whose_body_temperature_change_float64_cannot_resolve_is_not_reported_as_steady():
    """At ``dt = 1e-13`` s the full-power body temperature change ``E*dt/(C*V)`` is 6.4e-15 K, below the 5.7e-14 K
    spacing of float64 at 293.15 K.  The body temperature never moves and ``Q_st`` is 0, so 955 W are missing
    from the body balance at every step; the march runs to the step limit and says so."""
    heater = ElectricHeater()
    heater.dt = 1e-13
    with pytest.raises(RuntimeError, match=r"whether the body balance closes depends on rounding") as raised:
        heater.system_update()
    assert len(heater.time) == 10000
    assert heater.T_hb == heater.T_init_K
    _assert_storage_sensitivity(str(raised.value), heater)


@pytest.mark.parametrize(
    ("power", "dt"),
    [pytest.param(0.012, 1e-7, id="12 mW, dt=1e-7 s"), pytest.param(0.003, 0.1, id="3 mW, dt=0.1 s")],
)
def test_a_body_balance_that_float64_cannot_close_states_the_storage_sensitivity_and_its_step(monkeypatch, power, dt):
    """At 12 mW and ``dt = 1e-7`` s one float64 spacing of the body temperature moves the stored power by
    ``C*V/dt * ulp(T_hb) = 8.9e-3`` W, seven million times the 1.2e-9 W body tolerance, and the body balance does
    not close.  The message gives that sensitivity, says that closure then depends on rounding, and gives the step at
    which it equals the tolerance.  The conduction term ``A*K_cond * ulp(T_hb)`` (1.8e-9 W at 293 K) is no longer
    part of it: at 3 mW and ``dt = 0.1`` s the storage part is 8.87e-9 W, which with the conduction term would read
    1.07e-8 W, and the body balance misses 5.2e-9 W after 300 steps against a 3e-10 W tolerance."""
    import enex_analysis.components.electric_heater as module

    monkeypatch.setattr(module, "_MAX_STEPS", 300)
    heater = ElectricHeater()
    heater.E_heater, heater.dt = power, dt
    with pytest.raises(RuntimeError) as raised:
        heater.system_update()
    message = str(raised.value)
    assert len(heater.time) == 300
    assert abs(heater.E_heater - heater.Q_st - heater.Q_cond) > 1e-7 * heater.E_heater
    assert "A*K_cond" not in message
    _assert_storage_sensitivity(message, heater)


@pytest.mark.parametrize(
    "inputs",
    [{"E_heater": 1e-318}, {"E_heater": 5e-324, "dt": 1e-13}],
    ids=["1e-318 W", "5e-324 W, dt=1e-13 s"],
)
def test_a_power_whose_body_limit_rounds_to_zero_ends_in_the_step_limit_error(inputs):
    """The body balance limit ``1e-7 * E_heater`` is 0 in float64 below about 2.5e-317 W.  The diagnostic of the step
    limit divided by it to give the step at which the storage sensitivity equals the limit: ``E_heater = 1e-318`` W
    (and 5e-324 W at ``dt = 1e-13`` s) raised ``ZeroDivisionError`` there, which came out as the input
    ``ValueError`` of the balance instead of the step limit's ``RuntimeError``.  The message now says that the limit
    rounds to 0, keeps the step count and the residuals, and gives no step."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    with pytest.raises(RuntimeError) as raised:
        heater.system_update()
    message = str(raised.value)
    assert len(heater.time) == 10000
    assert message.startswith(f"ElectricHeater: did not reach steady state within 10000 steps of dt = {heater.dt} s: ")
    body = abs(heater.E_heater - heater.Q_st - heater.Q_cond)
    assert body > 0.0
    assert f"|E_heater - Q_st - Q_cond| = {body:.3g} W (limit 0 W)" in message
    assert f"the body balance limit 1e-07 * E_heater = 1e-07 * {heater.E_heater!r} W rounds to 0 in float64" in message
    shift = heater.C * heater.V / heater.dt * math.ulp(heater.T_hb)
    assert message.endswith(f"moves the stored power by C*V/dt * ulp(T_hb) = {shift:.3g} W)")
    assert "dt =" not in message.split("10000 steps of dt = ")[1]


def test_a_step_that_equals_the_body_limit_beyond_float64_is_not_given_as_a_finite_step(monkeypatch):
    """At ``E_heater = 1e-315`` W the body balance limit is 1e-322 W, not 0, but the step at which the storage
    sensitivity ``C*V/dt * ulp(T_hb)`` would equal it, ``C*V * ulp(T_hb) / 1e-322``, exceeds float64.  The message says
    so instead of printing ``inf`` as a step to use, and gives the stored power in watts, as its fraction of the input
    overflows too (50 steps are enough to reach the message)."""
    import enex_analysis.components.electric_heater as module

    monkeypatch.setattr(module, "_MAX_STEPS", 50)
    heater = ElectricHeater()
    heater.E_heater = 1e-315
    with pytest.raises(RuntimeError) as raised:
        heater.system_update()
    message = str(raised.value)
    assert len(heater.time) == 50
    assert heater.C * heater.V * math.ulp(heater.T_hb) / (1e-7 * heater.E_heater) == math.inf
    assert "whether the body balance closes depends on rounding" in message
    assert message.endswith("would equal the limit only at a dt beyond the float64 range")
    assert f"stored power {abs(heater.Q_st):.3g} W, beyond float64 as a fraction of E_heater (limit 1e-06)" in message
    assert "inf" not in message


def test_a_step_that_equals_the_body_limit_below_the_smallest_normal_float_is_given(monkeypatch):
    """At ``c = 1e-318`` J/kgK, ``dt = 1e-320`` s and ``E_heater = 1e-15`` W the body balance limit is 1e-22 W and the
    storage sensitivity 1.77e-10 W, so the step at which they are equal, ``C*V * ulp(T_hb) / 1e-22`` = 1.77e-308 s, is
    a positive float64.  Formed as ``C*V/dt * dt * ulp(T_hb)`` the product underflowed first and the message gave ``dt
    = 0 s``, a step the input check rejects.  The step is now the exact value rounded once (50 steps are enough to
    reach the message)."""
    import enex_analysis.components.electric_heater as module

    monkeypatch.setattr(module, "_MAX_STEPS", 50)
    heater = ElectricHeater()
    heater.c = 1e-318
    heater.dt = 1e-320
    heater.E_heater = 1e-15
    with pytest.raises(RuntimeError) as raised:
        heater.system_update()
    message = str(raised.value)
    exact = Fraction(heater.C * heater.V) * Fraction(math.ulp(heater.T_hb)) / Fraction(1e-7 * heater.E_heater)
    assert float(exact) == pytest.approx(1.77351e-308, rel=1e-5, abs=0)
    assert message.endswith(f"equals the limit at dt = {float(exact):.3g} s at this spacing")
    assert "dt = 0 s" not in message


def _assert_storage_sensitivity(message: str, heater: ElectricHeater) -> None:
    """The reported ``C*V/dt * ulp(T_hb)`` and the step at which it equals the body tolerance, against independent
    values at displayed precision."""
    capacity = heater.c * heater.rho * heater.H * heater.W * heater.D
    spacing = math.ulp(heater.T_hb)
    reported = message.split("by C*V/dt * ulp(T_hb) = ")[1].split(" W")[0]
    assert reported == f"{capacity / heater.dt * spacing:.3g}"
    step = message.split("equals the limit at dt = ")[1].split(" s")[0]
    assert step == f"{capacity * spacing / (1e-7 * heater.E_heater):.3g}"
    assert message.endswith(" s at this spacing")


@pytest.mark.parametrize(("dt", "steps"), [(10.0, 950), (1.0, 9439)])
def test_ordinary_steps_still_reach_the_default_steady_state(dt, steps):
    heater = _heater(dt=dt)
    assert len(heater.time) == pytest.approx(steps, abs=5)
    assert heater.T_hb == pytest.approx(344.4121, abs=1e-4)
    assert _body_residual(heater) <= 1e-7 * heater.E_heater


# --- Invalid physical inputs ----------------------------------------------------------------


@pytest.mark.parametrize("dt", [0.0, -10.0, math.inf, math.nan])
def test_a_time_step_that_is_not_finite_and_positive_is_rejected(dt):
    """``dt = inf`` returned a history of ``[nan, inf]`` times; ``dt = 0`` raised ``ZeroDivisionError``."""
    heater = ElectricHeater()
    heater.dt = dt
    with pytest.raises(ValueError, match=r"ElectricHeater\.dt"):
        heater.system_update()


@pytest.mark.parametrize("name", ["T0", "T_mr", "T_init", "T_a_room"])
@pytest.mark.parametrize("celsius", [-280.0, -273.15])
def test_a_temperature_at_or_below_absolute_zero_is_rejected(name, celsius):
    """``T0 = -280`` C ran and returned -19.9 W of body exergy destruction."""
    heater = ElectricHeater()
    setattr(heater, name, celsius)
    with pytest.raises(ValueError, match=rf"ElectricHeater\.{name} .*absolute zero"):
        heater.system_update()


@pytest.mark.parametrize("name", list(ElectricHeater._SCALAR_INPUTS))
def test_a_non_finite_heater_input_is_rejected_naming_it(name):
    heater = ElectricHeater()
    setattr(heater, name, math.nan)
    with pytest.raises(ValueError, match=rf"ElectricHeater\.{name} must be finite"):
        heater.system_update()


# --- History timestamps are the ends of the implicit steps ----------------------------------


@pytest.mark.parametrize("dt", [10.0, 30.0])
def test_history_samples_are_labelled_with_the_end_of_their_step(dt):
    """``time[0] = 0`` was paired with the state after the first implicit step (293.759 K; the initial state
    is 293.15 K).  Sample ``k`` is the state at the end of step ``k``, ``(k + 1) * dt``."""
    heater = _heater(dt=dt)
    assert heater.time == [(k + 1) * dt for k in range(len(heater.time))]
    assert heater.T_hb_list[0] != heater.T_init_K
    # The storage of the steps up to time[k] adds up to the energy change from T_init to T_hb_list[k].
    for k in (0, len(heater.time) // 2, len(heater.time) - 1):
        stored = sum(heater.Q_st_list[: k + 1]) * dt
        assert stored == pytest.approx(heater.C * heater.V * (heater.T_hb_list[k] - heater.T_init_K), rel=1e-9)


# --- The exergy ratio counts the gross outward exergy -----------------------------------------


def test_x_eff_is_net_delivered_exergy_and_the_gross_ratio_can_exceed_one():
    """#17: ``X_eff = (X_rad_hs + X_conv - X_rad_rs) / E_heater``, the net exergy delivered to the room per
    electrical watt (0.138 at 10 W, T0 = -20 C and 20 C walls).  The former ``X_eff``, now
    ``X_ratio_out_gross = (X_rad_hs + X_conv) / E_heater``, counts the re-emitted room radiation and is 2.41 there."""
    heater = _heater(E_heater=10.0, T0=-20.0, T_mr=20.0, dt=60.0)
    assert heater.X_eff == (heater.X_rad_hs + heater.X_conv - heater.X_rad_rs) / heater.E_heater
    assert 0.0 < heater.X_eff < 1.0
    assert heater.X_eff == pytest.approx(0.138, abs=5e-4)
    assert heater.X_ratio_out_gross == (heater.X_rad_hs + heater.X_conv) / heater.E_heater
    assert heater.X_ratio_out_gross == pytest.approx(2.414, abs=5e-4)
