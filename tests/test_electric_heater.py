"""Electric panel heater: idempotency and energy, entropy and exergy ledgers.

At the defaults the body entropy ledger used to miss closure by -1.81 W/K and
the destructions exceeded T0*Sgen by 495 W (body) and 34 W (surface). A second
``system_update`` added 273.15 K to T0 again (546.3 K).
"""

import math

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
    assert len(narrow.time) == len(reference.time) > 800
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
    assert 800 < len(heater.time) < 900
    assert _body_residual(heater) < 1e-6


def test_run_that_does_not_reach_steady_state_raises(monkeypatch):
    """The step cap used to print "time step is too short" and return a half-solved transient."""
    import enex_analysis.components.electric_heater as module

    monkeypatch.setattr(module, "_MAX_STEPS", 50)
    with pytest.raises(RuntimeError, match=r"steady state within 50 steps"):
        _heater()


def test_converged_temperature_with_an_unclosed_body_energy_balance_is_not_accepted(monkeypatch):
    """A temperature that stops changing is not enough: the body balance must close as well."""
    import enex_analysis.components.electric_heater as module

    monkeypatch.setattr(module, "_BODY_RESIDUAL_EPS", -1.0)  # no residual is small enough
    monkeypatch.setattr(module, "_MAX_STEPS", 900)  # the temperature has converged after 837 steps
    with pytest.raises(RuntimeError, match=r"body energy balance"):
        _heater()
