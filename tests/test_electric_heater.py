"""Electric panel heater: idempotency and energy, entropy and exergy ledgers.

At the defaults the body entropy ledger used to miss closure by -1.81 W/K and
the destructions exceeded T0*Sgen by 495 W (body) and 34 W (surface). A second
``system_update`` added 273.15 K to T0 again (546.3 K).
"""

import math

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
