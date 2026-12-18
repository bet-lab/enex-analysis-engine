"""Physical contracts of the steady air-source heat pump models.

The models take temperatures in degrees Celsius and derive every Kelvin value
and every outlet/refrigerant temperature inside ``system_update``. These tests
pin idempotency and outdoor-temperature consistency.
"""

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from enex_analysis.enex_engine import AirSourceHeatPump_cooling, AirSourceHeatPump_heating

MODELS = (AirSourceHeatPump_cooling, AirSourceHeatPump_heating)


def _scalars(model: object) -> dict[str, float]:
    return {k: v for k, v in vars(model).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def _solved(cls: type, *, T0: float | None = None, load: float | None = None) -> object:
    model = cls()
    if T0 is not None:
        model.T0 = T0
    if load is not None:
        model.Q_r_int = load
    model.system_update()
    return model


@pytest.mark.parametrize("cls", MODELS)
def test_system_update_is_idempotent(cls):
    """Two identical calls used to move T0 from 305.15 K to 578.30 K."""
    model = cls()
    model.system_update()
    first = _scalars(model)
    model.system_update()
    assert _scalars(model) == first
    assert model.T0 == cls().T0


@pytest.mark.parametrize(("cls", "outdoor"), [(AirSourceHeatPump_cooling, 38.0), (AirSourceHeatPump_heating, -12.0)])
def test_changing_outdoor_temperature_equals_a_fresh_instance(cls, outdoor):
    """Outlet and refrigerant temperatures follow the current outdoor input."""
    reused = cls()
    reused.system_update()
    reused.T0 = outdoor
    reused.system_update()
    assert _scalars(reused) == _scalars(_solved(cls, T0=outdoor))


@settings(max_examples=40, derandomize=True, deadline=None)
@given(outdoor=st.floats(min_value=-15.0, max_value=45.0))
def test_outdoor_air_heat_direction_follows_mode(outdoor):
    """Cooling heats outdoor air and heating cools it, at any outdoor temperature.

    A reused cooling model used to keep a 42 C outdoor outlet; at 45 C the
    outdoor air then left colder than it entered while receiving heat.
    """
    cooling = AirSourceHeatPump_cooling()
    cooling.system_update()
    cooling.T0 = outdoor
    cooling.system_update()
    assert cooling.T_a_ext_out_K > cooling.T_a_ext_in_K == pytest.approx(outdoor + 273.15)
    assert cooling.T_r_ext_K > cooling.T_a_ext_out_K

    heating = AirSourceHeatPump_heating()
    heating.system_update()
    heating.T0 = outdoor
    heating.system_update()
    assert heating.T_a_ext_out_K < heating.T_a_ext_in_K == pytest.approx(outdoor + 273.15)
    assert heating.T_r_ext_K < heating.T_a_ext_out_K


@pytest.mark.parametrize("cls", MODELS)
def test_inputs_stay_in_celsius_and_kelvin_values_are_derived(cls):
    model = _solved(cls)
    assert math.isclose(model.T0_K, model.T0 + 273.15)
    assert math.isclose(model.T_a_room_K, model.T_a_room + 273.15)
    assert math.isfinite(model.COP)
