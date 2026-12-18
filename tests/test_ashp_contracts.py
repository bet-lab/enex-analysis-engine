"""Physical contracts of the steady air-source heat pump models.

The models take temperatures in degrees Celsius and derive every Kelvin value
and every outlet/refrigerant temperature inside ``system_update``. These tests
pin idempotency and outdoor-temperature consistency.
"""

import math

import pytest
from hypothesis import example, given, settings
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


@pytest.mark.parametrize(("outdoor", "load"), [(-20.0, 20000.0), (-17.0, 20000.0)])
def test_heating_correlation_outside_regime_raises_with_inputs(outdoor, load):
    """At -20 C and 20 kW the heating curve gives COP -0.38 and compressor power -52 kW."""
    model = AirSourceHeatPump_heating()
    model.T0 = outdoor
    model.Q_r_int = load
    with pytest.raises(ValueError, match=r"heating COP") as excinfo:
        model.system_update()
    message = str(excinfo.value)
    assert f"T0={outdoor}" in message
    assert f"Q_r_int={load}" in message


def test_cooling_correlation_with_nonpositive_cop_raises():
    """The cooling EIR temperature term turns negative near -60 C outdoor air."""
    model = AirSourceHeatPump_cooling()
    model.T0 = -60.0
    with pytest.raises(ValueError, match=r"cooling COP"):
        model.system_update()


@pytest.mark.parametrize("cls", MODELS)
def test_cop_above_carnot_limit_raises(cls, monkeypatch):
    """A COP above the refrigerant-temperature Carnot limit would destroy negative exergy."""
    import enex_analysis.enex_engine as engine

    name = "calc_ASHP_cooling_COP" if cls is AirSourceHeatPump_cooling else "calc_ASHP_heating_COP"
    monkeypatch.setattr(engine, name, lambda *args, **kwargs: 1000.0)
    with pytest.raises(ValueError, match=r"Carnot"):
        cls().system_update()


@settings(max_examples=60, derandomize=True, deadline=None)
@given(
    outdoor=st.floats(min_value=-25.0, max_value=45.0),
    load=st.floats(min_value=100.0, max_value=20000.0),
    heating=st.booleans(),
)
@example(outdoor=-20.0, load=20000.0, heating=True)
@example(outdoor=-17.0, load=20000.0, heating=True)
@example(outdoor=45.0, load=20000.0, heating=False)
def test_accepted_operating_points_are_physical(outdoor, load, heating):
    """Every point that does not raise has COP within (1 or 0, Carnot] and positive compressor power."""
    model = AirSourceHeatPump_heating() if heating else AirSourceHeatPump_cooling()
    model.T0 = outdoor
    model.Q_r_int = load
    try:
        model.system_update()
    except ValueError as error:
        assert "COP" in str(error)
        return
    assert model.COP >= 1.0 if heating else model.COP > 0.0
    assert model.E_cmp > 0.0
    assert model.X_c_r >= 0.0


def _air_heat_gain(model: object, unit: str) -> float:
    """Sensible heat gained by the air stream of one unit [W] from its flow and temperatures."""
    from enex_analysis.tmhp.constants import c_a, rho_a

    flow = getattr(model, f"dV_{unit}")
    rise = getattr(model, f"T_a_{unit}_out_K") - getattr(model, f"T_a_{unit}_in_K")
    return c_a * rho_a * flow * rise


@settings(max_examples=60, derandomize=True, deadline=None)
@given(
    outdoor=st.floats(min_value=-10.0, max_value=40.0),
    load=st.floats(min_value=100.0, max_value=20000.0),
    heating=st.booleans(),
)
@example(outdoor=32.0, load=6000.0, heating=False)
@example(outdoor=0.0, load=6000.0, heating=True)
def test_unit_energy_balances_include_fan_heat(outdoor, load, heating):
    """Air enthalpy change equals refrigerant heat plus fan power in each unit.

    Q_r_int is the refrigerant-side (gross coil) heat. The default cooling case
    used to give an indoor air-side heat of -6000 W against -5830.4 W required
    with the fan's heat, about 3 %.
    """
    model = AirSourceHeatPump_heating() if heating else AirSourceHeatPump_cooling()
    model.T0 = outdoor
    model.Q_r_int = load
    model.system_update()
    sign = 1.0 if heating else -1.0  # heat the refrigerant gives to indoor air
    indoor = sign * model.Q_r_int + model.E_fan_int
    outdoor_gain = -sign * model.Q_r_ext + model.E_fan_ext
    assert _air_heat_gain(model, "int") == pytest.approx(indoor, rel=1e-9, abs=1e-6)
    assert _air_heat_gain(model, "ext") == pytest.approx(outdoor_gain, rel=1e-9, abs=1e-6)
    assert model.Q_a_int == pytest.approx(abs(indoor), rel=1e-12)
    assert model.Q_a_ext == pytest.approx(abs(outdoor_gain), rel=1e-12)
    # Refrigerant loop and whole system close as well.
    assert model.Q_r_ext == pytest.approx(model.Q_r_int - sign * model.E_cmp, rel=1e-12)
    assert model.E_tot == model.E_fan_int + model.E_cmp + model.E_fan_ext
    if heating:
        assert model.Q_a_int == pytest.approx(model.Q_a_ext + model.E_tot, rel=1e-9)
    else:
        assert model.Q_a_ext == pytest.approx(model.Q_a_int + model.E_tot, rel=1e-9)
