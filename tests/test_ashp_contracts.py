"""Physical contracts of the steady air-source heat pump models.

The models take temperatures in degrees Celsius and derive every Kelvin value
and every outlet/refrigerant temperature inside ``system_update``. These tests
pin idempotency and outdoor-temperature consistency.
"""

import math
import re
import sys
from decimal import Decimal, getcontext, localcontext
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from enex_analysis.components.fan import Fan
from enex_analysis.enex_engine import AirSourceHeatPump_cooling, AirSourceHeatPump_heating
from enex_analysis.tmhp.constants import c_a, rho_a

MODELS = (AirSourceHeatPump_cooling, AirSourceHeatPump_heating)
# Lowest outdoor temperature [C] with a refrigerant lift in cooling at the
# default room air (20 C) and approach offsets (15 K): -10 C gives none.
COOLING_LIFT_FLOOR = -9.5


def _scalars(model: object) -> dict[str, float]:
    return {k: v for k, v in vars(model).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def _solved(cls: type, *, T0: float | None = None, load: float | None = None) -> Any:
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
    # Cooling needs a refrigerant lift: T0 + 15 > T_a_room - 15, i.e. above -10 C.
    cooling.T0 = cooling_outdoor = max(outdoor, COOLING_LIFT_FLOOR)
    cooling.system_update()
    assert cooling.T_a_ext_out_K > cooling.T_a_ext_in_K == pytest.approx(cooling_outdoor + 273.15)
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


def _air_heat_gain(model: Any, unit: str) -> float:
    """Sensible heat gained by the air stream of one unit [W] from its flow and temperatures."""
    flow = getattr(model, f"dV_{unit}")
    rise = getattr(model, f"T_a_{unit}_out_K") - getattr(model, f"T_a_{unit}_in_K")
    return float(c_a * rho_a * flow * rise)


@settings(max_examples=60, derandomize=True, deadline=None)
@given(
    outdoor=st.floats(min_value=COOLING_LIFT_FLOOR, max_value=40.0),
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


def _component_entropy_generation(model: Any, heating: bool) -> dict[str, float]:
    """Entropy generation [W/K] of each control volume from its boundary flows."""
    from enex_analysis.tmhp.constants import c_a, rho_a

    m = model  # short alias, attributes only
    g_int = c_a * rho_a * m.dV_int * math.log(m.T_a_int_out_K / m.T_a_int_in_K)
    g_ext = c_a * rho_a * m.dV_ext * math.log(m.T_a_ext_out_K / m.T_a_ext_in_K)
    if heating:
        s_int = g_int - m.Q_r_int / m.T_r_int_K
        s_r = m.Q_r_int / m.T_r_int_K - m.Q_r_ext / m.T_r_ext_K
        s_ext = g_ext + m.Q_r_ext / m.T_r_ext_K
    else:
        s_int = g_int + m.Q_r_int / m.T_r_int_K
        s_r = m.Q_r_ext / m.T_r_ext_K - m.Q_r_int / m.T_r_int_K
        s_ext = g_ext - m.Q_r_ext / m.T_r_ext_K
    # Exhaust air at T_a_ext_out relaxes to T0 in the environment.
    q_exh = c_a * rho_a * m.dV_ext * (m.T_a_ext_out_K - m.T0_K)
    s_exh = q_exh / m.T0_K - g_ext
    return {"X_c_int": s_int, "X_c_r": s_r, "X_c_ext": s_ext, "X_c_exh": s_exh}


@settings(max_examples=60, derandomize=True, deadline=None)
@given(
    outdoor=st.floats(min_value=COOLING_LIFT_FLOOR, max_value=40.0),
    load=st.floats(min_value=100.0, max_value=20000.0),
    heating=st.booleans(),
)
@example(outdoor=32.0, load=6000.0, heating=False)
@example(outdoor=0.0, load=6000.0, heating=True)
def test_exergy_destruction_is_nonnegative_and_equals_t0_sgen(outdoor, load, heating):
    """Each component destroys T0*Sgen >= 0 and the parts add up to the total X_c.

    Cooling X_c used to exceed the component sum by the outdoor exhaust-air
    exergy (124.60 W in the default case); it is now its own component.
    """
    model = AirSourceHeatPump_heating() if heating else AirSourceHeatPump_cooling()
    model.T0 = outdoor
    model.Q_r_int = load
    model.system_update()
    generation = _component_entropy_generation(model, heating)
    for name, s_gen in generation.items():
        destruction = getattr(model, name)
        assert destruction >= -1e-9
        assert destruction == pytest.approx(model.T0_K * s_gen, rel=1e-7, abs=1e-6)
    parts = sum(getattr(model, name) for name in generation)
    assert model.X_c == pytest.approx(parts, rel=1e-12, abs=1e-9)
    assert model.X_in == pytest.approx(model.X_out + model.X_c, rel=1e-12)


@pytest.mark.parametrize("cls", MODELS)
def test_exergy_balance_dictionary_closes_with_inlet_air_as_input(cls):
    """Inlet air sat on the output side, leaving a -2*X_inlet residual (-290.79 W default cooling)."""
    model = _solved(cls)
    balance = model.exergy_balance
    assert "$X_{a,int,in}$" in balance["internal unit"]["in"]
    assert "$X_{a,int,in}$" not in balance["internal unit"]["out"]
    assert "$X_{a,ext,in}$" in balance["external unit"]["in"]
    assert "$X_{a,ext,in}$" not in balance["external unit"]["out"]
    for name, ledger in balance.items():
        residual = sum(ledger["in"].values()) - sum(ledger["con"].values()) - sum(ledger["out"].values())
        assert residual == pytest.approx(0.0, abs=1e-9), name
    destroyed = sum(v for ledger in balance.values() for v in ledger["con"].values())
    assert destroyed == pytest.approx(model.X_c, rel=1e-12)


@pytest.mark.parametrize("cls", MODELS)
def test_off_state_is_all_zero_and_finite(cls):
    """Off: every output is 0, except the efficiency, which has no input and is NaN (#17)."""
    model = _solved(cls, load=0.0)
    assert model.hp_is_on is False
    for name in ("E_cmp", "E_fan_int", "E_fan_ext", "E_tot", "Q_r_ext", "Q_a_int", "Q_a_ext", "dV_int", "dV_ext"):
        assert getattr(model, name) == 0.0, name
    for name in ("X_in", "X_out", "X_c", "X_c_int", "X_c_r", "X_c_ext", "X_c_exh", "COP", "COP_sys"):
        assert getattr(model, name) == 0.0, name
    assert math.isnan(model.X_eff)
    values = [v for ledger in model.exergy_balance.values() for part in ledger.values() for v in part.values()]
    assert values
    assert all(v == 0.0 for v in values)


@pytest.mark.parametrize("cls", MODELS)
def test_negative_load_is_rejected(cls):
    with pytest.raises(ValueError, match="Q_r_int"):
        _solved(cls, load=-500.0)


def test_cooling_flow_near_fan_maximum_is_solved_from_the_energy_balance():
    """Fan heat lowers the indoor flow below the fan's 3.0 m3/s catalog maximum.

    At 18 528.43 W and a 5 K indoor air drop the flow without fan heat would be
    3.01 m3/s; the balanced flow is about 2.85 m3/s and must not be rejected.
    """
    model = AirSourceHeatPump_cooling()
    model.Q_r_int = 18528.43
    model.dT_a_int = 5.0
    model.system_update()
    assert model.dV_int < max(model.fan_int["flow rate"])
    assert _air_heat_gain(model, "int") == pytest.approx(-model.Q_r_int + model.E_fan_int, rel=1e-9)


def test_flow_beyond_the_fan_catalog_is_rejected():
    """A balanced flow above the catalog maximum has no valid fan curve."""
    model = AirSourceHeatPump_heating()
    model.Q_r_int = 18528.43
    model.dT_a_int = 5.0
    with pytest.raises(ValueError, match="flow"):
        model.system_update()


def test_heating_flow_is_found_when_fan_heat_outgrows_the_air_capacity_at_maximum_flow():
    # At a 0.3 K indoor air rise the fan heat grows faster than c*rho*dT*dV, so
    # the balance residual peaks inside the catalog range and falls again at the
    # maximum flow; a 100 W operating point is still met inside the range.
    model = AirSourceHeatPump_heating()
    model.Q_r_int = 100.0
    model.dT_a_int = 0.3
    model.system_update()
    assert 0.0 < model.dV_int < max(model.fan_int["flow rate"])
    assert _air_heat_gain(model, "int") == pytest.approx(model.Q_r_int + model.E_fan_int, rel=1e-9)
    # The lowest balancing flow is reported (least fan power).
    capacity = c_a * rho_a * model.dT_a_int
    for dV in [model.dV_int * k / 50 for k in range(1, 50)]:
        assert capacity * dV < model.Q_r_int + Fan().get_power(model.fan_int, dV)


@pytest.mark.parametrize(
    ("unit", "dT_air", "coil_heat"), [("int", 0.3, 91.578), ("ext", 0.6, 266.539), ("ext", 1.0, 573.502)]
)
def test_lowest_balancing_flow_is_found_in_a_narrow_window(unit: str, dT_air: float, coil_heat: float):
    # Just below the q_min kink the residual c*rho*dT*dV - Q - E_fan(dV) rises
    # above zero only in a narrow flow window; that window is the operating
    # point, not the larger flow where the residual crosses zero again.
    from enex_analysis.enex_engine import _air_flow_with_fan_heat

    fan = getattr(AirSourceHeatPump_heating(), f"fan_{unit}")
    dV, E_fan = _air_flow_with_fan_heat(fan, coil_heat, dT_air, unit)
    capacity = c_a * rho_a * dT_air
    flows = [max(fan["flow rate"]) * k / 20000 for k in range(20001)]
    lowest = next(q for q in flows if capacity * q >= coil_heat + Fan().get_power(fan, q))
    assert dV == pytest.approx(lowest, abs=2 * flows[1])
    assert capacity * dV == pytest.approx(coil_heat + E_fan, rel=1e-9)


# Heating at T0 = -35 C and this load gives exactly COP = 1 from the correlation.
COP_ONE_OUTDOOR = -35.0
COP_ONE_LOAD = 7829.0179185593


def _assert_cop_one_heating(model: Any) -> None:
    """Hand values at COP = 1: compressor work equals the indoor coil heat."""
    assert model.COP == 1.0
    assert model.E_cmp == model.Q_r_int
    assert model.Q_r_ext == 0.0
    # The outdoor coil carries no heat, so the outdoor unit moves no air.
    assert model.dV_ext == 0.0
    assert model.E_fan_ext == 0.0
    assert model.Q_a_ext == 0.0
    assert model.E_tot == model.E_cmp + model.E_fan_int
    # The indoor unit still runs and its air carries coil heat plus fan heat.
    assert model.dV_int > 0.0
    assert _air_heat_gain(model, "int") == pytest.approx(model.Q_r_int + model.E_fan_int, rel=1e-9)
    # All electricity ends up as room heat.
    assert model.Q_a_int == pytest.approx(model.E_tot, rel=1e-12)
    # Refrigerant loop destroys E_cmp - Q*(1 - T0/T_r_int) = Q*T0/T_r_int.
    assert model.X_c_r == pytest.approx(model.Q_r_int * model.T0_K / model.T_r_int_K, rel=1e-12)
    for name in ("X_r_ext", "X_c_ext", "X_c_exh", "X_a_ext_in", "X_a_ext_out"):
        assert getattr(model, name) == 0.0, name
    for name, ledger in model.exergy_balance.items():
        residual = sum(ledger["in"].values()) - sum(ledger["con"].values()) - sum(ledger["out"].values())
        assert residual == pytest.approx(0.0, abs=1e-9 * model.Q_r_int), name
    assert model.X_in == pytest.approx(model.X_out + model.X_c, rel=1e-12)


def test_heating_correlation_at_cop_one_runs_with_an_idle_outdoor_unit():
    """COP = 1 is the physical floor, not an error.

    The outdoor flow solver used to raise "fan heat 0 W cancels the coil heat
    -0 W", and the simulation worker returned E_tot = 0 for this point.
    """
    from enex_analysis.simulation_runner import simulate_ashp_step

    _assert_cop_one_heating(_solved(AirSourceHeatPump_heating, T0=COP_ONE_OUTDOOR, load=COP_ONE_LOAD))
    row = simulate_ashp_step((0, -COP_ONE_LOAD, COP_ONE_OUTDOOR))
    assert "Error" not in row
    assert row["E_tot"] == row["E_cmp"] + row["E_fan_int"] > 0.0


def test_heating_cop_exactly_one_is_accepted(monkeypatch):
    import enex_analysis.enex_engine as engine

    monkeypatch.setattr(engine, "calc_ASHP_heating_COP", lambda *args, **kwargs: 1.0)
    _assert_cop_one_heating(_solved(AirSourceHeatPump_heating))


def _exact_carnot(model: Any) -> Fraction:
    """The exact Carnot COP of the inputs: the indoor refrigerant's kelvin value over the lift, each the exact sum of
    the inputs (with the float64 constant 273.15 of ``C2K``)."""
    heating = isinstance(model, AirSourceHeatPump_heating)
    room, T0 = Fraction(model.T_a_room), Fraction(model.T0)
    offset = Fraction(model.dT_r_int) if heating else -Fraction(model.dT_r_int)
    lift = (room - T0 if heating else T0 - room) + Fraction(model.dT_r_int) + Fraction(model.dT_r_ext)
    return (room + offset + Fraction(273.15)) / lift


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("exact", [True, False], ids=["limit is a float64", "limit between two floats"])
def test_a_cop_at_or_below_the_exact_carnot_cop_is_accepted(cls, exact, monkeypatch):
    """A COP equal to the exact Carnot COP of the inputs is a reversible refrigerant loop, ``E_cmp = Q*lift/T_r_int``
    with no destruction in the loop.  With a lift of 64 K (``dT_r_ext`` 37 K in cooling, 29 K in heating) the exact
    limit is a float64 and that COP is accepted; with the default offsets it lies between two floats, the lower is
    accepted.  The next float above is rejected either way: the comparison is exact, not of a rounded quotient."""
    import enex_analysis.enex_engine as engine

    heating = cls is AirSourceHeatPump_heating
    inputs = {"dT_r_ext": 29.0 if heating else 37.0} if exact else {}
    limit = _exact_carnot(_model(cls, inputs))
    cop = float(limit)
    if not exact:
        assert Fraction(cop) != limit
        cop = cop if Fraction(cop) < limit else math.nextafter(cop, 0.0)
    assert (Fraction(cop) == limit) is exact
    name = "calc_ASHP_heating_COP" if heating else "calc_ASHP_cooling_COP"
    monkeypatch.setattr(engine, name, lambda *args, **kwargs: cop)
    model = _model(cls, inputs)
    model.system_update()
    assert cop == model.COP
    lift = (model.T_r_int_K - model.T_r_ext_K) if heating else (model.T_r_ext_K - model.T_r_int_K)
    assert model.E_cmp == pytest.approx(model.Q_r_int * lift / model.T_r_int_K, rel=1e-12)
    assert model.X_c_r == pytest.approx(0.0, abs=1e-9 * model.Q_r_int)
    above = math.nextafter(cop, math.inf)
    monkeypatch.setattr(engine, name, lambda *args, **kwargs: above)
    with pytest.raises(ValueError, match=re.escape(f"{'heating' if heating else 'cooling'} COP {above!r} exceeds")):
        _model(cls, inputs).system_update()


@pytest.mark.parametrize("outdoor", [-38.0, np.float64(-38.0)])
def test_cooling_correlation_singularity_is_rejected(outdoor):
    """EIR_by_T = 0.38 + 0.02*0 + 0.01*(-38) vanishes at a 0 C indoor outlet and -38 C outdoor air.

    Python floats raised ZeroDivisionError; NumPy floats gave COP = inf and
    E_cmp = 0.
    """
    model = AirSourceHeatPump_cooling()
    model.T_a_room = 10.0
    model.T0 = outdoor
    with pytest.raises(ValueError, match="denominator vanishes"):
        model.system_update()


@pytest.mark.parametrize("cls", MODELS)
def test_no_refrigerant_temperature_lift_is_rejected(cls, monkeypatch):
    """Without lift the Carnot COP is undefined; a finite correlation COP is not enough.

    Cooling at -58 C outdoor and 20 C room air used to give COP 2.7e16.
    """
    import enex_analysis.enex_engine as engine

    model = cls()
    if cls is AirSourceHeatPump_cooling:
        model.T0 = np.float64(-58.0)  # outdoor refrigerant -43 C, indoor 5 C
    else:
        monkeypatch.setattr(engine, "calc_ASHP_heating_COP", lambda *args, **kwargs: 3.0)
        model.T0 = 50.0  # outdoor refrigerant 35 C, indoor 35 C
    with pytest.raises(ValueError, match="no (cooling|heating) temperature lift"):
        model.system_update()


# --- Numeric input types: one result for every real type of equal value ---------------------

# Each scenario's inputs are exactly representable in float16, float32 and float64, except the
# offsets 0.05 and 0.3, which NumPy rounds to a different value per type; the reference always
# uses the Python float of the value the NumPy scalar actually holds.
SCENARIOS = (
    (AirSourceHeatPump_heating, {"T0": 0.0, "Q_r_int": 100.0, "dT_a_ext": 0.05}),
    (AirSourceHeatPump_heating, {"T0": 0.0, "Q_r_int": 100.0, "dT_a_ext": 1.0}),
    (AirSourceHeatPump_heating, {"T0": 2.0, "T_a_room": 21.0, "Q_r_int": 4000.0, "dT_a_ext": 0.3}),
    (AirSourceHeatPump_cooling, {"T0": 30.0, "T_a_room": 22.0, "Q_r_int": 3000.0, "COP_ref": 3.0}),
    (AirSourceHeatPump_cooling, {"T0": 8.0, "Q_r_int": 200.0, "dT_a_ext": 1.0}),
)
NUMPY_TYPES = (np.float16, np.float32, np.float64)


def _model(cls: type, params: dict) -> Any:
    model = cls()
    vars(model).update(params)
    return model


@pytest.mark.parametrize(("cls", "params"), SCENARIOS)
@pytest.mark.parametrize("kind", NUMPY_TYPES, ids=lambda kind: kind.__name__)
def test_numpy_inputs_give_the_result_of_python_floats_of_equal_value(cls, params, kind):
    """Mixed precision used to change the answer: ``np.float16(0)`` with a 1 K offset gave
    X_c_exh = -4.72 W (+0.134 W for Python floats) because NumPy scalars keep their narrow type
    through the whole calculation.  Inputs are converted to Python ``float`` on entry.
    """
    narrow = {name: kind(value) for name, value in params.items()}
    exact = {name: float(value) for name, value in narrow.items()}
    reference = _model(cls, exact)
    reference.system_update()
    model = _model(cls, narrow)
    model.system_update()
    assert _scalars(model) == _scalars(reference)
    assert model.exergy_balance == reference.exergy_balance
    for name in exact:
        assert type(getattr(model, name)) is float, name


@pytest.mark.parametrize(
    ("cls", "params"),
    [
        (AirSourceHeatPump_heating, {"T0": np.float32(50), "T_a_room": np.float64(20)}),
        (AirSourceHeatPump_heating, {"T0": np.float64(50), "T_a_room": np.float32(20)}),
        (AirSourceHeatPump_cooling, {"T0": np.float64(-10), "T_a_room": np.float32(20)}),
        (AirSourceHeatPump_cooling, {"T0": np.float32(-10), "T_a_room": np.float64(20)}),
        (AirSourceHeatPump_cooling, {"T0": np.float16(-10), "T_a_room": np.float16(20)}),
        (AirSourceHeatPump_cooling, {"T0": -10, "T_a_room": 20}),
    ],
)
def test_lift_free_points_are_rejected_for_every_numeric_type(cls, params):
    """Refrigerant temperatures of 35/35 C (heating) and 5/5 C (cooling) have no lift.

    The lift used to be decided on Kelvin values converted at different precisions, so
    ``np.float32(20)`` with ``np.float64(-10)`` left a 1e-15 K residue and returned COP 6.35.
    """
    model = _model(cls, params)
    with pytest.raises(ValueError, match="no (cooling|heating) temperature lift"):
        model.system_update()


@pytest.mark.parametrize(
    ("cls", "outdoor"),
    [
        (AirSourceHeatPump_cooling, math.nextafter(-10.0, 0.0)),
        (AirSourceHeatPump_heating, math.nextafter(50.0, 0.0)),
    ],
)
def test_a_one_ulp_positive_lift_is_computed(cls, outdoor):
    """The lift is the difference of the Celsius refrigerant temperatures: 1.8e-15 K is still a lift.

    The Kelvin difference rounded this to a rejected 0 (cooling, T0 = nextafter(-10, 0)).
    """
    model = _model(cls, {"T0": outdoor})
    model.system_update()
    lift = (model.T_r_ext - model.T_r_int) if cls is AirSourceHeatPump_cooling else (model.T_r_int - model.T_r_ext)
    assert 0.0 < lift < 1e-13
    assert math.isfinite(model.COP) and model.COP > 0
    assert model.E_cmp == pytest.approx(model.Q_r_int / model.COP, rel=1e-12)
    assert model.X_c >= 0.0


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("bad", ["20", None, True, 1j, np.array([20.0]), [20.0]])
def test_non_real_inputs_raise_type_error(cls, bad):
    model = cls()
    model.T_a_room = bad
    with pytest.raises(TypeError, match="T_a_room"):
        model.system_update()


def _decimal_air_exergy_destruction(dV: float, delta: float, T0_C: float) -> float:
    """c*rho*dV*T0*(x - ln(1 + x)) with x = delta/T0, in 60-digit Decimal arithmetic."""
    getcontext().prec = 60
    T0 = Decimal(T0_C) + Decimal("273.15")
    x = Decimal(delta) / T0
    return float(Decimal(c_a) * Decimal(rho_a) * Decimal(dV) * T0 * (x - (1 + x).ln()))


@pytest.mark.parametrize("kind", [float, np.float16, np.float32, np.float64], ids=lambda kind: kind.__name__)
@pytest.mark.parametrize("dT_a_ext", [0.05, 0.3, 1.0])
def test_exhaust_mixing_destruction_is_positive_and_matches_the_log1p_value(kind, dT_a_ext):
    """Small air temperature changes lost every digit: X_c_exh = -0.000250 W instead of +0.00219 W.

    The old form ``(T - T0) - T0*log(T/T0)`` subtracts two numbers of 0.05 K / 273 K relative size;
    ``x - log1p(x)`` with ``x = (T - T0)/T0`` keeps them.
    """
    model = _model(AirSourceHeatPump_heating, {"T0": kind(0), "Q_r_int": 100.0, "dT_a_ext": kind(dT_a_ext)})
    model.system_update()
    assert model.X_c_exh > 0.0
    expected = _decimal_air_exergy_destruction(model.dV_ext, -model.dT_a_ext, 0.0)
    assert model.X_c_exh == pytest.approx(expected, rel=1e-9)
    assert model.X_c == pytest.approx(model.X_c_int + model.X_c_r + model.X_c_ext + model.X_c_exh, abs=1e-9, rel=1e-9)


@settings(max_examples=40, derandomize=True, deadline=None)
@given(
    outdoor=st.floats(min_value=-25.0, max_value=40.0),
    load=st.floats(min_value=1.0, max_value=20000.0),
    dT_ext=st.sampled_from([0.02, 0.05, 0.1, 0.5, 2.0, 10.0]),
    heating=st.booleans(),
)
def test_exhaust_mixing_destruction_is_never_negative_and_the_ledger_closes(outdoor, load, dT_ext, heating):
    cls = AirSourceHeatPump_heating if heating else AirSourceHeatPump_cooling
    model = _model(cls, {"T0": outdoor, "Q_r_int": load, "dT_a_ext": dT_ext})
    try:
        model.system_update()
    except ValueError:
        return  # outside the correlation, the fan catalog or the lift limit
    assert model.X_c_exh >= 0.0
    scale = max(model.E_tot, 1.0)
    assert model.X_c == pytest.approx(
        model.X_c_int + model.X_c_r + model.X_c_ext + model.X_c_exh, abs=1e-9 * scale, rel=1e-9
    )


def test_cooling_cop_of_exactly_zero_is_rejected():
    """A correlation COP of exactly 0 means infinite compressor power.  ``COP_ref = 0`` is now rejected by name
    before the correlation; the smallest positive ``COP_ref`` still reaches it and underflows to a COP of 0."""
    model = AirSourceHeatPump_cooling()
    model.COP_ref = 5e-324
    with pytest.raises(ValueError, match=r"cooling COP 0 .*not physical"):
        model.system_update()


@pytest.mark.parametrize(
    ("room", "outdoor", "cop_ref"),
    [
        (-15.0, 0.0, -0.5),
        (-25.0, 5.0, -1.0),
        (20.0, 32.0, 0.0),
        (20.0, 32.0, -4.0),
        (20.0, 32.0, -5e-324),
        (10.0, -38.0, -1.0),  # the correlation's own denominator vanishes here
    ],
)
def test_a_rated_cooling_cop_that_is_not_positive_is_rejected_by_name(room, outdoor, cop_ref, monkeypatch):
    """The correlation is ``PLR * COP_ref / (EIR_by_T * EIR_by_PLR)`` and ``EIR_by_T`` is negative for a cold indoor
    outlet: a negative ``COP_ref`` and a negative temperature factor cancel.  Room -15 C, outdoor 0 C, 6000 W and
    ``COP_ref = -0.5`` returned COP 3.177 and 1888.32 W of compressor power, below the Carnot limit 5.40, and room
    -25 C, outdoor 5 C, ``COP_ref = -1`` returned COP 2.824, both as successes."""
    import enex_analysis.enex_engine as engine

    calls = []
    correlation = engine.calc_ASHP_cooling_COP

    def spy(*args, **kwargs):
        calls.append(args)
        return correlation(*args, **kwargs)

    monkeypatch.setattr(engine, "calc_ASHP_cooling_COP", spy)
    model = _model(AirSourceHeatPump_cooling, {"T_a_room": room, "T0": outdoor, "Q_r_int": 6000.0, "COP_ref": cop_ref})
    with pytest.raises(ValueError, match=rf"COP_ref={cop_ref!r} is not a positive rated cooling COP"):
        model.system_update()
    assert calls == []  # rejected before the correlation used it
    assert not hasattr(model, "COP")


@pytest.mark.parametrize("cop_ref", [math.inf, -math.inf, math.nan])
def test_non_finite_correlation_cop_is_rejected(cop_ref):
    """A non-finite reference COP gives a non-finite correlation COP; NaN would pass ``cop > carnot``."""
    model = AirSourceHeatPump_cooling()
    model.COP_ref = cop_ref
    with pytest.raises(ValueError, match="non-finite COP"):
        model.system_update()


# --- Non-finite operating points are rejected, never returned as successful rows --------------

NON_FINITE = [math.inf, -math.inf, math.nan]
# COP_ref is checked by the COP guard (test_non_finite_correlation_cop_is_rejected), with its own message.
_SCALAR_NAMES = sorted(
    (set(AirSourceHeatPump_cooling._SCALAR_INPUTS) | set(AirSourceHeatPump_heating._SCALAR_INPUTS)) - {"COP_ref"}
)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("load", [0.0, 6000.0], ids=["off", "on"])
@pytest.mark.parametrize("bad", NON_FINITE, ids=repr)
@pytest.mark.parametrize("name", _SCALAR_NAMES)
def test_a_non_finite_input_raises_value_error_naming_it(cls, name, bad, load):
    """``(0, 0, inf)`` returned an Off row with NaN ``X_c``, and ``Q_r_int = inf`` a Cooling row with infinite
    electricity and zero indoor flow, both without an error.  The check comes before the Off branch."""
    model = cls()
    model.Q_r_int = load
    setattr(model, name, bad)
    with pytest.raises(ValueError, match=rf"{name} must be finite"):
        model.system_update()


@pytest.mark.parametrize("cls", MODELS)
def test_a_non_finite_input_is_rejected_before_any_state_is_written(cls):
    model = cls()
    model.T0 = math.inf
    with pytest.raises(ValueError, match="finite"):
        model.system_update()
    assert not hasattr(model, "X_c")
    assert not hasattr(model, "E_tot")


@pytest.mark.parametrize("cls", MODELS)
def test_a_numpy_non_finite_input_is_rejected_too(cls):
    model = cls()
    model.Q_r_int = np.float32("inf")
    with pytest.raises(ValueError, match="Q_r_int must be finite"):
        model.system_update()


# --- Rated capacity and the reference COP ----------------------------------------------------


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("load", [0.0, 6000.0], ids=["off", "on"])
@pytest.mark.parametrize("capacity", [-20000.0, -1.0, 0.0])
def test_a_rated_capacity_that_is_not_positive_is_rejected(cls, load, capacity):
    """``Q_r_max = -20000`` W gave a part-load ratio below 0.2, which the correlation clamps to 0.2: cooling COP
    2.69 and heating COP 3.77 without an error.  Zero divided by zero inside the correlation."""
    model = cls()
    model.Q_r_int = load
    model.Q_r_max = capacity
    with pytest.raises(ValueError, match=r"Q_r_max=.* must be a positive rated capacity"):
        model.system_update()


@pytest.mark.parametrize("cop_ref", [math.inf, -math.inf, math.nan])
def test_a_non_finite_reference_cop_is_named_not_blamed_on_the_denominator(cop_ref):
    """The message said "its denominator vanishes" where the denominator was 0.90 * 0.36125."""
    model = AirSourceHeatPump_cooling()
    model.COP_ref = cop_ref
    with pytest.raises(ValueError, match=r"non-finite COP .* because COP_ref=") as raised:
        model.system_update()
    assert "denominator" not in str(raised.value)


@pytest.mark.parametrize("cop_ref", [math.inf, -math.inf, math.nan, 0.0, -1.0])
def test_reference_cop_is_not_checked_while_the_unit_is_off(cop_ref):
    """Off never evaluates the COP correlation, so ``COP_ref`` is not used and not checked there."""
    model = AirSourceHeatPump_cooling()
    model.Q_r_int = 0.0
    model.COP_ref = cop_ref
    model.system_update()
    assert model.COP == 0.0
    assert model.X_c == 0.0
    # Off neither uses nor resets the rated COP: -1 stays -1 and NaN stays NaN.
    assert model.COP_ref == cop_ref or (math.isnan(cop_ref) and math.isnan(model.COP_ref))


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("outdoor", [1e20, 1e200])
def test_off_at_a_large_finite_temperature_is_all_zero(cls, outdoor):
    """With zero flow ``(T - T0)/T0_K`` rounded to -1 for room air at ``T0 = 1e20`` C and ``log1p(-1)`` raised "math
    domain error", so the runner returned an error row instead of Off.  A stream with no flow carries no exergy;
    this is a finite input, separate from the NaN and infinite ones rejected above."""
    model = _solved(cls, T0=outdoor, load=0.0)
    for name in ("X_a_int_in", "X_a_int_out", "X_a_ext_in", "X_a_ext_out", "X_in", "X_out", "X_c"):
        assert getattr(model, name) == 0.0, name
    assert math.isnan(model.X_eff)  # no exergy input, no efficiency (#17)
    values = [v for ledger in model.exergy_balance.values() for part in ledger.values() for v in part.values()]
    assert all(v == 0.0 for v in values)


@pytest.mark.parametrize("outdoor", [1e20, 1e200])
def test_the_runner_returns_an_off_row_at_a_large_finite_temperature(outdoor):
    from enex_analysis.simulation_runner import simulate_ashp_step

    row = simulate_ashp_step((0, 0.0, outdoor))
    assert row["Mode"] == "Off"
    assert "Error" not in row
    assert row["E_tot"] == 0.0
    assert row["X_in_tot"] == row["X_out_tot"] == 0.0


# --- Finite inputs whose derived values float64 cannot represent ---------------------------------


@pytest.mark.parametrize("load", [0.0, 6000.0], ids=["off", "on"])
@pytest.mark.parametrize(
    ("cls", "params", "derived"),
    [
        (AirSourceHeatPump_cooling, {"T0": 1e308, "dT_a_ext": 9e307, "dT_r_ext": 1e308}, "T_a_ext_out = inf"),
        (AirSourceHeatPump_cooling, {"T0": 1e308, "dT_r_ext": 1e308}, "T_r_ext = inf"),
        # Heating subtracts the offset: a negative overflow, named before the absolute-zero check.
        (AirSourceHeatPump_heating, {"T0": -1e308, "dT_r_ext": 1e308}, "T_r_ext = -inf"),
        (AirSourceHeatPump_heating, {"T_a_room": 1e308, "dT_a_int": 9e307, "dT_r_int": 1e308}, "T_a_int_out = inf"),
        (AirSourceHeatPump_heating, {"T_a_room": 1e308, "dT_r_int": 1e308}, "T_r_int = inf"),
    ],
)
def test_a_derived_temperature_that_overflows_is_rejected_naming_it(cls, params, derived, load):
    """Cooling Off with ``T0 = 1e308`` C, ``dT_a_ext = 9e307`` K and ``dT_r_ext = 1e308`` K returned an Off row whose
    outdoor outlet and refrigerant temperatures and their Kelvin values were infinite: the lowest-temperature check
    cannot see a positive overflow."""
    model = _model(cls, {**params, "Q_r_int": load})
    with pytest.raises(ValueError, match=rf"derived temperature {derived} °C .* is not finite for ") as raised:
        model.system_update()
    assert "absolute temperatures must be positive" not in str(raised.value)
    named = derived.split(" = ")[0]
    for item in {
        "T_a_int_out": ("T_a_room", "dT_a_int"),
        "T_r_int": ("T_a_room", "dT_r_int"),
        "T_a_ext_out": ("T0", "dT_a_ext"),
        "T_r_ext": ("T0", "dT_r_ext"),
    }[named]:
        assert f"{item}={getattr(model, item)}" in str(raised.value)
    assert not hasattr(model, "X_c")


_DESTRUCTIONS = ("X_c_int", "X_c_r", "X_c_ext", "X_c_exh", "X_c")

# Unit roundoff of float64 and the relative factor 16*eps of the air-flow balance bound.
U = 2.0**-53
BALANCE_TOLERANCE = 2.0**-48
# The model's own roundings of X_out, X_in and their quotient, on top of the derived bound: observed up to about
# 3.73*u (absolute) from the exact efficiency at the model's flow, fan powers and COP.  An allowance for the tests, not
# a derived bound.
ROUNDING_ALLOWANCE = Fraction(8, 2**53)


def _air_heat(model: Any) -> Fraction:
    """The heat the indoor air must carry, exactly: ``Q_r_int - E_fan_int`` (cooling) or ``Q_r_int + E_fan_int``."""
    fan = Fraction(model.E_fan_int)
    return Fraction(model.Q_r_int) + (fan if isinstance(model, AirSourceHeatPump_heating) else -fan)


def _exact_balance_residual(model: Any) -> Fraction:
    """``t = |c_a*rho_a*dT_a_int*dV_int - (Q_r_int -/+ E_fan_int)|``, the exact residual of the indoor air-flow balance
    at the model's float flow and fan power."""
    carried = Fraction(c_a) * Fraction(rho_a) * Fraction(model.dT_a_int) * Fraction(model.dV_int)
    return abs(carried - _air_heat(model))


def _float_tolerance(model: Any) -> float:
    """The float tolerance the solver holds the indoor balance to: ``2**-48`` times the float sum of the load, the fan
    power and the carried heat ``fl(fl(fl(c_a*rho_a)*dT)*dV)``, or, where that sum overflows float64, the sum of the
    three terms each scaled by ``2**-48`` first, as the solver does."""
    load, fan, flow = float(model.Q_r_int), float(model.E_fan_int), float(model.dV_int)
    capacity: float = c_a * rho_a * float(model.dT_a_int)
    terms = load + fan + capacity * flow
    if math.isfinite(terms):
        return BALANCE_TOLERANCE * terms
    return BALANCE_TOLERANCE * load + BALANCE_TOLERANCE * fan + (BALANCE_TOLERANCE * capacity) * flow


def _residual_bound(model: Any) -> Fraction:
    """An upper bound on :func:`_exact_balance_residual` from what the solver checked.

    The solver holds the float residual ``fl(fl(fl(c_a*rho_a)*dT)*dV) - fl(Q_r_int -/+ E_fan_int)`` to the float
    tolerance ``tol`` of :func:`_float_tolerance`.  The exact residual differs from it by the roundings of that
    evaluation: the subtraction (relative ``u``, exact where its result is subnormal), the three products of the
    carried heat (``gamma_3 = 3u/(1 - 3u)`` of it, plus at most 6.01 half subnormal spacings that a subnormal
    ``fl(c_a*rho_a)*dT`` carries through ``dV <= 5`` m3/s and the last product) and the air heat (relative ``u``).  So
    ``t <= tol/(1 - u) + gamma_3*carried + u*|Q_a|/(1 - u) + 7*2**-1075``, at most ``1.126*tol + 2**-1072`` W, also
    where ``tol`` is the sum of scaled terms."""
    tolerance = Fraction(_float_tolerance(model))
    exact_carried = Fraction(c_a) * Fraction(rho_a) * Fraction(model.dT_a_int) * Fraction(model.dV_int)
    u = Fraction(U)
    return (
        tolerance / (1 - u)
        + 3 * u / (1 - 3 * u) * exact_carried
        + u * abs(_air_heat(model)) / (1 - u)
        + 7 * Fraction(1, 2**1075)
    )


def _excess_bound(model: Any) -> Fraction:
    """The derived bound on ``X_eff - 1`` at a COP at or below the exact Carnot COP: ``t/Q_r_int``.

    In exact arithmetic at the model's flow, fan powers and COP, the indoor air carries at most ``Q_r_int -/+ E_fan_int
    + t`` (cooling/heating), its exergy gain per unit heat is at most ``1/COP_Carnot = lift/T_r_int_K`` (the air stays
    between its inlet and the indoor refrigerant, the outdoor refrigerant beyond the dead state), and ``X_in >= Q_r_int/COP
    + E_fan_int >= Q_r_int/COP_Carnot + E_fan_int``.  The fan heat cancels: ``X_out - X_in <= t/COP_Carnot`` (heating
    needs ``COP_Carnot >= 1``, which ``COP >= 1`` gives), so ``X_eff <= 1 + t/Q_r_int`` and ``-X_c <=
    (t/Q_r_int)*X_in``, with ``t`` bounded by :func:`_residual_bound`.  The model's own roundings come on top
    (``ROUNDING_ALLOWANCE``)."""
    return _residual_bound(model) / Fraction(model.Q_r_int)


@pytest.mark.parametrize(
    ("T0", "expected"),
    [
        (
            2e17,
            {
                "X_out": 69.41526170082018,
                "X_eff": 0.8403758883243497,
                "X_c_int": 2.488387409372168,
                "X_c": 13.184992144193531,
            },
        ),
        (1e17, {"X_out": 34.707630850410084, "X_eff": 0.8403778252997426}),
    ],
    ids=["T0=2e17", "T0=1e17"],
)
def test_air_far_below_the_dead_state_takes_the_log_of_the_temperature_ratio(T0, expected):
    """Cooling at ``T0 = 2e17`` C and ``Q_r_int = 1e-13`` W carries 20 C and 10 C room air with
    ``x = (T - T0)/T0_K`` of -0.9999999999999984 and -0.9999999999999986: ``1 + x`` kept two significant digits of
    the temperature ratio, and the run returned ``X_eff = 1.794`` with ``X_c = -65.6`` W (at ``T0 = 1e17`` C both
    ``x`` rounded alike and ``X_out = X_eff = 0``).  The expected values are the same air exergy evaluated with
    80-digit Decimals at the model's flow and powers, ``c_a*rho_a*dV*[D - T0_K*ln(T_out_K/T_in_K)]`` with the offset
    ``D = -10`` K (the stored outlet is exactly 10 K below the inlet here)."""
    model = _model(AirSourceHeatPump_cooling, {"T0": T0, "Q_r_int": 1e-13})
    model.system_update()
    for name, value in expected.items():
        if name in ("X_out", "X_eff"):
            assert getattr(model, name) == pytest.approx(value, rel=1e-12), name
        else:
            assert getattr(model, name) == pytest.approx(value, rel=0, abs=1e-10), name
    assert model.X_eff <= 1.0
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name


def test_air_exergy_whose_x_rounds_to_minus_one_is_computed_from_the_temperature_ratio():
    """At ``T0 = 1e20`` C a running unit carries room air (20 C) whose ``(T - T0)/T0_K`` is exactly -1 in float64;
    ``log1p(-1)`` raised the bare "math domain error", and later a ``ValueError`` that the form had lost the ratio.
    The exergy is finite (``T_K/T0_K = 2.9315e-18``, whose logarithm is -40.37) and is now computed from the ratio:
    ``X_out`` matches the 80-digit Decimal value 0.3470763085041009 W."""
    from enex_analysis.enex_engine import _ASHP_RESULT_FORMULAS

    model = _model(AirSourceHeatPump_cooling, {"T0": 1e20, "COP_ref": 0.01, "Q_r_int": 1e-18})
    model.system_update()
    assert (model.T_a_int_in - model.T0) / model.T0_K == -1.0
    for name in _ASHP_RESULT_FORMULAS:
        assert math.isfinite(getattr(model, name)), name
    assert model.X_out == pytest.approx(0.3470763085041009, rel=1e-12)
    assert model.X_eff == pytest.approx(0.0021009203506104717, rel=1e-12)
    assert 0.0 < model.X_eff <= 1.0
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name


def test_heating_air_near_absolute_zero_takes_the_log_of_the_temperature_ratio():
    """Heating takes the same path when its air is far below the dead state: room air at 0.25 K against ``T0 = 20``
    C has ``x = -0.99915``.  Warming air below the dead state lowers its exergy, so ``X_out`` is negative; it matches
    the 100-digit Decimal value -1.1487557539780555 W of the 0.01 K offset (``log1p`` of the rounded ``x`` gave
    1.2e-12; the stored outlet is 0.009999999999990905 K above the inlet, which gave -1.1487557539769284 W)."""
    model = _model(
        AirSourceHeatPump_heating,
        {
            "T_a_room": -272.9,
            "dT_a_int": 0.01,
            "dT_r_int": 0.02,
            "T0": 20.0,
            "dT_a_ext": 292.89,
            "dT_r_ext": 292.9,
            "Q_r_int": 1e-3,
        },
    )
    model.system_update()
    assert (model.T_a_int_in - model.T0) / model.T0_K < -0.999
    assert model.X_out == pytest.approx(-1.1487557539780555, rel=4e-13)
    assert model.X_c_int == pytest.approx(0.06401501371418372, rel=4e-13)
    assert model.X_eff <= 1.0
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name


@pytest.mark.parametrize("delta", [7 * 2**-44, 2**-44], ids=["7 spacings", "1 spacing"])
def test_a_coil_change_far_from_the_dead_state_is_computed_from_the_temperature_change(delta):
    """Cooling at ``T0 = 1e20`` C and ``Q_r_int = 1e-16`` W cools room air by a few float64 spacings at 293.15 K.  Each
    air stream then carries about 9.3e17 W, whose float64 spacing is 128 W: the difference of the outlet and inlet
    exergies returned ``X_out = 128`` W, ``X_eff = 3.099`` and ``X_c = -86.7`` W for 7 spacings, and ``X_out = 0`` for
    one.  The change of the stream, ``c_a*rho_a*dV*(D - T0_K*ln(T_out_K/T_in_K))`` with the offset ``D = -dT_a_int``
    (here a whole number of spacings, so the stored outlet is exact), is computed directly.  The expected values are
    that expression in 90-digit Decimals at the model's flow, stored temperatures and powers (the flow follows the
    fitted fan curve, whose coefficients differ between platforms in about the ninth digit, so they are formed at run
    time: on macOS 31.983632388306713 W and 10.22892671082344 W)."""
    model = _model(AirSourceHeatPump_cooling, {"T0": 1e20, "Q_r_int": 1e-16, "dT_a_int": delta})
    model.system_update()
    assert model.T_a_int_in_K - model.T_a_int_out_K == delta
    assert model.X_out_int == model.X_out
    with localcontext() as context:
        context.prec = 90
        d = -Decimal(delta)
        change = (d - (Decimal(model.T0) + Decimal(273.15)) * (1 + d / Decimal(model.T_a_int_in_K)).ln()) * Decimal(c_a)
        X_out = change * Decimal(rho_a) * Decimal(model.dV_int)
        X_in = Decimal(model.E_fan_int) + Decimal(model.E_cmp) + Decimal(model.E_fan_ext)
        expected = {
            "X_out": float(X_out),
            "X_eff": float(X_out / X_in),
            "X_c_int": float(Decimal(model.X_in_int) - X_out),
        }
    for name, value in expected.items():
        assert getattr(model, name) == pytest.approx(value, rel=1e-12), name
    assert model.X_c == pytest.approx(model.X_in - expected["X_out"], rel=1e-12)
    assert model.X_eff <= 1.0
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name
    # The published flow exergies are 9.3e17 W, each within 1.5 of its float64 spacings (128 W) of the 90-digit
    # value at the model's flow; the internal unit closes within a few of those spacings, not exactly.
    spacing = math.ulp(model.X_a_int_in)
    with localcontext() as context:
        context.prec = 90
        T0_K = Decimal(model.T0) + Decimal(273.15)
        room = Decimal(model.T_a_room) - Decimal(model.T0)
        for name, offset in (("X_a_int_in", room), ("X_a_int_out", room - Decimal(delta))):
            want = _decimal_stream_exergy(model.dV_int, offset, T0_K + offset, T0_K)
            assert abs(getattr(model, name) - want) <= 1.5 * spacing, name
    entry = model.exergy_balance["internal unit"]
    residual = sum(entry["in"].values()) - sum(entry["con"].values()) - sum(entry["out"].values())
    assert abs(residual) <= 4 * spacing


def test_air_cooled_to_near_absolute_zero_takes_the_log_of_the_kelvin_ratio():
    """Cooling 20 C room air by 293.149999 K (to about 1e-6 K) against ``T0 = 1000`` C has ``D/T_in_K =
    -0.9999999966``: ``1 + D/T_in_K`` keeps only the digits above the float64 spacing at 1, and ``log1p`` of it was
    8.4e-10 off.  The logarithm is taken of the ratio of the stored kelvin temperatures, and the change matches the
    90-digit Decimal value at the model's flow, the offset ``D = -dT_a_int`` and those temperatures to 1e-13."""
    model = _model(
        AirSourceHeatPump_cooling,
        {
            "T0": 1000.0,
            "T_a_room": 20.0,
            "dT_a_int": 293.149999,
            "dT_r_int": 293.1499995,
            "COP_ref": 1e-11,
            "Q_r_int": 1e-10,
            "dT_a_ext": 100.0,
            "dT_r_ext": 110.0,
        },
    )
    model.system_update()
    assert (model.T_a_int_out - model.T_a_int_in) / model.T_a_int_in_K < -0.999999
    with localcontext() as context:
        context.prec = 90
        kelvin_ratio = Decimal(model.T_a_int_out_K) / Decimal(model.T_a_int_in_K)
        change = -Decimal(model.dT_a_int) - Decimal(model.T0_K) * kelvin_ratio.ln()
        expected = float(Decimal(c_a) * Decimal(rho_a) * Decimal(model.dV_int) * change)
    assert expected == pytest.approx(8.367194517626908e-09, rel=1e-15, abs=0)
    assert model.X_out == pytest.approx(expected, rel=1e-13, abs=0)
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name


def test_heating_a_cold_stream_by_one_spacing_keeps_the_sign_of_the_indoor_destruction():
    """Heating 93.15 K room air (``T_a_room = -180`` C) by ``2**-45`` K against ``T0 = 20`` C at ``Q_r_int = 1e-24`` W:
    the two indoor air exergies are 4.79e-9 W each, so their difference lost every digit of the -2.147e-24 W change
    and ``X_c_int`` came out -1.32e-24 W, larger than the 1.9e-25 W input.  The direct change gives the 90-digit
    Decimal value; ``X_c_int`` is positive and, as the difference of two -2.1e-24 W terms, matches to about 1e-39 W."""
    model = _model(
        AirSourceHeatPump_heating,
        {
            "T0": 20.0,
            "T_a_room": -180.0,
            "dT_a_int": 2**-45,
            "dT_r_int": 2**-44,
            "dT_a_ext": 201.0,
            "dT_r_ext": 202.0,
            "Q_r_int": 1e-24,
        },
    )
    model.system_update()
    assert model.X_out_int == model.X_out
    assert model.X_out == pytest.approx(-2.147074610842772e-24, rel=1e-12, abs=0)
    assert model.X_c_int == pytest.approx(6.74528953536285e-38, rel=0, abs=2e-39)
    assert model.X_c_int > 0.0
    assert model.X_c == pytest.approx(2.3395600508687623e-24, rel=1e-12, abs=0)
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name


def _decimal_coil_change(dV: float, T_in_K: float, delta: float, T0_K: float) -> Decimal:
    """``c_a*rho_a*dV*(delta - T0_K*ln(1 + delta/T_in_K))`` in 100-digit Decimals, ``delta`` the signed offset."""
    with localcontext() as context:
        context.prec = 100
        d = Decimal(delta)
        return Decimal(c_a) * Decimal(rho_a) * Decimal(dV) * (d - Decimal(T0_K) * (1 + d / Decimal(T_in_K)).ln())


@pytest.mark.parametrize(
    ("cls", "inputs", "expected"),
    [
        (
            AirSourceHeatPump_cooling,
            {"T0": 1e24, "Q_r_int": 1e-20, "dT_a_int": 1.8e-15},
            {"X_out": 33.839888, "X_eff": 0.819367, "X_c": 7.460144},
        ),
        (
            AirSourceHeatPump_cooling,
            {"T0": 1e24, "Q_r_int": 1e-20, "dT_a_int": 1e-15},
            {"X_out": 32.68152},
        ),
        (
            AirSourceHeatPump_heating,
            {"T0": 0.0, "T_a_room": 60.0, "Q_r_int": 1e-24, "dT_a_int": 4e-15},
            {"X_out": 1.800991e-25, "X_eff": 0.678541, "X_c": 8.532179e-26},
        ),
    ],
    ids=["cooling 1.8e-15 K", "cooling 1e-15 K", "heating 4e-15 K"],
)
def test_the_coil_change_uses_the_temperature_offset_of_the_air_flow_balance(cls, inputs, expected):
    """The air flow comes from the heat balance ``c_a*rho_a*dV*dT_a_int = |Q|`` with the input offset, so the exergy
    change of the same stream takes that offset too.  The stored outlet is rounded to the float64 spacing of the
    Celsius temperature: subtracting the inlet again turned cooling by 1.8e-15 K at ``T0 = 1e24`` C into -3.55e-15 K
    (``X_out = 66.79`` W, ``X_eff = 1.617``, ``X_c = -25.49`` W), cooling by 1e-15 K into 0 K (``X_out = 0``), and
    heating 60 C air by 4e-15 K into 7.1e-15 K (``X_eff = 1.205``).  The expected values keep the model's flow, powers
    and inlet kelvin temperature and take the signed offset as the temperature change (100-digit Decimals); the outdoor
    change is checked the same way with its own offset."""
    model = _model(cls, inputs)
    model.system_update()
    delta = model.dT_a_int if cls is AirSourceHeatPump_heating else -model.dT_a_int
    change = _decimal_coil_change(model.dV_int, model.T_a_int_in_K, delta, model.T0_K)
    assert model.X_out == model.X_out_int
    assert model.X_out == pytest.approx(float(change), rel=1e-12, abs=0)
    assert model.X_eff == pytest.approx(float(change / Decimal(model.X_in)), rel=1e-12, abs=0)
    assert model.X_c == pytest.approx(float(Decimal(model.X_in) - change), rel=1e-12, abs=0)
    for name, value in expected.items():
        assert getattr(model, name) == pytest.approx(value, rel=1e-6, abs=0), name
    # The outdoor stream takes its own offset: at T0 = 1e24 C the stored outlet equals the inlet.
    outdoor = -model.dT_a_ext if cls is AirSourceHeatPump_heating else model.dT_a_ext
    outdoor_change = _decimal_coil_change(model.dV_ext, model.T_a_ext_in_K, outdoor, model.T0_K)
    assert model.X_c_exh == model.X_out_ext
    assert model.X_out_ext == pytest.approx(float(outdoor_change), rel=1e-12, abs=0)
    assert model.X_eff <= 1.0
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name


@pytest.mark.parametrize(
    ("cls", "dT_a_ext", "expected"),
    [
        (AirSourceHeatPump_cooling, 4.900000000000001e-16, 1.07475e-43),
        (AirSourceHeatPump_heating, 1e-17, 1.34464e-45),
    ],
    ids=["cooling", "heating"],
)
def test_the_exhaust_destruction_of_air_leaving_the_dead_state_by_a_tiny_offset_is_positive(cls, dT_a_ext, expected):
    """Outdoor air enters at the dead state, so its change is ``T0_K*(r - log1p(r))`` with ``r = D/T0_K``, which is
    never negative.  Evaluated as ``D - T0_K*log1p(r)`` the two terms agree to about ``r``: at ``T0 = 0`` C,
    ``T_a_room = 15`` C and ``Q_r_int = 1e-25`` W the exhaust destruction came out -2.41e-41 W (cooling by
    4.9e-16 K) and -1.13e-41 W (heating by 1e-17 K) instead of +1.07e-43 W and +1.34e-45 W (100-digit Decimals at the
    model's flow)."""
    model = _model(cls, {"T0": 0.0, "T_a_room": 15.0, "Q_r_int": 1e-25, "dT_a_ext": dT_a_ext})
    model.system_update()
    delta = -model.dT_a_ext if cls is AirSourceHeatPump_heating else model.dT_a_ext
    change = float(_decimal_coil_change(model.dV_ext, model.T_a_ext_in_K, delta, model.T0_K))
    assert change == pytest.approx(expected, rel=1e-5, abs=0)
    assert model.X_c_exh == model.X_out_ext
    assert model.X_c_exh == pytest.approx(change, rel=1e-12, abs=0)
    assert model.X_c_exh > 0.0
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name


@pytest.mark.parametrize(
    ("T_in", "delta", "T_out", "T0"),
    [
        (1e300, 1e-20, 1e300, 0.0),
        (-273.1499999999999, 1e-14, -273.1499999999999 + 1e-14, 1e300),
        (-273.1499999999999, 1000.0, -273.1499999999999 + 1000.0, 20.0),
        (-200.0, 30.0, -170.0, 20.0),
        (20.0, -10.0, 10.0, 0.0),
        (-180.0, -46.6, -226.6, 25.0),
        (1e306, -2.6e-18, 1e306, 3e306),
        (1e300, -1e10, 1e300, 0.0),
    ],
    ids=[
        "offset far below the inlet kelvin temperature",
        "dead state far above a near-zero inlet",
        "heating near-zero air far above its kelvin temperature",
        "heating cold air by 41 percent",
        "ordinary cooling",
        "cooling cold air to 47 K",
        "subnormal ratio far below the dead state",
        "offset times inlet offset beyond float64",
    ],
)
def test_the_coil_change_matches_the_exact_value_on_every_branch(T_in, delta, T_out, T0):
    """The change is ``D*(T_in - T0)/T_in_K + T0_K*g(r)`` with ``g(r) = r - ln(1 + r) >= 0`` and ``r = D/T_in_K``
    (``g`` by its series for ``-0.5 < r <= 0.5``, from the ratio of the kelvin temperatures for ``r <= -0.5``) and
    ``D - T0_K*log1p(r)`` for ``r > 0.5``, where the two parts of the split are far larger than the change.  Each case
    is compared with the 750-digit Decimal value at the same inlet kelvin temperature and dead state (at 100 digits
    ``1 + r`` is 1 for ``r = -2.6e-324``).  The first term ``D*(T_in - T0)/T_in_K`` is its exact value rounded once,
    so neither a subnormal ``r`` (air cooled by 2.6e-18 K at 1e306 C against a 3e306 C dead state) nor an
    overflowing ``D*(T_in - T0)`` (-1e10 K times 1e300 K, a first term of -1e10 K) or quotient enters it."""
    from types import SimpleNamespace

    from enex_analysis.enex_engine import _air_exergy_change

    T0_K = T0 + 273.15
    T_in_K = T_in + 273.15
    got = _air_exergy_change(1.0, T_in, delta, T_out + 273.15, T0, T0_K, "indoor-unit", SimpleNamespace(Q_r_int=1.0))
    if delta / T_in_K <= -0.5:
        with localcontext() as context:
            context.prec = 100
            ratio = Decimal(T_out + 273.15) / Decimal(T_in_K)
            d = Decimal(delta)
            want = Decimal(c_a) * Decimal(rho_a) * (d - Decimal(T0_K) * ratio.ln())
    else:
        want = _decimal_change(1.0, T_in_K, delta, T0_K, 750)
    assert got == pytest.approx(float(want), rel=1e-13, abs=0)


@pytest.mark.parametrize("cls", MODELS)
def test_the_exhaust_destruction_is_the_outdoor_air_change(cls):
    """The outdoor inlet air is at the dead state, so the exhaust destruction is the same change as the outdoor air
    gains: both are the one direct value."""
    model = cls()
    model.system_update()
    assert model.X_c_exh == model.X_out_ext
    assert model.X_out == model.X_out_int


@pytest.mark.parametrize(
    ("dV", "D", "T_out", "head", "tail"),
    [
        (
            1e300,
            9999999980.0,
            1e10,
            "from T_in=20.0 °C by D=9999999980.0 K (T_out_K=10000000273.15 K) against the dead state T0=0.0 °C "
            "(T0_K=273.15 K), c_a*rho_a*dV*(D - T0_K*log1p(r)) with r = D/T_in_K = ",
            "is inf, not a finite float64 (flow 1e+300 m3/s, Q_r_int=6000.0 W)",
        ),
        (
            1e306,
            -10.0,
            10.0,
            "from T_in=20.0 °C by D=-10.0 K (T_out_K=283.15 K) against the dead state T0=0.0 °C (T0_K=273.15 K), "
            "c_a*rho_a*dV*(D*(T_in - T0)/T_in_K + T0_K*(r - log1p(r))) with r = D/T_in_K = ",
            "is -inf, not a finite float64 (flow 1e+306 m3/s, Q_r_int=6000.0 W)",
        ),
    ],
    ids=["direct form", "split form"],
)
def test_an_air_exergy_change_that_overflows_names_the_stream_flow_temperatures_and_dead_state(
    dV, D, T_out, head, tail
):
    """The change is checked before it is returned.  With finite flow exergies the true change is no larger than the
    larger of them, so no model input was found to overflow it; the helper is called directly (1e300 m3/s of air
    warmed from 20 C to 1e10 C, and 1e306 m3/s cooled by 10 K, against ``T0 = 0`` C)."""
    from types import SimpleNamespace

    from enex_analysis.enex_engine import _air_exergy_change

    with pytest.raises(ValueError) as raised:
        _air_exergy_change(dV, 20.0, D, T_out + 273.15, 0.0, 273.15, "indoor-unit", SimpleNamespace(Q_r_int=6000.0))
    message = str(raised.value)
    assert message.startswith("SimpleNamespace: the exergy change of the indoor-unit air " + head)
    assert tail in message


def test_no_flow_carries_no_exergy_change():
    """Off has no air flow: the change is 0 before the logarithm.  Air cooled from 20 C to -273 C against ``T0 = 1e308``
    C would otherwise give ``0 * inf``, as ``T0_K*ln(T_out_K/T_in_K)`` overflows."""
    from types import SimpleNamespace

    from enex_analysis.enex_engine import _air_exergy_change

    assert _air_exergy_change(0.0, 20.0, -293.0, 0.15, 1e308, 1e308, "indoor-unit", SimpleNamespace()) == 0.0


# Heating room air 5.7e-14 K above absolute zero at COP = 1 (the load of the COP-one tests): the indoor flow is tiny.
_HOT_FROM_ABSOLUTE_ZERO = {"T0": COP_ONE_OUTDOOR, "Q_r_int": COP_ONE_LOAD, "T_a_room": -273.1499999999999}


@pytest.mark.parametrize("dT_a_int", [1e294, 1.1e295, 1e300, 1e304])
def test_air_heated_far_above_its_kelvin_temperature_takes_the_log_of_the_kelvin_values(dT_a_int):
    """Heating room air 5.7e-14 K above absolute zero by 1.1e295 K or more: ``r = D/T_in_K`` passes 1.8e308 and rounds
    to inf (1.76e313 at 1e300 K), and ``log1p(inf)`` made the per-flow change ``-inf``, which reached the product as an
    argument and raised an unnamed :class:`OverflowError`.  ``ln(1 + r)`` is ``ln(T_out_K/T_in_K)``, so where ``r``
    overflows it is ``ln(T_out_K) - ln(T_in_K)`` of the outlet kelvin value summed from the inputs (721.27 at 1e300 K).
    The run succeeds at ``COP = 1`` with ``X_out`` the 500-digit Decimal at the model's flow, ``X_eff = X_out/X_in``
    within the efficiency bound, and no destruction below it (1e294 K, whose ``r`` is finite, is the control)."""
    model = _model(
        AirSourceHeatPump_heating, _HOT_FROM_ABSOLUTE_ZERO | {"dT_a_int": dT_a_int, "dT_r_int": 2 * dT_a_int}
    )
    model.system_update()
    assert model.COP == 1.0
    assert (dT_a_int / model.T_a_int_in_K == math.inf) == (dT_a_int > 1e295)
    with localcontext() as context:
        context.prec = 500
        T_in_K = Decimal(model.T_a_room) + Decimal(273.15)
        d = Decimal(dT_a_int)
        T0_K = Decimal(model.T0) + Decimal(273.15)
        want = Decimal(c_a) * Decimal(rho_a) * Decimal(model.dV_int) * (d - T0_K * ((T_in_K + d) / T_in_K).ln())
    assert model.X_out == pytest.approx(float(want), rel=4 * U, abs=0)
    assert model.X_eff == model.X_out / model.X_in
    bound = _excess_bound(model) + ROUNDING_ALLOWANCE
    assert Fraction(model.X_eff) <= 1 + bound
    assert -Fraction(model.X_c) <= bound * Fraction(model.X_in)


def test_a_coil_change_whose_ratio_overflows_takes_the_difference_of_the_logs():
    """``r = D/T_in_K`` is inf for air warmed by 1e300 K from 5.7e-14 K.  In a run the dead-state term ``T0_K*ln(1 + r)``
    is then far below ``D`` (a heating COP of at least 1 needs ``T0`` below 804 °C; cooling has ``T_in = T0``), so the
    log is called directly with a dead state at 1e297 K, where it is 72% of ``D``: the change is
    ``c_a*rho_a*dV*(D - T0_K*(ln(T_out_K) - ln(T_in_K)))`` and matches the 100-digit Decimal of
    ``D - T0_K*ln(1 + r)``."""
    from types import SimpleNamespace

    from enex_analysis.enex_engine import _air_exergy_change

    T_in, D, T0 = -273.1499999999999, 1e300, 1e297
    T_in_K = T_in + 273.15
    assert D / T_in_K == math.inf
    got = _air_exergy_change(1.0, T_in, D, D, T0, T0, "indoor-unit", SimpleNamespace(Q_r_int=1.0))
    with localcontext() as context:
        context.prec = 100
        want = Decimal(c_a) * Decimal(rho_a) * (Decimal(D) - Decimal(T0) * (1 + Decimal(D) / Decimal(T_in_K)).ln())
    assert got == pytest.approx(float(want), rel=4 * U, abs=0)


def test_a_coil_change_whose_ratio_and_value_overflow_is_named():
    """Where ``r = D/T_in_K`` is inf and the change itself passes float64 (1e300 m3/s of air warmed by 1e300 K from
    5.7e-14 K), the change is inf and is named with its stream, flow and ``r``, as a :class:`ValueError`, not an
    :class:`OverflowError` of the product."""
    from types import SimpleNamespace

    from enex_analysis.enex_engine import _air_exergy_change

    T_in = -273.1499999999999
    with pytest.raises(ValueError) as raised:
        _air_exergy_change(1e300, T_in, 1e300, 1e300, 0.0, 273.15, "indoor-unit", SimpleNamespace(Q_r_int=6000.0))
    message = str(raised.value)
    assert message.startswith(
        f"SimpleNamespace: the exergy change of the indoor-unit air from T_in={T_in} °C by D=1e+300"
    )
    assert "c_a*rho_a*dV*(D - T0_K*(ln(T_out_K) - ln(T_in_K))) with r = D/T_in_K = inf, is inf" in message
    assert "(flow 1e+300 m3/s, Q_r_int=6000.0 W)" in message


def _cooling_from_the_dead_state_near_absolute_zero(room: float) -> Any:
    """Cooling against a dead state 5.7e-14 K above absolute zero with room air ``room`` °C, the rated COP set to half
    the exact Carnot COP of the inputs."""
    from enex_analysis.tmhp.cop import calc_ASHP_cooling_COP

    inputs = {
        "T0": -273.1499999999999,
        "T_a_room": room,
        "dT_a_int": room * 1e-19,
        "dT_r_int": room * 2e-19,
        "dT_a_ext": 1e136,
        "dT_r_ext": room * 2.3,
        "Q_r_int": 6e-14,
    }
    model = _model(AirSourceHeatPump_cooling, inputs)
    model._derive_temperatures()
    per_rated = calc_ASHP_cooling_COP(model.T_a_int_out_K, model.T_a_ext_in_K, model.Q_r_int, model.Q_r_max, 1.0)
    model.COP_ref = 0.5 * float(_exact_carnot(model)) / per_rated
    return model


@pytest.mark.parametrize("room", [1e290, 4e302])
def test_air_far_above_a_dead_state_near_absolute_zero_takes_the_log_of_the_kelvin_values(room):
    """Cooling 4e302 °C room air against a dead state 5.7e-14 K above absolute zero: ``x = (T - T0)/T0_K`` of the
    indoor air is inf, and the run was rejected although its flow exergies are finite.  ``ln(1 + x)`` is
    ``ln(T_K/T0_K)``, so where ``x`` overflows it is ``ln(T_K) - ln(T0_K)``.  Both indoor flow exergies match the
    100-digit Decimal at the model's flow (1e290 °C, whose ``x`` is finite, is the control)."""
    model = _cooling_from_the_dead_state_near_absolute_zero(room)
    model.system_update()
    assert ((room - model.T0) / model.T0_K == math.inf) == (room > 1e295)
    with localcontext() as context:
        context.prec = 100
        kelvin = Decimal(273.15)
        T0 = Decimal(model.T0)
        for name, T in (
            ("X_a_int_in", Decimal(model.T_a_room)),
            ("X_a_int_out", Decimal(model.T_a_room) - Decimal(model.dT_a_int)),
        ):
            want = _decimal_stream_exergy(model.dV_int, T - T0, T + kelvin, T0 + kelvin)
            assert getattr(model, name) == pytest.approx(want, rel=4 * U, abs=0), name
    assert model.X_eff == model.X_out / model.X_in


_EXTREME_FAMILIES = ("hot heating from absolute zero", "cooling from a dead state near absolute zero")


@pytest.mark.parametrize("family", _EXTREME_FAMILIES)
def test_no_public_run_hands_a_non_finite_value_to_the_exact_product(monkeypatch, family):
    """Every exact product and quotient of a run receives finite floats: a non-finite argument raises an unnamed
    :class:`OverflowError` or :class:`ValueError` of :meth:`float.as_integer_ratio`.  Runs with a temperature ratio or
    offset quotient beyond float64 (room air or a dead state near absolute zero, offsets up to 1.8e308 K) either
    succeed with finite results or raise a :class:`ValueError` that names its source (the model, a unit or the fan);
    the product is wrapped to fail on any non-finite argument.  Some runs of each family take the log of an overflowed
    quotient (``ln(1 + q)`` from the kelvin values) and succeed, so a failure of that branch cannot hide among the
    rejections."""
    import random

    import enex_analysis.enex_engine as module

    product = module.product_quotient

    def finite_only(factors, divisors=()):
        factors, divisors = list(factors), list(divisors)
        assert all(math.isfinite(value) for value in (*factors, *divisors)), (factors, divisors)
        return product(factors, divisors)

    log_one_plus = module._log_one_plus
    overflowed = []

    def tracing_log(q, a, b):
        if q == math.inf:
            overflowed.append(q)
        return log_one_plus(q, a, b)

    monkeypatch.setattr(module, "product_quotient", finite_only)
    monkeypatch.setattr(module, "_log_one_plus", tracing_log)
    named = re.compile(r"(AirSourceHeatPump_(cooling|heating)|(internal|external) unit|Fan\.)\b")
    rng = random.Random(20261223)
    outcomes = {"succeeded": 0, "rejected": 0, "succeeded through an overflowed quotient": 0}
    for _ in range(150):
        big = 10 ** rng.uniform(280, 307.5)
        near_zero = -273.1499999999999 if rng.random() < 0.7 else -273.15 + 10 ** rng.uniform(-13, -5)
        if family == "hot heating from absolute zero":
            model = _model(
                AirSourceHeatPump_heating,
                {
                    "T0": rng.choice([COP_ONE_OUTDOOR, -35.0, 0.0]),
                    "Q_r_int": rng.choice([COP_ONE_LOAD, 10 ** rng.uniform(-300, 4)]),
                    "T_a_room": near_zero,
                    "dT_a_int": big,
                    "dT_r_int": big * rng.uniform(1.01, 1.9),
                    "dT_a_ext": 10 ** rng.uniform(-13, 2),
                    "dT_r_ext": 10 ** rng.uniform(2.1, 2.3),
                },
            )
        else:
            model = _cooling_from_the_dead_state_near_absolute_zero(10 ** rng.uniform(250, 307))
            model.dT_a_ext = 10 ** rng.uniform(-13, 307)
            model.dT_r_ext = max(2 * model.dT_a_ext, model.T_a_room * rng.uniform(1.01, 3))
            model.Q_r_int = 10 ** rng.uniform(-300, 4)
        overflowed.clear()
        try:
            model.system_update()
        except ValueError as raised:
            assert named.match(str(raised)), str(raised)
            outcomes["rejected"] += 1
            continue
        outcomes["succeeded"] += 1
        outcomes["succeeded through an overflowed quotient"] += bool(overflowed)
        for name in _EXERGY_RESULTS[:-1]:  # every float result; the last is the balance dictionary
            assert math.isfinite(getattr(model, name)), name
    assert outcomes["succeeded through an overflowed quotient"] > 0, outcomes


# --- A run replaces every result of the previous one ----------------------------------------------


@pytest.mark.parametrize("load", [0.0, 6000.0], ids=["off", "on"])
@pytest.mark.parametrize("cls", MODELS)
def test_every_result_of_a_run_is_removed_by_the_next_run(cls, load):
    """A result added later must be cleared by a new run as well, or a failed run would keep it."""
    from enex_analysis.enex_engine import _ASHP_RUN_OUTPUTS

    model = _model(cls, {"Q_r_int": load})
    model.system_update()
    assert set(vars(model)) - set(cls._SCALAR_INPUTS) - {"fan_int", "fan_ext"} == set(_ASHP_RUN_OUTPUTS)


@pytest.mark.parametrize(
    ("cls", "change", "computed", "failed_at"),
    [
        (
            AirSourceHeatPump_cooling,
            {"T_a_room": 1e306, "dT_r_int": 1e306, "COP_ref": 2e304},
            "COP",
            "X_a_int_in",
        ),
        (AirSourceHeatPump_heating, {"Q_r_int": 1e9}, "COP", "dV_int"),
        (AirSourceHeatPump_cooling, {"Q_r_max": -1.0}, None, "T_a_int_in"),
        (AirSourceHeatPump_heating, {"Q_r_max": -1.0}, None, "T_a_int_in"),
    ],
    ids=[
        "cooling, in the air exergy",
        "heating, at the indoor fan",
        "cooling, before the temperatures",
        "heating, before the temperatures",
    ],
)
def test_a_failed_rerun_keeps_nothing_of_an_earlier_successful_run(cls, change, computed, failed_at):
    """A cooling unit run once and rerun at ``T0 = 1e20`` C, ``COP_ref = 0.01`` and ``Q_r_int = 1e-18`` W failed in
    the air exergy but kept ``X_eff = 0.166`` and ``X_a_int_in = 143`` W of the first run beside its own
    ``COP = 6.05e-21``.  The failed rerun now holds what the same failed run holds on a new model.  That input now
    runs (its air exergy is computed from the temperature ratio); the cooling case here fails in the air exergy at
    an indoor inlet exergy that overflows (``T_a_room = 1e306`` C)."""
    from enex_analysis.enex_engine import _ASHP_RUN_OUTPUTS

    model = cls()
    model.system_update()
    assert model.X_eff > 0
    vars(model).update(change)
    with pytest.raises(ValueError):
        model.system_update()
    fresh = _model(cls, change)
    with pytest.raises(ValueError):
        fresh.system_update()

    kept = {name: getattr(model, name) for name in _ASHP_RUN_OUTPUTS if hasattr(model, name)}
    assert kept == {name: getattr(fresh, name) for name in _ASHP_RUN_OUTPUTS if hasattr(fresh, name)}
    for name in (failed_at, "X_eff", "exergy_balance"):
        assert name not in kept, name
    if computed is None:
        assert kept == {}
    else:
        assert computed in kept


@pytest.mark.parametrize(
    ("extra", "flow", "exergy"),
    [
        ({}, "dV_int", "X_a_int_in"),
        ({"dT_a_ext": 3e199, "dT_r_ext": 3.3e199}, "dV_ext", "X_a_ext_out"),
    ],
    ids=["x = -0.2", "x = 0.3"],
)
def test_a_stream_exergy_near_the_dead_state_is_formed_without_squaring_past_float64(extra, flow, exergy):
    """For ``-0.5 < x <= 0.5`` the stream exergy is ``(T - T0)**2/T0_K`` times the series of ``(x - log1p(x))/x**2``;
    at ``T0 = 1e200`` C an offset of 2e199 K squares to 4e398 past float64, while the exergy is 2.3e198 W per unit
    flow and heat capacity.  The square over ``T0_K`` is taken in the exact product rounded once.  The cooling COP
    correlation is linear in the temperatures, so a model reaches such offsets: room air at 8e199 C is the indoor
    inlet at ``x = -0.2``, and ``dT_a_ext = 3e199`` K the outdoor outlet at ``x = 0.3``.  The flow exergy matches
    the 100-digit Decimal of ``c_a*rho_a*dV*((T - T0) - T0_K*ln(T_K/T0_K))`` at the model's flow."""
    inputs = {"T0": 1e200, "T_a_room": 8e199, "COP_ref": 1e198, "Q_r_int": 1.0} | extra
    model = _model(AirSourceHeatPump_cooling, inputs)
    model.system_update()
    with localcontext() as context:
        context.prec = 100
        T0 = Decimal(model.T0)
        # The indoor inlet is the room air; the outdoor outlet is dT_a_ext above the dead state.
        difference = Decimal(model.T_a_room) - T0 if exergy == "X_a_int_in" else Decimal(model.dT_a_ext)
        T0_K = T0 + Decimal(273.15)
        want = _decimal_stream_exergy(getattr(model, flow), difference, T0_K + difference, T0_K)
    assert getattr(model, exergy) == pytest.approx(want, rel=4 * U, abs=0)


@pytest.mark.parametrize(("dV", "finite"), [(1e-10, True), (1.0, False)])
def test_air_exergy_whose_x_overflows_takes_the_log_of_the_kelvin_values(dV, finite):
    """``x = (T - T0)/T0_K`` overflows when ``T0_K`` is tiny and the air hot (1e308 °C air against ``T0 = -273`` °C,
    ``T0_K = 0.15`` K): ``log1p(inf) = inf`` would have made the exergy ``inf - inf = nan``, and it was rejected.  The
    log is ``ln(T_K) - ln(T0_K)``, so 1e-10 m3/s has its exergy of 1.23e301 W, the 100-digit Decimal; 1 m3/s, whose
    exergy passes float64, is named with the stream, ``x`` and the form, not returned as NaN."""
    from types import SimpleNamespace

    from enex_analysis.enex_engine import _air_exergy

    def evaluate() -> float:
        args = (dV, 1e308, 1e308, 1e308 + 273.0, -273.0, -273.0 + 273.15, "indoor-unit outlet")
        return float(_air_exergy(*args, SimpleNamespace(Q_r_int=6000.0)))

    if finite:
        with localcontext() as context:
            context.prec = 100
            T0_K = Decimal(-273.0 + 273.15)
            want = _decimal_stream_exergy(dV, Decimal(1e308 + 273.0), Decimal(1e308) + T0_K, T0_K)
        assert evaluate() == pytest.approx(want, rel=4 * U, abs=0)
        return
    with pytest.raises(ValueError) as raised:
        evaluate()
    message = str(raised.value)
    assert "the exergy of the indoor-unit outlet air at T=1e+308 °C" in message
    assert "c_a*rho_a*dV*((T - T0) - T0_K*(ln(T_K) - ln(T0_K))) with x = (T - T0)/T0_K = inf, is inf" in message


def test_a_tiny_load_carries_the_air_exergy_of_its_tiny_flow():
    """At 1e-9 W of heating the indoor flow is 8.1e-14 m3/s.  It is small, not zero: the outlet air exergy and
    ``X_eff`` follow from it, checked against 60-digit Decimal values (a zero-flow cutoff at 1e-12 m3/s returned
    an outlet exergy of 0 instead of 1.536e-10 W and ``X_eff`` 0 instead of 0.3156)."""
    model = _model(AirSourceHeatPump_heating, {"Q_r_int": 1e-9})
    model.system_update()
    assert 0.0 < model.dV_int < 1e-12
    inlet = _decimal_air_exergy_destruction(model.dV_int, model.T_a_int_in - model.T0, model.T0)
    outlet = _decimal_air_exergy_destruction(model.dV_int, model.T_a_int_out - model.T0, model.T0)
    # abs=0: the default absolute tolerance of 1e-12 W is larger than these 1e-10 W exergies' relative tolerance.
    assert model.X_a_int_in == pytest.approx(inlet, rel=1e-12, abs=0)
    assert model.X_a_int_out == pytest.approx(outlet, rel=1e-12, abs=0)
    assert model.X_a_int_out == pytest.approx(1.5359569187970352e-10, rel=1e-6, abs=0)
    supplied = model.E_fan_int + model.E_cmp + model.E_fan_ext
    assert model.X_eff == pytest.approx((outlet - inlet) / supplied, rel=1e-9)
    assert model.X_eff == pytest.approx(0.31559131343629737, rel=1e-6)


# --- A failed run before derivation keeps no output, whatever the previous run was ------------------------------


@pytest.mark.parametrize("before", ["fresh", "after a run", "after Off"])
@pytest.mark.parametrize("cls", MODELS)
def test_a_run_that_fails_at_input_conversion_keeps_no_run_output(cls, before):
    """The clearing must precede the conversion of the inputs: a run with ``T0 = None`` raises ``TypeError`` there, and
    moving the clearing after it kept the previous ``X_eff`` (0.166 cooling, 0.318 heating) and exergy balance.  A new
    model loses its constructor-derived temperatures as well, so a failed run never shows temperatures of other
    inputs."""
    from enex_analysis.enex_engine import _ASHP_RUN_OUTPUTS

    model = cls()
    if before == "after Off":
        model.Q_r_int = 0.0
    if before != "fresh":
        model.system_update()
        assert math.isfinite(model.X_eff) == (before != "after Off")
    else:
        assert hasattr(model, "T_r_ext_K")
    model.T0 = None
    with pytest.raises(TypeError):
        model.system_update()
    assert [name for name in _ASHP_RUN_OUTPUTS if hasattr(model, name)] == []


@pytest.mark.parametrize("cls", MODELS)
def test_a_run_after_off_that_fails_before_derivation_keeps_no_run_output(cls):
    """An Off run leaves ``hp_is_on = False``, ``X_eff = NaN`` (#17) and the four-component Off balance.  Clearing only when the
    previous run was On kept all of them beside the ``ValueError`` of a rerun with ``Q_r_max = -1``."""
    from enex_analysis.enex_engine import _ASHP_RUN_OUTPUTS

    model = _model(cls, {"Q_r_int": 0.0})
    model.system_update()
    assert model.hp_is_on is False and math.isnan(model.X_eff) and len(model.exergy_balance) == 4
    model.Q_r_max = -1.0
    with pytest.raises(ValueError, match=re.escape("Q_r_max=-1.0 W must be a positive rated capacity")):
        model.system_update()
    assert [name for name in _ASHP_RUN_OUTPUTS if hasattr(model, name)] == []


# --- No run succeeds with a value that is not finite --------------------------------------------------------------


# Every exergy result of a run: none is kept when the result check fails.
_EXERGY_RESULTS = (
    *("X_r_int", "X_r_ext", "X_a_int_in", "X_a_int_out", "X_a_ext_in", "X_a_ext_out"),
    *("X_in_int", "X_out_int", "X_c_int", "X_in_r", "X_out_r", "X_c_r", "X_in_ext", "X_out_ext", "X_c_ext"),
    *("X_c_exh", "X_in", "X_out", "X_c", "X_eff", "exergy_balance"),
)


def test_an_air_exergy_that_overflows_is_named_and_a_rerun_keeps_no_x_eff():
    """Cooling at ``T_a_room = 1e306`` C with ``dT_r_int = 1e306`` K and ``COP_ref = 2e304`` runs at COP 0.7626 with a
    finite ``x = 3.277e303`` at the indoor inlet, but ``c_a*rho_a*dV*((T - T0) - T0_K*log1p(x))`` overflows: both indoor air
    exergies were inf, ``X_c_int``, ``X_c`` and ``X_eff`` NaN, and the exergy balance was published."""
    model = AirSourceHeatPump_cooling()
    model.system_update()
    assert math.isfinite(model.X_eff)
    vars(model).update(T_a_room=1e306, dT_r_int=1e306, COP_ref=2e304)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "AirSourceHeatPump_cooling: the exergy of the indoor-unit inlet air at T=1e+306 °C relative to the dead "
            "state T0=32.0 °C (T0_K=305.15 K), c_a*rho_a*dV*((T - T0) - T0_K*log1p(x)) with x = (T - T0)/T0_K = "
            "3.2770768474520733e+303, is inf, not a finite float64"
        ),
    ) as raised:
        model.system_update()
    assert f"(flow {model.dV_int!r} m3/s, Q_r_int=6000.0 W)" in str(raised.value)
    assert model.COP == 0.7625826131164208
    for name in _EXERGY_RESULTS:
        assert not hasattr(model, name), name


@pytest.mark.parametrize(
    ("cls", "load", "exergies", "named"),
    [
        (
            AirSourceHeatPump_cooling,
            6000.0,
            {"indoor-unit": math.inf},
            "X_out_int = c_a*rho_a*dV_int*(D - T0_K*ln(1 + D/T_a_int_in_K)), D = -dT_a_int (cooling) or dT_a_int "
            "(heating) = inf",
        ),
        (
            AirSourceHeatPump_heating,
            6000.0,
            {"outdoor-unit": math.inf},
            "X_out_ext = c_a*rho_a*dV_ext*(D - T0_K*ln(1 + D/T_a_ext_in_K)), D = dT_a_ext (cooling) or -dT_a_ext "
            "(heating) = inf",
        ),
        (AirSourceHeatPump_heating, 1e-9, {"indoor-unit": 1e300}, "X_eff = X_out / X_in = inf"),
        (
            AirSourceHeatPump_cooling,
            6000.0,
            {"indoor-unit inlet": math.inf},
            "X_a_int_in = c_a*rho_a*dV_int*T0_K*(x - log1p(x)) at T_a_int_in = inf",
        ),
    ],
    ids=["indoor change", "outdoor change", "efficiency", "air exergy itself"],
)
def test_an_exergy_result_that_is_not_finite_is_named_before_the_run_succeeds(monkeypatch, cls, load, exergies, named):
    """Every result is checked again before the run succeeds, so a value that passed its own evaluation is still named
    where it first stops being finite.  The values are forced here: an air exergy or an air-stream change of inf
    (each helper rejects a non-finite value of its own, and with finite flow exergies the true change is no larger
    than the larger of them), and a 1e300 W indoor change over the 3e-10 W input of a 1e-9 W load, whose quotient
    ``X_eff`` overflows.  The first result that is not finite is named, and the run publishes no exergy term,
    ``X_eff`` or balance."""
    import enex_analysis.enex_engine as module

    evaluate = module._air_exergy
    change = module._air_exergy_change

    def patched(dV, T, T_K, difference, T0, T0_K, stream, hp):
        return exergies.get(stream, evaluate(dV, T, T_K, difference, T0, T0_K, stream, hp))

    def patched_change(dV, T_in, D, T_out, T0, T0_K, stream, hp):
        return exergies.get(stream, change(dV, T_in, D, T_out, T0, T0_K, stream, hp))

    monkeypatch.setattr(module, "_air_exergy", patched)
    monkeypatch.setattr(module, "_air_exergy_change", patched_change)
    model = _model(cls, {"Q_r_int": load})
    with pytest.raises(ValueError, match=re.escape(f"{cls.__name__}: {named} is not a finite float64")):
        model.system_update()
    for name in _EXERGY_RESULTS:
        assert not hasattr(model, name), name


@pytest.mark.parametrize("cls", [AirSourceHeatPump_cooling, AirSourceHeatPump_heating])
def test_an_operating_output_that_is_not_finite_is_named_before_any_exergy_result(monkeypatch, cls):
    """The operating outputs are checked with the exergy results: an indoor fan power that is not finite (here
    forced) is named with its formula, and no refrigerant or air exergy, term, ``X_eff`` or balance is kept."""
    import enex_analysis.enex_engine as module

    solve = module._air_flow_with_fan_heat

    def patched(fan, coil_heat_to_air, dT_air, unit):
        dV, E_fan = solve(fan, coil_heat_to_air, dT_air, unit)
        return (dV, math.inf) if unit == "internal unit" else (dV, E_fan)

    monkeypatch.setattr(module, "_air_flow_with_fan_heat", patched)
    model = cls()
    with pytest.raises(
        ValueError,
        match=re.escape(f"{cls.__name__}: E_fan_int = {module._ASHP_RESULT_FORMULAS['E_fan_int']} = inf is not a"),
    ):
        model.system_update()
    for name in _EXERGY_RESULTS:
        assert not hasattr(model, name), name


_TINY_LIFT = {"T_a_room": 2e-20, "dT_r_int": 1e-20, "dT_a_int": 5e-21, "T0": 1e-20, "dT_r_ext": 1e-20}


def test_every_float_result_of_a_run_is_checked_before_it_succeeds():
    """A float output added later must be added to the checked results as well."""
    from enex_analysis.enex_engine import _ASHP_RESULT_FORMULAS, _ASHP_RUN_OUTPUTS

    model = AirSourceHeatPump_cooling()
    model.system_update()
    temperatures = {name for name in _ASHP_RUN_OUTPUTS if name.startswith("T")}
    floats = {name for name in _ASHP_RUN_OUTPUTS if isinstance(getattr(model, name), float)} - temperatures
    assert set(_ASHP_RESULT_FORMULAS) == floats


@pytest.mark.parametrize("position", range(31))
def test_each_result_is_named_when_it_is_the_first_that_is_not_finite(position):
    """The results are checked in the order they are computed: the first non-finite one is where float64 failed."""
    from types import SimpleNamespace

    from enex_analysis.enex_engine import _ASHP_RESULT_FORMULAS, _require_finite_results

    names = list(_ASHP_RESULT_FORMULAS)
    assert len(names) == 31
    results = {name: (1.0 if index < position else math.inf) for index, name in enumerate(names)}
    hp = SimpleNamespace(T0=32.0, T_a_room=20.0, Q_r_int=6000.0)
    name = names[position]
    with pytest.raises(ValueError, match=re.escape(f"{name} = {_ASHP_RESULT_FORMULAS[name]} = inf is not a finite")):
        _require_finite_results(hp, results)
    _require_finite_results(hp, dict.fromkeys(names, 1.0))


# --- The air-flow bound of terms near the float64 limit -------------------------------------------------------------


def test_an_outdoor_load_beyond_the_fan_catalog_is_rejected_although_its_bound_overflows():
    """Cooling at ``COP_ref = 4.2e-305`` with ``dT_a_ext = 1e304`` K and ``dT_r_ext = 1.1e304`` K needs 1.686e308 W of
    outdoor heat, while the catalog maximum of 5 m3/s carries 6.156e307 W.  The bound
    ``16*eps*(|Q_coil| + E_fan + c_a*rho_a*dT*dV)`` added the magnitudes before scaling, overflowed to inf and accepted
    the 1.07e308 W deficit at 5 m3/s; scaled first it is 8.18e293 W."""
    model = _model(AirSourceHeatPump_cooling, {"COP_ref": 4.2e-305, "dT_a_ext": 1e304, "dT_r_ext": 1.1e304})
    with pytest.raises(
        ValueError,
        match=re.escape(
            "external unit: coil heat 1.686e+308 W with a 1e+304 K air temperature change cannot be carried by any "
            "air flow in the fan catalog range [0, 5.0] m3/s"
        ),
    ):
        model.system_update()
    for name in ("dV_ext", "X_eff", "exergy_balance"):
        assert not hasattr(model, name), name


@pytest.mark.parametrize(
    ("dT_a_ext", "flow"),
    [(4e304, 3.4236978373438935), (6e304, 2.282465224895929)],
    ids=["offsets 4e304 K", "offsets 6e304 K"],
)
def test_an_outdoor_load_near_the_float64_limit_meets_an_independently_scaled_bound(monkeypatch, dT_a_ext, flow):
    """With offsets of 4e304 and 4.4e304 K the same 1.686e308 W load needs about 3.4237 m3/s; the inf bound accepted
    0.8 m3/s, 1.26e308 W short.  The air at 5 m3/s carries 2.4e308 W (3.6e308 W at 6e304 K), beyond float64, so that
    bracket end is narrowed to a finite residual before Brent's method.  The flow meets the bound
    ``16*eps*(|Q_coil| + E_fan + c_a*rho_a*dT*dV)`` computed exactly (60-digit Decimal), it is the load over the air
    capacity, and every published value is finite.  Brent's method is given finite residuals at both ends."""
    import enex_analysis.enex_engine as module

    solve = module.brentq
    ends = []

    def recording(f, a, b, **kwargs):
        ends.append((f(a), f(b)))
        return solve(f, a, b, **kwargs)

    monkeypatch.setattr(module, "brentq", recording)
    model = _model(AirSourceHeatPump_cooling, {"COP_ref": 4.2e-305, "dT_a_ext": dT_a_ext, "dT_r_ext": 1.1 * dT_a_ext})
    model.system_update()
    assert ends and all(math.isfinite(end) for pair in ends for end in pair), ends
    capacity = c_a * rho_a * model.dT_a_ext
    assert model.Q_r_ext == 1.6860000000000003e308
    assert model.dV_ext == pytest.approx(model.Q_r_ext / capacity, rel=1e-12)
    assert model.dV_ext == pytest.approx(flow, rel=1e-12)
    with localcontext() as context:
        context.prec = 60
        carried = Decimal(capacity) * Decimal(model.dV_ext)
        supplied = Decimal(model.Q_r_ext) + Decimal(model.E_fan_ext)
        bound = 16 * Decimal(np.finfo(float).eps) * (supplied + carried)
        assert bound < Decimal("1.3e294")
        assert abs(carried - supplied) <= bound
    assert all(math.isfinite(value) for value in _scalars(model).values())
    assert math.isfinite(model.X_eff)


def test_a_bracket_end_beyond_float64_is_narrowed_to_a_finite_residual():
    """The bisection keeps the lower end's negative residual and returns the first upper end with a finite,
    non-negative one; adjacent floats with no such end are a named error."""
    from enex_analysis.enex_engine import _finite_bracket_end

    def residual(dV):
        return math.inf if dV > 3.0 else dV - 2.0

    lo, hi = _finite_bracket_end(residual, 0.8, 5.0, "external unit")
    assert lo <= 2.0 <= hi <= 3.0 and residual(lo) < 0 <= residual(hi)
    with pytest.raises(ValueError, match=re.escape("external unit: the air-flow residual is not finite at ")):
        _finite_bracket_end(lambda dV: -1.0 if dV <= 1.0 else math.inf, 1.0, math.nextafter(1.0, 2.0), "external unit")


def test_an_outdoor_coil_heat_at_the_float64_maximum_with_no_finite_upper_end_is_rejected():
    """Cooling at ``Q_r_int = Q_r_max = 500`` W, ``COP_ref = 2.45314392900419e-306``, ``dT_a_ext = 3e304`` K and
    ``dT_r_ext = 3.3e304`` K puts the largest float64, 1.7976931348623157e308 W, on the outdoor coil.  The bisection
    reaches the adjacent flows 4.867345273259054 and 4.867345273259055 m3/s: the heat the air carries at the upper
    one overflows and no flow between them is left.  The run is rejected although the residual at the lower flow is
    within its bound (-2.0e292 W against 1.3e294 W): no flow is published from a bracket without a finite upper end."""
    model = _model(
        AirSourceHeatPump_cooling,
        {"Q_r_int": 500.0, "Q_r_max": 500.0, "COP_ref": 2.45314392900419e-306, "dT_a_ext": 3e304, "dT_r_ext": 3.3e304},
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "external unit: the air-flow residual is not finite at 4.867345273259055 m3/s and no flow in "
            "[4.867345273259054, 4.867345273259055] m3/s gives a finite upper end for the root"
        ),
    ):
        model.system_update()
    assert model.Q_r_ext == 1.7976931348623157e308
    for name in ("dV_ext", "X_eff", "exergy_balance"):
        assert not hasattr(model, name), name


# --- Temperature offsets from the dead state are formed from the inputs ----------------------------------------------


def _decimal_change(dV: float, T_in_K: float, delta: float, T0_K: float, digits: int) -> Decimal:
    """``c_a*rho_a*dV*(delta - T0_K*ln(1 + delta/T_in_K))`` in ``digits``-digit Decimals."""
    with localcontext() as context:
        context.prec = digits
        d = Decimal(delta)
        return Decimal(c_a) * Decimal(rho_a) * Decimal(dV) * (d - Decimal(T0_K) * (1 + d / Decimal(T_in_K)).ln())


@pytest.mark.parametrize(
    ("dT_a_int", "expected"),
    [(2.6e-18, {"X_out": 2e-36, "X_eff": 0.968523}), (1e-18, {"X_out": 2e-36, "X_eff": 0.968523})],
    ids=["2.6e-18 K", "1e-18 K"],
)
def test_a_coil_change_whose_offset_ratio_is_subnormal_keeps_its_first_term(dT_a_int, expected):
    """Cooling room air 1e306 C below a 3e306 C dead state (``COP_ref = 4e304``, ``Q_r_int = 1e-36`` W) by 2.6e-18 K:
    ``r = D/T_in_K`` is -2.6e-324 and rounds to -4.94e-324, and the first term ``r*(T_in - T0)`` came out 9.88e-18 K
    instead of 5.2e-18 K (``X_out = 3.8e-36`` W, ``X_eff = 1.840``, ``X_c = -1.7e-36`` W).  By 1e-18 K ``r`` is -0 and
    ``X_out`` was 0.  The first term is ``D*(T_in - T0)/T_in_K`` rounded once from its exact value.  The expected values
    keep the model's flow and powers and take the signed offset as the temperature change (750-digit Decimals: at 100
    digits ``1 + r`` is 1)."""
    model = _model(
        AirSourceHeatPump_cooling,
        {"T0": 3e306, "T_a_room": 1e306, "COP_ref": 4e304, "Q_r_int": 1e-36, "dT_a_int": dT_a_int},
    )
    model.system_update()
    change = _decimal_change(model.dV_int, model.T_a_int_in_K, -model.dT_a_int, model.T0_K, 750)
    assert model.X_out == pytest.approx(float(change), rel=1e-12, abs=0)
    assert model.X_eff == pytest.approx(float(change / Decimal(model.X_in)), rel=1e-12, abs=0)
    assert model.X_c == pytest.approx(float(Decimal(model.X_in) - change), rel=1e-12, abs=0)
    for name, value in expected.items():
        assert getattr(model, name) == pytest.approx(value, rel=1e-6, abs=0), name
    # The model's flow carries the indoor heat to within the balance bound, so the indoor destruction at that flow is
    # -1.4e-16 of its terms exactly (2.6e-18 K); the rounded values stay within the bound of an efficiency near 1.
    bound = _excess_bound(model)
    assert model.X_eff <= 1.0 + bound
    assert model.X_c_int >= -bound * model.X_in_int
    assert model.X_c >= -bound * model.X_in
    for name in ("X_c_r", "X_c_ext", "X_c_exh"):
        assert getattr(model, name) >= 0.0, name


_REFRIGERANT_CASES = [
    (AirSourceHeatPump_cooling, {"T0": 1e40, "Q_r_int": 1e-16, "dT_a_ext": 1e20, "dT_r_ext": 2e20}, "1e40 C"),
    (AirSourceHeatPump_cooling, {"T0": 1e24, "Q_r_int": 1e-58, "dT_a_ext": 1e4, "dT_r_ext": 2e4}, "1e24 C"),
    (AirSourceHeatPump_cooling, {"T0": 1e40, "Q_r_int": 1e-58, "dT_a_ext": 1e20, "dT_r_ext": 2e20}, "1e40 C 1e-58 W"),
    (AirSourceHeatPump_cooling, {"T0": 1e100, "Q_r_int": 1e-58, "dT_a_ext": 1e80, "dT_r_ext": 2e80}, "1e100 C"),
    *(
        (
            cls,
            {
                "T0": 0.0,
                "T_a_room": 0.0,
                "Q_r_int": 1e-50,
                "dT_a_int": 1e-15,
                "dT_r_int": 2e-15,
                "dT_a_ext": 1e-15,
                "dT_r_ext": 2e-15,
            },
            f"{'cooling' if cls is AirSourceHeatPump_cooling else 'heating'} at the dead state",
        )
        for cls in MODELS
    ),
    (
        AirSourceHeatPump_cooling,
        {"T0": 2.0**-57, "T_a_room": 8.0 + 2.0**-49, "dT_a_int": 5.0, "dT_r_int": 8.0},
        "indoor offset rounded once",
    ),
    *(
        (
            cls,
            {
                "T0": 7.0,
                "T_a_room": 7.0,
                "Q_r_int": 1e-30,
                "dT_a_int": 5e-17,
                "dT_r_int": 1e-16,
                "dT_a_ext": 5e-17,
                "dT_r_ext": 1e-16,
            },
            f"{'cooling' if cls is AirSourceHeatPump_cooling else 'heating'} below the spacing at 7 C",
        )
        for cls in MODELS
    ),
]


@pytest.mark.parametrize(
    ("cls", "inputs"), [case[:2] for case in _REFRIGERANT_CASES], ids=[c[2] for c in _REFRIGERANT_CASES]
)
def test_the_refrigerant_exergy_takes_the_refrigerant_offset_from_the_inputs(cls, inputs):
    """The refrigerant heat carries ``Q*(T_r - T0)/T_r_K``.  Taken as ``1 - T0_K/T_r_K`` from the stored kelvin
    temperatures, the offset was lost wherever the refrigerant temperature rounds to the dead state: cooling at
    ``T0 = 1e40`` C, ``Q_r_int = 1e-16`` W with ``dT_r_ext = 2e20`` K stores ``T_r_ext_K = T0_K``, so ``X_r_ext`` was 0
    and the outdoor destruction -20.618270 W instead of +61.981730 W (``X_r_ext = 82.6`` W).  At ``T0 = T_a_room = 0``
    C with 2e-15 K refrigerant offsets the offsets vanish when 273.15 is added, and both unit destructions were
    negative (cooling and heating ``X_c_int = -1.8305e-68`` W instead of +5.4915e-68 W).  The outdoor offset is the
    signed ``dT_r_ext``, the indoor one ``T_a_room - T0`` with the signed ``dT_r_int``, summed exactly: rounding
    ``T_a_room - T0`` first loses ``T0 = 2**-57`` C against room air at ``8 + 2**-49`` C, 1/256 of an offset of
    ``2**-49`` K after an 8 K refrigerant offset.  Offsets of 1e-16 K about 7 C store both refrigerant temperatures at
    7 C; the lift of 2e-16 K and the refrigerant offsets still come from the inputs, so the run is not taken as having
    no lift and the refrigerant heats carry exergy.  The expected values keep the model's heats, flows and fan powers
    (200-digit Decimals, exact Celsius inputs)."""
    model = _model(cls, inputs)
    model.system_update()
    cooling = cls is AirSourceHeatPump_cooling
    with localcontext() as context:
        context.prec = 200
        T0 = Decimal(model.T0)
        room = Decimal(model.T_a_room)
        # T_r - T0 and T_r_K from the exact inputs; X_r_int is -Q_r_int*(...) in cooling, X_r_ext -Q_r_ext*(...) in
        # heating (the heat leaves the refrigerant there).
        offset_int = room - T0 + (-1 if cooling else 1) * Decimal(model.dT_r_int)
        offset_ext = (1 if cooling else -1) * Decimal(model.dT_r_ext)
        kelvin = Decimal("273.15")
        X_r_int = (-1 if cooling else 1) * Decimal(model.Q_r_int) * offset_int / (T0 + offset_int + kelvin)
        X_r_ext = (1 if cooling else -1) * Decimal(model.Q_r_ext) * offset_ext / (T0 + offset_ext + kelvin)
        change_int = _decimal_change(
            model.dV_int, model.T_a_int_in_K, (-1 if cooling else 1) * model.dT_a_int, model.T0_K, 200
        )
        change_ext = _decimal_change(
            model.dV_ext, model.T_a_ext_in_K, (1 if cooling else -1) * model.dT_a_ext, model.T0_K, 200
        )
        X_c_int = X_r_int + Decimal(model.E_fan_int) - change_int
        X_c_ext = X_r_ext + Decimal(model.E_fan_ext) - change_ext
    assert model.X_r_int == pytest.approx(float(X_r_int), rel=1e-12, abs=0)
    assert model.X_r_ext == pytest.approx(float(X_r_ext), rel=1e-12, abs=0)
    assert model.X_c_int == pytest.approx(float(X_c_int), rel=1e-12, abs=0)
    assert model.X_c_ext == pytest.approx(float(X_c_ext), rel=1e-12, abs=0)
    if inputs["T0"] == 1e40 and inputs["Q_r_int"] == 1e-16:
        assert model.X_r_ext == pytest.approx(82.6, rel=1e-12, abs=0)
        assert model.X_c_ext == pytest.approx(61.981730, rel=1e-7, abs=0)
    if inputs["T0"] == 0.0:
        assert model.X_c_int == pytest.approx(5.4915e-68, rel=1e-4, abs=0)
    assert model.X_eff <= 1.0
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name


_SUBNORMAL_LOADS = [
    pytest.param(
        AirSourceHeatPump_cooling,
        {"T0": 1e24, "Q_r_int": 5e-324, "dT_a_int": 0.0012, "dT_r_int": 0.002, "dT_a_ext": 0.001, "dT_r_ext": 0.002},
        "Q_r_int = 5e-324 W",
        id="cooling 5e-324 W",
    ),
    pytest.param(
        AirSourceHeatPump_heating,
        {
            "T0": 0.0,
            "T_a_room": 98.59556155707756,
            "Q_r_int": 4.4e-323,
            "dT_a_int": 0.007708396791552442,
            "dT_r_int": 0.02,
            "dT_a_ext": 0.0005,
            "dT_r_ext": 0.001,
        },
        "Q_r_int = 4.4e-323 W",
        id="heating 4.4e-323 W",
    ),
    pytest.param(
        AirSourceHeatPump_heating,
        _TINY_LIFT | {"dT_a_ext": 5e-21, "COP_ref": 1e10, "Q_r_int": 5e-324},
        "Q_r_int = 5e-324 W",
        id="heating 5e-324 W at a tiny lift",
    ),
    pytest.param(
        AirSourceHeatPump_cooling,
        _TINY_LIFT | {"dT_a_ext": 5e-21, "COP_ref": 1e20, "Q_r_int": 1e-305},
        "E_cmp = Q_r_int / COP = 0.0 W",
        id="cooling compressor power below the smallest float64",
    ),
    pytest.param(
        AirSourceHeatPump_heating,
        {"Q_r_int": 3e-308},
        "E_cmp = Q_r_int / COP = 7.96262522084142e-309 W",
        id="heating subnormal compressor power",
    ),
    pytest.param(
        AirSourceHeatPump_heating,
        {"T0": -30.0, "Q_r_int": 4e-308},
        "Q_r_ext = Q_r_int - E_cmp = 1.0993890849315114e-308 W",
        id="heating subnormal outdoor heat",
    ),
]


@pytest.mark.parametrize(("cls", "inputs", "named"), _SUBNORMAL_LOADS)
def test_a_load_or_compressor_power_below_the_smallest_normal_float_is_rejected(cls, inputs, named):
    """Below the smallest normal float64 (2.2e-308) a power keeps fewer digits than float64 does elsewhere, and the
    air-flow balance cannot be held to its relative bound: at 5e-324 W of cooling (``T0 = 1e24`` C) the carried heat
    was 1.477 times the load but both rounded to the same watts, and ``X_eff`` came out 1.220; at 4.4e-323 W of
    heating ``X_eff`` was 1.5.  A running unit's ``Q_r_int`` and ``E_cmp``, and a ``Q_r_ext`` that is not exactly 0,
    must be at least that value; otherwise :class:`ValueError` names the power, its value and the inputs, and the run
    publishes no exergy result.  A cooling load of 1e-305 W at a COP of 1.6e20 has no compressor power (it used to
    end in a zero ``COP_sys`` denominator)."""
    model = _model(cls, inputs)
    with pytest.raises(ValueError) as raised:
        model.system_update()
    message = str(raised.value)
    assert message.startswith(f"{cls.__name__}: ")
    assert named in message
    assert "below the smallest normal float64 (2.2250738585072014e-308 W)" in message
    assert f"Q_r_int={model.Q_r_int!r} W" in message
    for name in ("COP_sys", "dV_int", *_EXERGY_RESULTS):
        assert not hasattr(model, name), name


_STORED_LIFT = {"T0": 1e20, "T_a_room": 1e20, "dT_a_int": 10.0, "dT_a_ext": 10.0, "Q_r_int": 6000.0}


def test_the_carnot_limit_takes_the_refrigerant_lift_from_the_inputs():
    """At ``T0 = T_a_room = 1e20`` C a Celsius temperature is stored to a spacing of 16384 K.  With refrigerant offsets
    of 8191 K (indoor) and 24575 K (outdoor) the stored temperatures are 1e20 C and 1e20 C + 16384 K, a lift of 16384 K
    for a true one of 32766 K: the Carnot COP ``T_r_int_K/lift`` was 6.10e15 for a true 3.05e15, and a COP of 4.58e15
    (``COP_ref = 1.8e34``) was accepted although the refrigerant loop then destroys negative exergy (-6.5e-13 W with
    the refrigerant exergies of the input offsets).  The lift is the exact sum of the inputs, as the refrigerant
    exergies are, so that COP is rejected and half the Carnot COP runs with a non-negative loop destruction."""
    inputs = _STORED_LIFT | {"dT_r_int": 8191.0, "dT_r_ext": 24575.0}
    model = _model(AirSourceHeatPump_cooling, inputs | {"COP_ref": 1.8009522065555763e34})
    with pytest.raises(
        ValueError,
        match=re.escape("cooling COP 4577916132576452.0 exceeds the Carnot limit T_r_int_K/lift = 3051944088384300.5"),
    ):
        model.system_update()
    model = _model(AirSourceHeatPump_cooling, inputs | {"COP_ref": 6.00317402185192e33})
    model.system_update()
    with localcontext() as context:
        context.prec = 60
        loop = (
            Decimal(model.E_cmp)
            - Decimal(model.Q_r_int) * Decimal(8191) / Decimal(model.T_r_int_K)
            - Decimal(model.Q_r_ext) * Decimal(24575) / Decimal(model.T_r_ext_K)
        )
    assert model.X_c_r == pytest.approx(float(loop), rel=1e-9, abs=0)
    assert model.X_c_r > 0.0


def test_a_lift_below_the_spacing_of_the_stored_temperatures_is_not_taken_as_no_lift():
    """Refrigerant offsets of 8191 K on both sides of ``T0 = T_a_room = 1e20`` C store both refrigerant temperatures at
    1e20 C, and the run was rejected as having no lift although the lift is 16382 K.  It now runs at half the Carnot
    COP ``T_r_int_K/16382``."""
    from enex_analysis.tmhp.cop import calc_ASHP_cooling_COP

    inputs = _STORED_LIFT | {"dT_r_int": 8191.0, "dT_r_ext": 8191.0}
    probe = _model(AirSourceHeatPump_cooling, inputs)
    probe._derive_temperatures()
    assert probe.T_r_int == probe.T_r_ext
    per_rated = calc_ASHP_cooling_COP(probe.T_a_int_out_K, probe.T_a_ext_in_K, 6000.0, 20000.0, 1.0)
    model = _model(AirSourceHeatPump_cooling, inputs | {"COP_ref": 0.5 * probe.T_r_int_K / 16382.0 / per_rated})
    model.system_update()
    cop, half_carnot = model.COP, 0.5 * model.T_r_int_K / 16382.0
    assert cop == pytest.approx(half_carnot, rel=1e-12, abs=0)
    # The outlet air is stored at the room temperature as well; its offset from the dead state is -10 K, not 0.
    assert model.T_a_int_out == model.T_a_room
    with localcontext() as context:
        context.prec = 60
        T0_K = Decimal(model.T0) + Decimal(273.15)
        outlet = _decimal_stream_exergy(model.dV_int, Decimal(-10), T0_K - 10, T0_K)
        exhaust = _decimal_stream_exergy(model.dV_ext, Decimal(10), T0_K + 10, T0_K)
    assert model.X_a_int_out == pytest.approx(outlet, rel=1e-12, abs=0)
    assert model.X_a_ext_out == pytest.approx(exhaust, rel=1e-12, abs=0)
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name


def test_the_kelvin_values_of_a_room_just_above_absolute_zero_are_summed_from_the_inputs():
    """A Celsius temperature near -273.15 C is stored to a spacing of 5.7e-14 K, a large part of a kelvin value of
    3.25e-11 K.  Cooling a room at -273.1499999999675 C (``T0 = 4812`` C) with offsets of 7.4e-19 K (air) and 3.3e-18
    K (refrigerant) stored the refrigerant and outlet temperatures at the room temperature, so ``T_r_int_K`` was the
    room's kelvin value, 3.3e-18 K (1e-7 of it) too high.  With ``COP_ref = 4.538002710596607e-13`` the run returned an
    indoor destruction of -1.1e-7 of its terms (``X_c = -5.1e7*eps*X_in``) and ``X_eff = 1.0000000114``: its COP is
    above the Carnot COP of the true refrigerant temperature, which the guard took from the high one.  The kelvin
    value of each derived temperature is the exactly rounded sum of its input, its signed offset and the constant
    273.15 of ``C2K``, so that COP is rejected; 1e-6 lower it runs, and the refrigerant exergies match 60-digit
    Decimals of the exact inputs with that constant."""
    inputs = {
        "T0": 4812.012053063866,
        "T_a_room": -273.1499999999675,
        "dT_a_int": 7.396863238273025e-19,
        "dT_r_int": 3.30809889925773e-18,
        "dT_a_ext": 1.8934932800216927e-14,
        "dT_r_ext": 1.8934941143170345e-14,
        "Q_r_int": 2.2877144088656855e-49,
    }
    with pytest.raises(
        ValueError,
        match=re.escape(
            "cooling COP 6.382803897065474e-15 exceeds the Carnot limit T_r_int_K/lift = 6.382803246529111e-15"
        ),
    ):
        _model(AirSourceHeatPump_cooling, inputs | {"COP_ref": 4.538002710596607e-13}).system_update()
    model = _model(AirSourceHeatPump_cooling, inputs | {"COP_ref": 4.538002710596607e-13 * (1 - 1e-6)})
    model.system_update()
    assert model.T_r_int == model.T_a_room  # the stored Celsius refrigerant temperature is the room's
    assert model.T_r_int_K == math.fsum((model.T_a_room, -model.dT_r_int, 273.15))
    assert model.T_r_int_K < model.T_a_int_out_K < model.T_a_room_K
    with localcontext() as context:
        context.prec = 60
        kelvin = Decimal(273.15)
        room, T0 = Decimal(model.T_a_room), Decimal(model.T0)
        X_r_int = (
            Decimal(model.Q_r_int) * (T0 - room + Decimal(model.dT_r_int)) / (room - Decimal(model.dT_r_int) + kelvin)
        )
        X_r_ext = Decimal(model.Q_r_ext) * Decimal(model.dT_r_ext) / (T0 + Decimal(model.dT_r_ext) + kelvin)
    assert model.X_r_int == pytest.approx(float(X_r_int), rel=1e-12, abs=0)
    assert model.X_r_ext == pytest.approx(float(X_r_ext), rel=1e-12, abs=0)
    assert model.X_eff <= 1.0
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name


_SUBNORMAL_CARNOT = {"T_a_room": -273.1499999999999, "Q_r_int": 2.2250738585072014e-308, "dT_a_int": 1e-20}


@pytest.mark.parametrize(
    ("inputs", "cop", "limit"),
    [
        (
            {"T0": 1.7e308, "dT_r_int": 2e-20, "dT_a_ext": 1e16, "dT_r_ext": 2e16, "COP_ref": 9.390529491805485e-16},
            3.36e-322,
            3.36e-322,
        ),
        (
            {
                "T0": 1.5e308,
                "dT_r_int": 5.6463418860808014e-14,
                "dT_a_ext": 1e17,
                "dT_r_ext": 2e17,
                "COP_ref": 6.2776000000000004e-18,
            },
            5e-324,
            5e-324,
        ),
    ],
    ids=["0.48 percent above", "95 percent above"],
)
def test_a_cop_above_a_subnormal_carnot_limit_is_rejected(inputs, cop, limit):
    """Cooling a room at -273.1499999999999 C against ``T0`` beyond 1e308 C has a Carnot COP below the smallest
    normal float64.  The exact limits 3.3437e-322 and 2.5333e-324 round to the float64 values 3.36e-322 and 5e-324,
    which the correlation's COP also rounds to; the rounded quotient admitted them, and the runs returned ``X_eff =
    1.00476`` and a refrigerant-loop destruction of -0.95 of the electric input.  ``COP*lift > T_r_int_K`` is decided
    on the exact sums of the inputs, so both are rejected; the message gives the COP and the rounded limit."""
    model = _model(AirSourceHeatPump_cooling, _SUBNORMAL_CARNOT | inputs)
    assert Fraction(cop) > _exact_carnot(model)
    with pytest.raises(
        ValueError, match=re.escape(f"cooling COP {cop!r} exceeds the Carnot limit T_r_int_K/lift = {limit!r}")
    ):
        model.system_update()
    for name in ("COP", *_EXERGY_RESULTS):
        assert not hasattr(model, name), name


def test_a_cop_below_a_subnormal_carnot_limit_is_accepted():
    """The same smallest subnormal COP with the indoor refrigerant 8e-16 K above absolute zero (``dT_r_int`` 4.2e-16 K
    smaller) is below the exact limit 5.33e-324 and runs, with a positive refrigerant-loop destruction."""
    inputs = {
        "T0": 1.5e308,
        "dT_r_int": 5.6043418860808014e-14,
        "dT_a_ext": 1e17,
        "dT_r_ext": 2e17,
        "COP_ref": 1.3216e-17,
    }
    model = _model(AirSourceHeatPump_cooling, _SUBNORMAL_CARNOT | inputs)
    model.system_update()
    assert model.COP == 5e-324
    assert Fraction(model.COP) <= _exact_carnot(model)
    assert model.X_c_r > 0.0


_HOT_AIR = {
    "T0": -273.1499999999999,
    "T_a_room": 1e281,
    "dT_r_int": 2e280,
    "dT_a_ext": 2e281,
    "dT_r_ext": 3e281,
    "Q_r_int": 1e-25,
    "COP_ref": 1e279,
}


@pytest.mark.parametrize("dT_a_int", [1e279, 1e280], ids=["1e279 K", "1e280 K"])
def test_the_exergy_of_air_far_above_the_dead_state_takes_its_per_flow_value_first(dT_a_int):
    """Cooling room air at 1e281 C against a dead state 5.7e-14 K above absolute zero: the outdoor inlet is the dead
    state, so the outdoor outlet's flow exergy ``X_a_ext_out`` equals the change ``X_out_ext``.  Multiplied out from
    the left, ``c_a*rho_a*dV*T0_K`` rounded to the subnormal 1.13e-319 before ``x - log1p(x)`` (x = 3.5e294) scaled its
    error up: ``X_a_ext_out`` was 3.973669e-25 W against 3.973600e-25 W, 1.7e-5 off, and the indoor flows 3e-6.  The
    per-flow exergy ``(T - T0) - T0_K*log1p(x)`` is formed first and its product with ``c_a``, ``rho_a`` and ``dV``
    rounded once.  The three flow exergies match 120-digit Decimals at the model's flows."""
    model = _model(AirSourceHeatPump_cooling, _HOT_AIR | {"dT_a_int": dT_a_int})
    model.system_update()
    with localcontext() as context:
        context.prec = 120
        kelvin = Decimal(273.15)
        T0 = Decimal(model.T0)
        T0_K = T0 + kelvin
        for name, flow, T in (
            ("X_a_int_in", model.dV_int, Decimal(model.T_a_room)),
            ("X_a_int_out", model.dV_int, Decimal(model.T_a_room) - Decimal(model.dT_a_int)),
            ("X_a_ext_out", model.dV_ext, T0 + Decimal(model.dT_a_ext)),
        ):
            want = _decimal_stream_exergy(flow, T - T0, T + kelvin, T0_K)
            assert getattr(model, name) == pytest.approx(want, rel=2.5e-16, abs=0), name
    assert model.X_a_ext_out == pytest.approx(model.X_out_ext, rel=2.5e-16, abs=0)


def test_a_stream_whose_kelvin_ratio_is_subnormal_takes_the_difference_of_the_logs():
    """Room air 5.7e-14 K above absolute zero against ``T0 = 1e308`` C has a kelvin ratio of 5.7e-322, a subnormal
    with two significant digits, and ``ln`` of it was 6.2e-7 off (both indoor flow exergies 1.6436512e23 W).  Below
    the smallest normal float64 the log of the ratio is ``ln(T_K) - ln(T0_K)``; the flow exergies match 120-digit
    Decimals at the model's flow."""
    model = _model(
        AirSourceHeatPump_cooling,
        {
            "T0": 1e308,
            "T_a_room": -273.1499999999999,
            "Q_r_int": 2.2250738585072014e-308,
            "dT_a_int": 1e-20,
            "dT_r_int": 2e-20,
            "dT_a_ext": 1e16,
            "dT_r_ext": 2e16,
            "COP_ref": 9.390529491805485e-16,
        },
    )
    model.system_update()
    assert model.T_a_int_in_K / model.T0_K < sys.float_info.min
    with localcontext() as context:
        context.prec = 120
        kelvin = Decimal(273.15)
        T0 = Decimal(model.T0)
        for name, T in (
            ("X_a_int_in", Decimal(model.T_a_room)),
            ("X_a_int_out", Decimal(model.T_a_room) - Decimal(model.dT_a_int)),
        ):
            want = _decimal_stream_exergy(model.dV_int, T - T0, T + kelvin, T0 + kelvin)
            assert getattr(model, name) == pytest.approx(want, rel=2.5e-16, abs=0), name


def test_a_stream_exergy_whose_per_flow_value_passes_float64_is_formed_scaled():
    """Room air at 20 C against ``T0 = 1.7e308`` C: the per-flow exergy ``(T - T0) - T0_K*ln(T_K/T0_K)`` is 1.2e311
    K, past float64, while the indoor inlet carries 1.2e10 W at its 8e-305 m3/s.  The per-flow value is then formed
    scaled by 2**-64 and the scale passed to the rounded product; the indoor flow exergies match 120-digit Decimals."""
    model = _model(
        AirSourceHeatPump_cooling,
        {
            "T0": 1.7e308,
            "T_a_room": 20.0,
            "Q_r_int": 1e-300,
            "dT_a_ext": 1e305,
            "dT_r_ext": 1.1e305,
            "COP_ref": 2.2960333313738173,
        },
    )
    model.system_update()
    with localcontext() as context:
        context.prec = 120
        kelvin = Decimal(273.15)
        T0 = Decimal(model.T0)
        assert (Decimal(model.T_a_room) - T0) - (T0 + kelvin) * (
            (Decimal(model.T_a_room) + kelvin) / (T0 + kelvin)
        ).ln() > Decimal(sys.float_info.max)
        for name, T in (
            ("X_a_int_in", Decimal(model.T_a_room)),
            ("X_a_int_out", Decimal(model.T_a_room) - Decimal(model.dT_a_int)),
        ):
            want = _decimal_stream_exergy(model.dV_int, T - T0, T + kelvin, T0 + kelvin)
            assert getattr(model, name) == pytest.approx(want, rel=2.5e-16, abs=0), name


@pytest.mark.parametrize(("dT_a_int", "load"), [(0.07, 100.0), (0.1, 50.0)])
def test_a_coil_change_whose_per_flow_series_term_is_subnormal_is_rounded_once(dT_a_int, load):
    """Cooling at ``T0 = T_a_room = 1e306`` C: the indoor inlet is the dead state, so the change is the series term
    ``c_a*rho_a*dV*T0_K*D**2/T_in_K**2*S(r)`` alone.  Per unit flow it is ``D**2/T0_K*S(r)``, 2.45e-309 K for 0.07 K
    (``S(r)`` is about 0.5; the squared quotient ``D**2/T0_K`` is 4.9e-309 K), a subnormal, while the change is 1.3e-306
    W.  Formed per unit flow first it carried the subnormal spacing (3.1e-16
    relative); taken with ``c_a*rho_a*dV`` as one product rounded once, the change matches the 700-digit Decimal at
    the model's flow and dead-state kelvin value to the float64 rounding."""
    from enex_analysis.tmhp.cop import calc_ASHP_cooling_COP

    model = _model(
        AirSourceHeatPump_cooling,
        {"T0": 1e306, "T_a_room": 1e306, "dT_a_int": dT_a_int, "Q_r_int": load},
    )
    model._derive_temperatures()
    per_rated = calc_ASHP_cooling_COP(model.T_a_int_out_K, model.T_a_ext_in_K, load, model.Q_r_max, 1.0)
    model.COP_ref = 3.0 / per_rated
    model.system_update()
    assert dT_a_int**2 / model.T0_K < sys.float_info.min
    with localcontext() as context:
        context.prec = 700
        d = -Decimal(dT_a_int)
        T0_K = Decimal(model.T0_K)
        want = (
            Decimal(c_a)
            * Decimal(rho_a)
            * Decimal(model.dV_int)
            * (d - T0_K * (1 + d / Decimal(model.T_a_int_in_K)).ln())
        )
        outlet = _decimal_stream_exergy(model.dV_int, d, T0_K + d, T0_K)
    assert model.X_out_int == pytest.approx(float(want), rel=U, abs=0)
    # The outlet flow exergy has the same subnormal per-flow value (T - T0)**2/T0_K*S(x) and is rounded once as well.
    assert model.X_a_int_out == pytest.approx(outlet, rel=U, abs=0)


def test_exergy_products_that_no_model_input_reaches_are_rounded_once():
    """Branches the model cannot reach, called directly.  The air exergy products are at least the coil heat, which
    is a normal float64, so ``c_a*rho_a*dV*T0_K`` of a stream below half the dead state is not subnormal in a run;
    a kelvin ratio below the smallest normal needs an inlet beyond 4.5e307 times its outlet; and ``T0_K*log1p(r)``
    of a coil change passes float64 only with a dead state far above the inlet.  Each matches the Decimal of its
    form: left to right the stream product was subnormal (1.2e-310) before its last factor, the plain log of the
    ratio 5.7e-322 has two digits, and ``D - T0_K*log1p(r)`` was ``-inf``."""
    from types import SimpleNamespace

    from enex_analysis.enex_engine import _air_exergy, _air_exergy_change

    hp = SimpleNamespace(Q_r_int=1.0)
    with localcontext() as context:
        context.prec = 120
        # A stream at 1e-264 K against a dead state at 1e-3 K with a subnormal flow: x = -1, the ratio branch, and an
        # exergy of 7.4e-308 W, a normal float64.
        T0 = -273.149
        T0_K = T0 + 273.15
        T_K = 1e-264
        difference = T_K - T0_K
        got = _air_exergy(1e-310, T_K - 273.15, T_K, difference, T0, T0_K, "indoor-unit inlet", hp)
        want = _decimal_stream_exergy(1e-310, Decimal(difference), Decimal(T_K), Decimal(T0_K))
        assert got == pytest.approx(want, rel=2 * U, abs=0)
        # Cooling from a 1e308 C inlet at the dead state to an outlet 5.7e-14 K above absolute zero: r = -1, and the
        # first term is 0, so the change is c_a*rho_a*dV*T0_K*(r - ln(T_out_K/T_in_K)).
        T_out_K = 5.7e-14
        got = _air_exergy_change(1e-10, 1e308, -1e308, T_out_K, 1e308, 1e308, "indoor unit", hp)
        T_in_K = 1e308 + 273.15
        r = -1e308 / T_in_K
        ratio = Decimal(T_out_K) / Decimal(T_in_K)
        want = Decimal(c_a) * Decimal(rho_a) * Decimal(1e-10) * Decimal(1e308) * (Decimal(r) - ratio.ln())
        assert got == pytest.approx(float(want), rel=4 * U, abs=0)
        # Heating air at 1 K by 1e308 K against a dead state at 1.7e308 C: T0_K*log1p(r) is beyond float64.
        T_in = -272.15
        T_in_K = T_in + 273.15
        got = _air_exergy_change(1e-10, T_in, 1e308, T_in_K + 1e308, 1.7e308, 1.7e308, "indoor unit", hp)
        D = Decimal(1e308)
        want = Decimal(c_a) * Decimal(rho_a) * Decimal(1e-10) * (D - Decimal(1.7e308) * (1 + D / Decimal(T_in_K)).ln())
        assert math.isfinite(got)
        assert got == pytest.approx(float(want), rel=4 * U, abs=0)


def _decimal_stream_exergy(dV: float, offset: Decimal, T_K: Decimal, T0_K: Decimal) -> float:
    """``c_a*rho_a*dV*((T - T0) - T0_K*ln(T_K/T0_K))`` in the current Decimal context."""
    return float(Decimal(c_a) * Decimal(rho_a) * Decimal(dV) * (offset - T0_K * (T_K / T0_K).ln()))


def test_air_cooled_below_half_its_kelvin_temperature_near_absolute_zero_takes_the_summed_outlet():
    """Cooling room air 3.25e-11 K above absolute zero by 2e-11 K (``r = -0.62``) takes the change from the ratio of
    the outlet and inlet kelvin temperatures.  The stored Celsius outlet is rounded to 5.7e-14 K, so its kelvin value
    ``C2K(T_a_int_out)`` = 1.24487e-11 K is 7e-4 below the exact 1.24576e-11 K; the outlet kelvin value is the exactly
    rounded sum of the inputs, and the change and the outlet flow exergy match 60-digit Decimals of the exact inputs
    (with the constant 273.15 of ``C2K``)."""
    inputs = {
        "T0": 4812.012053063866,
        "T_a_room": -273.1499999999675,
        "dT_a_int": 2e-11,
        "dT_r_int": 3e-11,
        "dT_a_ext": 1.8934932800216927e-14,
        "dT_r_ext": 1.8934941143170345e-14,
        "Q_r_int": 2.2877144088656855e-49,
        "COP_ref": 1.7180202198280953e-14,
    }
    model = _model(AirSourceHeatPump_cooling, inputs)
    model.system_update()
    assert -model.dT_a_int / model.T_a_int_in_K < -0.5
    with localcontext() as context:
        context.prec = 60
        kelvin = Decimal(273.15)
        room, T0, d = Decimal(model.T_a_room), Decimal(model.T0), -Decimal(model.dT_a_int)
        T0_K = T0 + kelvin
        change = Decimal(c_a) * Decimal(rho_a) * Decimal(model.dV_int) * (d - T0_K * (1 + d / (room + kelvin)).ln())
        outlet = _decimal_stream_exergy(model.dV_int, room + d - T0, room + d + kelvin, T0_K)
    assert model.X_out_int == pytest.approx(float(change), rel=1e-12, abs=0)
    assert model.X_a_int_out == pytest.approx(outlet, rel=1e-12, abs=0)
    assert model.X_eff <= 1.0
    for name in _DESTRUCTIONS:
        assert getattr(model, name) >= 0.0, name


_NEAR_CARNOT = {
    # COP 2.3e-16 below the exact Carnot COP: X_eff one spacing above 1.
    "far from the dead state": {
        "T0": 3.10435566721324e165,
        "T_a_room": 1.0347852224044133e165,
        "dT_a_int": 3.0589104669671854e79,
        "dT_r_int": 3.012210072604053e80,
        "dT_a_ext": 3.4822243390333672e44,
        "dT_r_ext": 5.689703339087816e44,
        "Q_r_int": 1.3861545662376023e-195,
        "COP_ref": 4.2736629685302254e163,
    },
    # A subnormal indoor flow, 7.9e-310 m3/s: X_eff 31 spacings above 1, the carried heat 7.1e-15 above Q_a_int.
    "subnormal flow": {
        "T0": 3e25,
        "T_a_room": 1e25,
        "dT_a_int": 0.2573692996386538,
        "dT_r_int": 0.5147385992773076,
        "dT_a_ext": 0.5147385992773076,
        "dT_r_ext": 1.0294771985546152,
        "Q_r_int": 2.5078230140280104e-307,
        "COP_ref": 4.13e23,
    },
    # Ordinary temperatures and a normal flow, 4.7e-56 m3/s: X_eff two spacings above 1.
    "ordinary temperatures": {
        "T0": 31.639071805101636,
        "T_a_room": 17.020695925390747,
        "dT_a_int": 2.3914840805188644e-22,
        "dT_r_int": 4.782968161037729e-22,
        "dT_a_ext": 4.782968161037729e-22,
        "dT_r_ext": 9.565936322075458e-22,
        "Q_r_int": 1.3836108795391935e-74,
        "COP_ref": 33.998628682713225,
    },
}

# Further cases of the bound: a normal flow 32 spacings above 1, the fan heat cancelling the load, and heating.
_BOUND_CASES = {
    **{name: (AirSourceHeatPump_cooling, inputs) for name, inputs in _NEAR_CARNOT.items()},
    # A normal indoor flow, 1.44e-306 m3/s: X_eff 32 spacings above 1, as with a subnormal flow.
    "normal flow, 32 spacings": (
        AirSourceHeatPump_cooling,
        {
            "T0": 1.9246422406029227e28,
            "T_a_room": 1.767986992513519e27,
            "dT_a_int": 2.3847718390335718e-05,
            "dT_r_int": 4.7695436780671435e-05,
            "dT_a_ext": 4.7695436780671435e-05,
            "dT_r_ext": 9.539087356134287e-05,
            "Q_r_int": 4.233478333739376e-308,
            "COP_ref": 3.8070270121353926e25,
        },
    ),
    # The indoor fan's heat equals the load: E_fan_int = 200 W, Q_a_int = 0 W, the COP 1.9e-16 below the exact Carnot
    # COP.  A bound normalised by |Q_a_int| divides by zero here.
    "fan heat equal to the load": (
        AirSourceHeatPump_cooling,
        {"Q_r_int": 200.0, "dT_a_int": 1e-17, "COP_ref": 12.03462333333333},
    ),
    # The fan heat exceeds the load by one rounding: Q_a_int = -5.7e-14 W.
    "fan heat above the load": (
        AirSourceHeatPump_cooling,
        {"Q_r_int": 500.0, "dT_a_int": 1e-17, "COP_ref": 12.03462333333333},
    ),
    # The fan heat 7.9e-8 W short of the load (E_fan_int = 199.999999921 W): the old bound was 1.8e-5.
    "fan heat near the load": (AirSourceHeatPump_cooling, {"Q_r_int": 200.0, "dT_a_int": 1e-10, "COP_ref": 4.0}),
    # Heating near its exact Carnot COP with a tiny flow, 1.7e-296 m3/s: X_eff 26 spacings above 1.
    "heating near the Carnot COP": (
        AirSourceHeatPump_heating,
        {
            "T0": -24.987984918140395,
            "T_a_room": 285.71478699465496,
            "dT_a_int": 6.283383274346982e-14,
            "dT_r_int": 1.2566766548693965e-13,
            "dT_a_ext": 1.2566766548693965e-13,
            "dT_r_ext": 2.513353309738793e-13,
            "Q_r_int": 1.3242433907577825e-306,
        },
    ),
    # Heating with the indoor fan's heat (275 W) above the load (100 W): Q_a_int = Q_r_int + E_fan_int.
    "heating with fan heat above the load": (AirSourceHeatPump_heating, {"Q_r_int": 100.0, "dT_a_int": 0.3}),
    # Heating near its exact Carnot COP at ordinary temperatures with a normal flow.
    "heating at ordinary temperatures": (
        AirSourceHeatPump_heating,
        {
            "T0": 15.174845351849108,
            "T_a_room": 89.8141562508227,
            "dT_a_int": 0.00017326583499986523,
            "dT_r_int": 0.00034653166999973047,
            "dT_a_ext": 0.00034653166999973047,
            "dT_r_ext": 0.0006930633399994609,
            "Q_r_int": 2.3379108594297026e-108,
        },
    ),
    # Heating a 1e308 W load at COP 1: the balance terms add past float64 and the solver scales each by 2**-48 before
    # adding (tolerance 7.1e293 W).  X_out and X_in are 1e308 W and differ from the bound by 4.2e8 W, which needs more
    # than 300 digits to resolve.
    "heating with terms past float64": (
        AirSourceHeatPump_heating,
        {"T0": -31.0, "Q_r_int": 1e308, "Q_r_max": 1.7562514862475494e308, "dT_a_int": 4e304, "dT_r_int": 4.4e304},
    ),
}


@pytest.mark.parametrize(("cls", "inputs"), list(_BOUND_CASES.values()), ids=list(_BOUND_CASES))
def test_the_efficiency_stays_within_the_bound_of_the_indoor_flow_balance(cls, inputs):
    """At a COP at or below the exact Carnot COP the efficiency is at most 1 in exact arithmetic at the exact flow.  The
    indoor flow balance admits a residual ``t``, so in exact arithmetic at the model's flow, fan powers and COP
    ``X_eff <= 1 + t/Q_r_int`` and ``X_out - X_in <= t/COP_Carnot`` (:func:`_excess_bound`); this is checked on
    600-digit Decimals, also where the fan heat cancels the load (``Q_a_int = 0``) and where the balance terms add past
    float64 (``Q_r_int = 1e308`` W).  The stored ``X_eff`` is
    ``X_out/X_in`` rounded, not clipped, ``X_out`` matches the Decimal, and with the model's roundings
    (``ROUNDING_ALLOWANCE``) ``X_eff`` and ``X_c`` stay within the bound: the subnormal flow is 31 spacings above 1,
    the normal flow of 1.44e-306 m3/s 32.  The flow meets the balance bound as the solver evaluates it."""
    model = _model(cls, inputs)
    model.system_update()
    heating = cls is AirSourceHeatPump_heating
    carnot = _exact_carnot(model)
    assert Fraction(model.COP) <= carnot
    residual = _exact_balance_residual(model)
    assert residual <= _residual_bound(model)
    with localcontext() as context:
        context.prec = 600
        kelvin = Decimal(273.15)
        room, T0 = Decimal(model.T_a_room), Decimal(model.T0)
        d = Decimal(model.dT_a_int) if heating else -Decimal(model.dT_a_int)
        X_out = (
            Decimal(c_a)
            * Decimal(rho_a)
            * Decimal(model.dV_int)
            * (d - (T0 + kelvin) * ((room + kelvin + d) / (room + kelvin)).ln())
        )
        X_in = Decimal(model.E_fan_int) + Decimal(model.Q_r_int) / Decimal(model.COP) + Decimal(model.E_fan_ext)
        t = Decimal(residual.numerator) / Decimal(residual.denominator)
        assert X_out / X_in <= 1 + t / Decimal(model.Q_r_int)
        assert X_out - X_in <= t * Decimal(carnot.denominator) / Decimal(carnot.numerator)
    assert model.X_out == pytest.approx(float(X_out), rel=4 * U, abs=0)
    assert model.X_eff == model.X_out / model.X_in
    bound = _excess_bound(model) + ROUNDING_ALLOWANCE
    assert Fraction(model.X_eff) <= 1 + bound
    assert -Fraction(model.X_c) <= bound * Fraction(model.X_in)
    carried = c_a * rho_a * model.dT_a_int * model.dV_int
    air_heat = model.Q_r_int + model.E_fan_int if heating else model.Q_r_int - model.E_fan_int
    assert abs(carried - air_heat) <= _float_tolerance(model)
