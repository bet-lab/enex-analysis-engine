"""Scalar inputs: NumPy durations are not numbers, and a number beyond float64 is named.

* ``np.timedelta64`` is registered as an integer, so ``numbers.Real`` accepted it and a conversion
  returned the raw tick count (500 ns ran as 500 s) or failed without the input name.
* An integer of 10**400 raised ``OverflowError`` in the conversion, before the runner's error handling.
"""

from fractions import Fraction

import numpy as np
import pytest

from enex_analysis._inputs import as_float64, as_python_float
from enex_analysis.components import ElectricHeater, Fan, Pump
from enex_analysis.enex_engine import AirSourceHeatPump_cooling, AirSourceHeatPump_heating
from enex_analysis.simulation_runner import simulate_ashp_step

FAN = Fan()
PUMP = Pump()
HUGE = 10**400  # far above the largest float64, 1.8e308


def _forms(value):
    """The scalar, lists, a tuple and arrays holding ``value``."""
    return {
        "scalar": value,
        "list": [value],
        "tuple": (value,),
        "nested list": [[value, value]],
        "ndarray": np.array([value]),
        "0-d ndarray": np.array(value),
    }


FORMS = list(_forms(np.timedelta64(1, "s")))

# Duration and date scalars of several units: none of them is a number.
DURATIONS: dict[str, object] = {
    "timedelta64[ns]": np.timedelta64(500, "ns"),
    "timedelta64[us]": np.timedelta64(500, "us"),
    "timedelta64[s]": np.timedelta64(500, "s"),
}
DURATIONS["timedelta64[D]"] = np.timedelta64(2, "D")
DURATIONS["datetime64[s]"] = np.datetime64("2022-01-01T00:00:00")


# --- durations -----------------------------------------------------------------------------


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s", "D"])
def test_a_duration_scalar_is_not_a_real_number(unit):
    with pytest.raises(TypeError, match="elapsed"):
        as_python_float("elapsed", np.timedelta64(500, unit))
    with pytest.raises(TypeError, match="elapsed"):
        as_python_float("elapsed", np.datetime64(500, unit))


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("label", sorted(DURATIONS))
def test_flow_arrays_reject_durations_in_every_form(label, form):
    value = _forms(DURATIONS[label])[form]
    for call in (FAN.get_pressure, FAN.get_efficiency):
        with pytest.raises(TypeError, match="dV_fan"):
            call(FAN.fan1, value)
    with pytest.raises(TypeError, match="dV_pmp"):
        PUMP.get_efficiency(PUMP.pump1, value)
    with pytest.raises(TypeError, match="elapsed"):
        as_float64("elapsed", value)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("label", sorted(DURATIONS))
def test_scalar_fan_and_pump_operands_reject_durations_in_every_form(label, form):
    value = _forms(DURATIONS[label])[form]
    with pytest.raises(TypeError, match="dV_fan"):
        FAN.get_power(FAN.fan1, value)
    with pytest.raises(TypeError, match="slope"):
        FAN.monotone_breakpoints(FAN.fan1, value)
    with pytest.raises(TypeError, match="V_pmp"):
        PUMP.get_power(PUMP.pump1, value, 50000.0)
    with pytest.raises(TypeError, match="dP_pmp"):
        PUMP.get_power(PUMP.pump1, 0.001, value)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("label", sorted(DURATIONS))
@pytest.mark.parametrize("cls", [AirSourceHeatPump_cooling, AirSourceHeatPump_heating, ElectricHeater])
def test_model_inputs_reject_durations_in_every_form_naming_the_attribute(cls, label, form):
    value = _forms(DURATIONS[label])[form]
    for name in cls._SCALAR_INPUTS:
        model = cls()
        setattr(model, name, value)
        with pytest.raises(TypeError, match=f"{cls.__name__}.{name}"):
            model.system_update()


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("label", sorted(DURATIONS))
def test_runner_load_and_temperature_reject_durations_in_every_form(label, form):
    value = _forms(DURATIONS[label])[form]
    with pytest.raises(TypeError, match="q_load"):
        simulate_ashp_step((0, value, 20.0))
    with pytest.raises(TypeError, match="t0_val"):
        simulate_ashp_step((0, 5000.0, value))


def test_the_duration_that_used_to_run_as_500_seconds_is_rejected():
    """``timedelta64(500, "ns")`` gave ``ElectricHeater.dt = 500.0`` and a 500 W Cooling row."""
    heater = ElectricHeater()
    heater.dt = np.timedelta64(500, "ns")
    with pytest.raises(TypeError, match="ElectricHeater.dt"):
        heater.system_update()
    with pytest.raises(TypeError, match="q_load"):
        simulate_ashp_step((0, np.timedelta64(500, "ns"), 20.0))


# --- a number beyond float64 -------------------------------------------------------------------


@pytest.mark.parametrize("value", [HUGE, -HUGE, Fraction(HUGE, 3)], ids=["10**400", "-10**400", "Fraction"])
def test_a_number_beyond_float64_is_a_value_error_naming_the_input(value):
    with pytest.raises(ValueError, match="elapsed") as info:
        as_python_float("elapsed", value)
    assert not isinstance(info.value, OverflowError)
    assert len(str(info.value)) < 300  # the 400-digit number is not echoed
    with pytest.raises(ValueError, match="elapsed"):
        as_float64("elapsed", [1.0, value])


@pytest.mark.parametrize("value", [HUGE, -HUGE])
def test_the_runner_rejects_an_unrepresentable_load_and_temperature_naming_the_input(value):
    with pytest.raises(ValueError, match="q_load"):
        simulate_ashp_step((0, value, 20.0))
    with pytest.raises(ValueError, match="t0_val"):
        simulate_ashp_step((0, 100, value))
    with pytest.raises(ValueError, match="t0_val"):
        simulate_ashp_step((0, -100, value))


@pytest.mark.parametrize("cls", [AirSourceHeatPump_cooling, AirSourceHeatPump_heating, ElectricHeater])
def test_a_model_input_beyond_float64_is_a_value_error_naming_the_attribute(cls):
    for name in cls._SCALAR_INPUTS:
        model = cls()
        setattr(model, name, HUGE)
        with pytest.raises(ValueError, match=f"{cls.__name__}.{name}"):
            model.system_update()


@pytest.mark.parametrize("bad", ["1", None, True, 1j, np.array([1.0])], ids=repr)
def test_invalid_types_stay_type_errors(bad):
    with pytest.raises(TypeError, match="elapsed"):
        as_python_float("elapsed", bad)


# --- arrays inside lists and tuples -----------------------------------------------------------

_INNER_ARRAYS = {
    "timedelta64[ns]": np.array([1], dtype="timedelta64[ns]"),
    "datetime64[ns]": np.array([1], dtype="datetime64[ns]"),
    "empty timedelta64[ns]": np.array([], dtype="timedelta64[ns]"),
    "empty object": np.array([], dtype=object),
    "float64": np.array([0.001]),
    "0-d float64": np.array(0.001),
}


def _containers(inner):
    """A list, a tuple and mixed containers holding the array ``inner`` next to a valid real flow."""
    return {
        "list": [inner],
        "tuple": (inner,),
        "mixed list": [0.001, inner],
        "mixed tuple": (inner, 0.001),
        "nested list": [[0.001], [inner]],
    }


@pytest.mark.parametrize("container", list(_containers(None)))
@pytest.mark.parametrize("inner", list(_INNER_ARRAYS))
def test_an_array_inside_a_list_or_tuple_is_not_a_scalar(inner, container):
    """``get_pressure(fan1, [np.array([1], dtype="timedelta64[ns]")])`` materialised the list as an object array,
    which unboxed the duration into the tick count 1, and returned the pressure at 1 m3/s; a pump saw an
    out-of-range flow, and empty inner arrays skipped the element check.  A list or tuple holds scalars."""
    value = _containers(_INNER_ARRAYS[inner])[container]
    for call in (FAN.get_pressure, FAN.get_efficiency):
        with pytest.raises(TypeError, match=r"dV_fan element must be a real number, got ndarray"):
            call(FAN.fan1, value)
    with pytest.raises(TypeError, match=r"dV_pmp element must be a real number, got ndarray"):
        PUMP.get_efficiency(PUMP.pump1, value)


@pytest.mark.parametrize(
    "shape", [[], (), [[]], [1, 2], (1, np.float32(2)), [[1], [2]]], ids=["[]", "()", "[[]]", "list", "tuple", "nested"]
)
def test_lists_and_tuples_of_real_scalars_still_work(shape):
    """Containers of real scalars, empty ones included, give the result of the equal float64 array."""

    def scaled(value, unit):
        if isinstance(value, (list, tuple)):
            return type(value)(scaled(item, unit) for item in value)
        return value * unit

    for call, curve, unit in (
        (FAN.get_pressure, FAN.fan1, 1.0),
        (FAN.get_efficiency, FAN.fan1, 1.0),
        (PUMP.get_efficiency, PUMP.pump1, 0.0006),
    ):
        value = scaled(shape, unit)
        expected = np.array(value, dtype=np.float64)
        result = call(curve, value)
        assert np.shape(result) == expected.shape
        assert np.array_equal(result, call(curve, expected))


def test_a_ragged_list_is_a_type_error():
    with pytest.raises(TypeError, match="dV_fan must be a rectangular nesting"):
        FAN.get_pressure(FAN.fan1, [[0.001, 0.002], [0.003]])


@pytest.mark.parametrize(
    "over",
    [
        {"UA_design": 0.0},
        {"UA_design": float("nan")},
        {"UA_design": float("inf")},
        {"exponent": -0.1},
        {"exponent": float("nan")},
        {"exponent": float("inf")},
        {"A_cross": 0.0},
        {"A_cross": None},
        {"dV_fan_design": 0.0},
        {"dV_fan_design": float("nan")},
        {"UA_design": None},
    ],
    ids=lambda over: "-".join(f"{k}={v}" for k, v in over.items()),
)
def test_hx_target_heat_reports_an_invalid_ua_scaling_input_as_not_converged(over):
    """Inputs TMHP's UA scaling rejects give the failure result (converged False, NaN), like ``UA_design = 0``."""
    from enex_analysis.enex_functions import calc_HX_perf_for_target_heat

    base = dict(Q_ref_target=3000.0, T_a_in_C=7.0, T_ref_sat_K=273.15, A_cross=0.5, UA_design=1000.0, dV_fan_design=1.0)
    out = calc_HX_perf_for_target_heat(**(base | over))
    assert out["converged"] is False
    assert all(np.isnan(out[key]) for key in ("dV_fan", "UA", "Q_air", "epsilon"))


@pytest.mark.parametrize("name", ["dV_fan_design", "exponent"])
def test_hx_target_heat_without_a_search_number_raises(name):
    """A missing design flow (search bracket) or exponent (UA scaling inside the search) raises ``TypeError``."""
    from enex_analysis.enex_functions import calc_HX_perf_for_target_heat

    base = dict(Q_ref_target=3000.0, T_a_in_C=7.0, T_ref_sat_K=273.15, A_cross=0.5, UA_design=1000.0, dV_fan_design=1.0)
    with pytest.raises(TypeError):
        calc_HX_perf_for_target_heat(**(base | {name: None}))


@pytest.mark.parametrize(
    ("Q_ref_target", "converged", "UA"),
    [(5e-7, True, 0.0), (-5e-7, True, 0.0), (3000.0, False, None)],
    ids=["below-threshold", "below-threshold-negative", "ordinary-target"],
)
def test_hx_target_heat_below_a_microwatt_returns_the_zero_load_result_without_checking_the_scaling(
    Q_ref_target, converged, UA
):
    """A target under 1e-6 W exits before the search: invalid UA scaling inputs are not read, unlike an ordinary target."""
    from enex_analysis.enex_functions import calc_HX_perf_for_target_heat

    invalid = dict(T_a_in_C=7.0, T_ref_sat_K=273.15, A_cross=0.5, UA_design=-100.0, dV_fan_design=1.0, exponent=-0.1)
    out = calc_HX_perf_for_target_heat(Q_ref_target=Q_ref_target, **invalid)
    assert out["converged"] is converged
    if UA is None:
        assert all(np.isnan(out[key]) for key in ("dV_fan", "UA", "Q_air", "epsilon"))
    else:
        assert (out["dV_fan"], out["UA"], out["Q_air"], out["epsilon"], out["T_a_mid_C"]) == (0.0, UA, 0.0, 0.0, 7.0)
