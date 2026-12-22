"""Scalar and array inputs of the components: real numbers only, converted to float64."""

import numpy as np
import pytest

from enex_analysis._inputs import as_float64, as_python_float
from enex_analysis.components import ElectricHeater, Fan, Pump
from enex_analysis.enex_engine import AirSourceHeatPump_cooling, AirSourceHeatPump_heating
from enex_analysis.simulation_runner import simulate_ashp_step

FAN = Fan()
PUMP = Pump()
NOT_REAL = ["1", None, True, 1j, np.array([1.0]), np.timedelta64(500, "ns"), np.datetime64("2022-01-01")]


@pytest.mark.parametrize("bad", NOT_REAL, ids=repr)
def test_a_scalar_that_is_not_a_real_number_is_a_type_error(bad):
    """``np.timedelta64`` is registered as an integer: 500 ns would run as 500 s."""
    with pytest.raises(TypeError, match="elapsed"):
        as_python_float("elapsed", bad)


@pytest.mark.parametrize("cls", [AirSourceHeatPump_cooling, AirSourceHeatPump_heating, ElectricHeater])
def test_every_model_input_is_checked_and_named(cls):
    for name in cls._SCALAR_INPUTS:
        model = cls()
        setattr(model, name, "1")
        with pytest.raises(TypeError, match=f"{cls.__name__}.{name}"):
            model.system_update()


def test_the_runner_names_its_load_and_temperature():
    with pytest.raises(TypeError, match="q_load"):
        simulate_ashp_step((0, "5000", 20.0))
    with pytest.raises(TypeError, match="t0_val"):
        simulate_ashp_step((0, 5000.0, None))


def test_an_integer_beyond_float64_is_a_value_error():
    with pytest.raises(ValueError, match="elapsed is too large"):
        as_python_float("elapsed", 10**400)


@pytest.mark.parametrize(
    "bad",
    [
        [True, 1.5],
        ["0.001"],
        np.array([0.001 + 2j]),
        np.array([1], dtype="timedelta64[ns]"),
        [np.array([0.001])],
        [[0.001, 0.002], [0.003]],
    ],
    ids=["bool", "string", "complex", "duration", "array in a list", "ragged"],
)
def test_flow_arrays_hold_real_numbers_only(bad):
    for call, curve in (
        (FAN.get_pressure, FAN.fan1),
        (FAN.get_efficiency, FAN.fan1),
        (PUMP.get_efficiency, PUMP.pump1),
    ):
        with pytest.raises(TypeError, match="dV_"):
            call(curve, bad)


@pytest.mark.parametrize(
    "flows", [[], [1, 2], (1, np.float32(2)), [[1], [2]], np.array([1, 2], dtype=np.int32)], ids=repr
)
def test_lists_tuples_and_arrays_give_the_result_of_the_equal_float64_array(flows):
    expected = np.array(flows, dtype=np.float64)
    np.testing.assert_array_equal(as_float64("flow", flows), expected)
    np.testing.assert_array_equal(FAN.get_pressure(FAN.fan1, flows), FAN.get_pressure(FAN.fan1, expected))
