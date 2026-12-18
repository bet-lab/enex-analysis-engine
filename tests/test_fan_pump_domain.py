"""Fan and pump power stays physical inside and outside the catalog data.

The curves are least-squares polynomials through catalog points. Outside the
tabulated flow range the polynomials extrapolate to negative efficiency or
power. These tests fix the documented domain rules instead.
"""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from enex_analysis.components.fan import Fan
from enex_analysis.components.pump import Pump

FAN = Fan()
PUMP = Pump()
FANS = {"fan1": FAN.fan1, "fan2": FAN.fan2, "fan3": FAN.fan3}
PUMPS = {"pump1": PUMP.pump1, "pump2": PUMP.pump2}


@pytest.mark.parametrize("name", sorted(FANS))
def test_fan_power_is_nonnegative_from_zero_to_catalog_maximum(name):
    fan = FANS[name]
    flows = np.linspace(0.0, max(fan["flow rate"]), 401)
    powers = [FAN.get_power(fan, float(q)) for q in flows]
    assert min(powers) >= 0.0
    assert FAN.get_power(fan, 0.0) == 0.0


@settings(max_examples=60, derandomize=True, deadline=None)
@given(fraction=st.floats(min_value=0.0, max_value=1.0), name=st.sampled_from(sorted(FANS)))
def test_fan_power_nonnegative_property(fraction, name):
    fan = FANS[name]
    assert FAN.get_power(fan, fraction * max(fan["flow rate"])) >= 0.0


@pytest.mark.parametrize("name", ["fan1", "fan2"])
def test_fan_below_catalog_minimum_follows_affinity_laws(name):
    """Below the lowest catalog flow, power scales with flow cubed from that point."""
    fan = FANS[name]
    q_min = min(fan["flow rate"])
    p_min = FAN.get_power(fan, q_min)
    assert FAN.get_power(fan, q_min * (1 - 1e-9)) == pytest.approx(p_min, rel=1e-6)
    assert FAN.get_power(fan, 0.5 * q_min) == pytest.approx(p_min * 0.125, rel=1e-12)


@pytest.mark.parametrize("name", sorted(FANS))
def test_fan_rejects_flow_above_catalog_or_negative(name):
    fan = FANS[name]
    with pytest.raises(ValueError, match="flow"):
        FAN.get_power(fan, 1.01 * max(fan["flow rate"]))
    with pytest.raises(ValueError, match="flow"):
        FAN.get_power(fan, -0.1)


@pytest.mark.parametrize("name", sorted(PUMPS))
def test_pump_power_positive_inside_catalog_range(name):
    pump = PUMPS[name]
    flows = np.linspace(min(pump["flow rate"]), max(pump["flow rate"]), 201)
    powers = [PUMP.get_power(pump, float(q), 50_000.0) for q in flows]
    assert min(powers) > 0.0
    assert PUMP.get_power(pump, 0.0, 50_000.0) == 0.0


@pytest.mark.parametrize("name", sorted(PUMPS))
@pytest.mark.parametrize("flow_m3h", [0.5, 8.0, -1.0])
def test_pump_rejects_flow_outside_catalog(name, flow_m3h):
    """8 m3/h at 50 kPa used to return about -1.07 kW from the extrapolated efficiency."""
    with pytest.raises(ValueError, match="flow"):
        PUMP.get_power(PUMPS[name], flow_m3h / 3600.0, 50_000.0)


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("slope", [-500.0, 0.0, 50.0, 200.0, 361.0, 1200.0, 5000.0])
def test_fan_power_minus_a_line_is_monotone_between_breakpoints(index: int, slope: float):
    fan_model = Fan()
    fan = fan_model.fan_list[index]
    points = fan_model.monotone_breakpoints(fan, slope)
    assert points[0] == 0.0
    assert points[-1] == max(fan["flow rate"])
    for lo, hi in zip(points[:-1], points[1:], strict=True):
        flows = np.linspace(lo, hi, 401)
        values = np.array([fan_model.get_power(fan, q) - slope * q for q in flows])
        steps = np.diff(values)
        tol = 1e-9 * max(1.0, float(np.abs(values).max()))
        assert np.all(steps >= -tol) or np.all(steps <= tol)


# --- NumPy scalar operands give the result of the equal Python float ------------------------

NARROW_KINDS = [np.float16, np.float32, np.float64]


@pytest.mark.parametrize("kind", NARROW_KINDS, ids=lambda kind: kind.__name__)
@pytest.mark.parametrize("name", sorted(PUMPS))
def test_pump_power_of_a_numpy_flow_equals_the_python_float_of_equal_value(name, kind):
    """``get_power(pump1, np.float16(.001), 50000.)`` raised ``ValueError`` (efficiency NaN): the domain
    check converted the flow to float64 but the cubic was evaluated with the float16 value, whose cube
    times the fitted coefficients overflows float16.  The equal Python float gave 153.7207405 W (pump 2:
    150.6212241 W).
    """
    flow = kind(0.001)
    expected = PUMP.get_power(PUMPS[name], float(flow), 50_000.0)
    assert PUMP.get_power(PUMPS[name], flow, 50_000.0) == expected
    assert type(PUMP.get_power(PUMPS[name], flow, 50_000.0)) is float


def test_pump_float16_flow_reproduces_the_reported_powers():
    """The reported values for the float16 flow 0.001 (= 0.0010004043579101562 m3/s), checked on both pumps.

    The expected powers are the equal Python float's results, 153.7207405 W and 150.6212241 W, within the
    1e-6 relative spread of the platform's ``curve_fit`` digits.
    """
    flow = np.float16(0.001)
    assert PUMP.get_power(PUMP.pump1, flow, 50_000.0) == pytest.approx(153.7207405, rel=1e-6)
    assert PUMP.get_power(PUMP.pump2, flow, 50_000.0) == pytest.approx(150.6212241, rel=1e-6)


@pytest.mark.parametrize("kind", NARROW_KINDS, ids=lambda kind: kind.__name__)
def test_pump_pressure_rise_of_a_numpy_type_equals_the_python_float(kind):
    flow = 4.0 / 3600.0
    pressure = kind(50_000.0 if kind is not np.float16 else 50_016.0)
    expected = PUMP.get_power(PUMP.pump1, flow, float(pressure))
    assert PUMP.get_power(PUMP.pump1, flow, pressure) == expected


@pytest.mark.parametrize("kind", NARROW_KINDS, ids=lambda kind: kind.__name__)
def test_pump_efficiency_of_a_numpy_flow_equals_the_python_float(kind):
    flow = kind(0.001)
    assert PUMP.get_efficiency(PUMP.pump1, flow) == PUMP.get_efficiency(PUMP.pump1, float(flow))
    assert np.isfinite(PUMP.get_efficiency(PUMP.pump2, flow))


def test_pump_efficiency_of_a_narrow_array_is_evaluated_in_float64():
    flows = np.array([0.001, 0.0011], dtype=np.float16)
    expected = PUMP.get_efficiency(PUMP.pump1, flows.astype(float))
    result = PUMP.get_efficiency(PUMP.pump1, flows)
    assert np.all(np.isfinite(result))
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("bad", [True, None, "0.001", 1j])
def test_pump_power_rejects_a_non_real_operand(bad):
    with pytest.raises(TypeError, match="V_pmp"):
        PUMP.get_power(PUMP.pump1, bad, 50_000.0)
    with pytest.raises(TypeError, match="dP_pmp"):
        PUMP.get_power(PUMP.pump1, 0.001, bad)


@pytest.mark.parametrize("kind", [np.float16, np.float32], ids=lambda kind: kind.__name__)
@pytest.mark.parametrize("name", ["fan1", "fan2"])
def test_fan_curves_of_a_numpy_flow_equal_the_python_float(name, kind):
    """Fan efficiency and pressure used the narrow flow in the cubic as well."""
    fan = FANS[name]
    flow = kind(1.5)
    assert FAN.get_efficiency(fan, flow) == FAN.get_efficiency(fan, float(flow))
    assert FAN.get_pressure(fan, flow) == FAN.get_pressure(fan, float(flow))
    assert FAN.get_power(fan, flow) == FAN.get_power(fan, float(flow))


@pytest.mark.parametrize("name", ["fan1", "fan2"])
def test_fan_curves_of_a_narrow_array_are_evaluated_in_float64(name):
    """An array flow is widened to float64 as well: a float16 array overflowed the cubic to inf/NaN."""
    fan = FANS[name]
    flows = np.array([1.5, 2.0], dtype=np.float16)
    for method in (FAN.get_efficiency, FAN.get_pressure):
        result = method(fan, flows)
        assert result.dtype == np.float64
        np.testing.assert_array_equal(result, method(fan, flows.astype(float)))


# --- One input rule: real scalars, or arrays of integers and floats ------------------------


NON_REAL_SCALARS = [True, np.True_, "1", np.complex128(1 + 2j), None, np.array(1.0)]


@pytest.mark.parametrize("bad", NON_REAL_SCALARS, ids=repr)
def test_fan_power_rejects_a_non_real_scalar(bad):
    """``Fan.get_power`` used a bare ``float()``: ``True`` gave 271.53 W (the power at 1 m3/s), as did ``"1"``, a
    zero-dimensional array and ``1+2j`` (imaginary part dropped with a warning)."""
    with pytest.raises(TypeError, match="dV_fan"):
        FAN.get_power(FAN.fan1, bad)


NON_REAL_ARRAYS = [
    np.array([True]),
    np.array(["1"]),
    np.array([1 + 2j]),
    np.array([1.5], dtype=object),
    np.array([], dtype=object),
    [True, 1.5],
    [1.5, "2"],
]


@pytest.mark.parametrize("bad", NON_REAL_ARRAYS, ids=repr)
def test_fan_curves_reject_an_array_of_non_real_values(bad):
    """``get_pressure(fan1, array([True]))`` returned 142.24 Pa: the array was cast to float64 before the check."""
    for method in (FAN.get_pressure, FAN.get_efficiency):
        with pytest.raises(TypeError, match="dV_fan"):
            method(FAN.fan1, bad)


@pytest.mark.parametrize("bad", [*NON_REAL_SCALARS[:-1], *NON_REAL_ARRAYS], ids=repr)
def test_pump_efficiency_rejects_non_real_values(bad):
    """``get_efficiency(pump1, array([0.001+2j]))`` returned 0.3254 with a ``ComplexWarning``."""
    with pytest.raises(TypeError, match="dV_pmp"):
        PUMP.get_efficiency(PUMP.pump1, bad)


@pytest.mark.parametrize("flows", [np.array([1, 2]), np.array([1, 2], dtype=np.uint8), [1, 1.5], (1.5,)])
def test_integer_arrays_and_sequences_of_reals_are_accepted(flows):
    expected = FAN.get_pressure(FAN.fan1, np.array([float(q) for q in flows]))
    result = FAN.get_pressure(FAN.fan1, flows)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("name", ["fan1", "fan2"])
def test_breakpoints_of_a_narrow_slope_equal_those_of_the_python_float(name):
    """A float16 slope of 400 placed fan 1's affinity breakpoint at 0.38701171875 m3/s, 5.3e-5 m3/s below the
    maximum of ``400*dV - P(dV)`` at 0.387065 m3/s that the float slope gives (2.9e-6 W of the maximum lost)."""
    fan = FANS[name]
    for kind in (np.float16, np.float32):
        slope = kind(400.0)
        assert FAN.monotone_breakpoints(fan, slope) == FAN.monotone_breakpoints(fan, float(slope))


@pytest.mark.parametrize("bad", [True, "400", 1j], ids=repr)
def test_breakpoints_reject_a_non_real_slope(bad):
    with pytest.raises(TypeError, match="slope"):
        FAN.monotone_breakpoints(FAN.fan1, bad)


# --- Non-finite operands are rejected, never returned ---------------------------------------


@pytest.mark.parametrize("bad", [np.nan, np.inf, np.array([np.nan]), np.array([1.5, np.inf])], ids=repr)
def test_fan_curves_reject_non_finite_flows(bad):
    """``get_pressure(fan1, nan)`` returned NaN: ordered comparisons are false for NaN."""
    for method in (FAN.get_pressure, FAN.get_efficiency):
        with pytest.raises(ValueError, match="fan flow"):
            method(FAN.fan1, bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, np.array([np.nan])], ids=repr)
def test_pump_efficiency_rejects_non_finite_flows(bad):
    """``get_efficiency(pump1, array([nan]))`` returned ``[nan]``."""
    with pytest.raises(ValueError, match="pump flow"):
        PUMP.get_efficiency(PUMP.pump1, bad)


@pytest.mark.parametrize("flow", [0.001, 0.0])
@pytest.mark.parametrize("pressure", [np.inf, np.nan, -1.0])
def test_pump_power_rejects_an_invalid_pressure_rise_even_at_zero_flow(flow, pressure):
    """``get_power(pump1, 0.001, inf)`` returned inf, and the zero-flow shortcut returned 0 W for inf or NaN."""
    with pytest.raises(ValueError, match="pressure rise"):
        PUMP.get_power(PUMP.pump1, flow, pressure)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_pump_power_rejects_a_non_finite_flow(bad):
    with pytest.raises(ValueError, match="pump flow"):
        PUMP.get_power(PUMP.pump1, bad, 50_000.0)


def test_pump_power_at_zero_pressure_rise_is_zero():
    """A zero pressure rise is a valid operating point: no hydraulic work, 0 W."""
    assert PUMP.get_power(PUMP.pump1, 0.001, 0.0) == 0.0
    assert PUMP.get_power(PUMP.pump2, 0.0, 0.0) == 0.0


# --- F7: breakpoint slope ----------------------------------------------------------------------


# A RuntimeWarning is an error here: without the finiteness guard an infinite slope reaches the polynomial
# arithmetic ("invalid value encountered in divide") and the linear algebra failure that follows is translated into
# another ValueError mentioning the slope, which would pass a check of the message alone.
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("slope", [math.nan, math.inf, -math.inf, np.float32("nan"), np.float64("inf")], ids=repr)
@pytest.mark.parametrize("name", ["fan1", "fan2", "fan3"])
def test_a_non_finite_breakpoint_slope_is_a_value_error_naming_it(name, slope):
    with pytest.raises(ValueError, match=r"slope must be finite"):
        FAN.monotone_breakpoints(getattr(FAN, name), slope)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("slope", [1.7e308, -1.7e308])
def test_a_finite_slope_too_large_for_the_root_finder_is_a_value_error_naming_it(slope):
    """For fan 3 (a power curve) the breakpoints are the roots of ``P'(dV) - slope``; at ``|slope| = 1.7e308`` the
    root finder's companion matrix overflowed and :class:`numpy.linalg.LinAlgError` escaped."""
    with pytest.raises(ValueError, match="slope"):
        FAN.monotone_breakpoints(FAN.fan3, slope)


@pytest.mark.parametrize("slope", [-1e4, -250.0, -1e-3, 0.0, 400.0, 5e5])
@pytest.mark.parametrize("name", ["fan1", "fan2", "fan3"])
def test_finite_breakpoint_slopes_including_negative_ones_still_work(name, slope):
    points = FAN.monotone_breakpoints(getattr(FAN, name), slope)
    assert points == sorted(points)
    assert points[0] == 0.0
    assert all(math.isfinite(q) for q in points)
