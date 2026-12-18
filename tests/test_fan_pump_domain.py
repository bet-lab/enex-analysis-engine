"""Fan and pump power stays physical inside and outside the catalog data.

The curves are least-squares polynomials through catalog points. Outside the
tabulated flow range the polynomials extrapolate to negative efficiency or
power. These tests fix the documented domain rules instead.
"""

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
