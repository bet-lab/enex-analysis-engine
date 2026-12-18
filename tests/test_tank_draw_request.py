"""The standalone step solve takes only a finite, non-negative service-flow request ``dV_mix_req``.

Before, the request was stored as a float without a range check, so a bad value
ended differently by makeup plan: a NaN or infinity stopped with an unnamed
level error or a ``RuntimeError`` from the root bracket, and some values ran
without an error (``match_outflow`` with -1e-6 m³/s drew -8.2e-7 m³/s from the
tank; no makeup with an infinite request drew the tank down to its minimum
level and reported infinite unmet heat).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from test_tank_review_r6 import _inputs

from enex_analysis import dynamic_context as dc

PLANS = {
    "match_outflow": dc.MakeupPlan("match_outflow"),
    "none": dc.MakeupPlan("none"),
    "fill": dc.MakeupPlan("fill", rate=1e-3, target_level=1.0),
}
BAD = [math.nan, math.inf, -math.inf, -1e-6, -5e-324, np.float32(-1e-6), np.float64(math.nan)]


@pytest.mark.parametrize("plan", PLANS, ids=list(PLANS))
@pytest.mark.parametrize("value", BAD, ids=repr)
def test_a_request_that_is_not_finite_and_non_negative_is_named(plan, value):
    """Every makeup plan rejects the same values with the same message, before any solve."""
    with pytest.raises(ValueError, match=r"^dV_mix_req must be finite and >= 0 m³/s, got "):
        _inputs(15.0, 15.0, plan=PLANS[plan], level_start=0.9, dV_mix_req=value)


@pytest.mark.parametrize("value", [True, "1e-4", None, 1e-4 + 0j, np.timedelta64(1, "ns"), 10**400], ids=repr)
def test_a_request_that_is_no_real_number_is_named(value):
    """Type errors keep the message of the other number fields."""
    with pytest.raises(ValueError, match=r"^dV_mix_req must be a real number"):
        _inputs(15.0, 15.0, dV_mix_req=value)


@pytest.mark.parametrize("plan", PLANS, ids=list(PLANS))
def test_a_zero_request_draws_nothing(plan):
    """No request is a valid step: nothing leaves the tank and nothing is unmet."""
    state = dc.solve_tank_step(_inputs(15.0, 15.0, plan=PLANS[plan], level_start=0.9, dV_mix_req=0.0), 0.0)
    assert state.dV_mix_req == 0.0
    assert state.dV_tank_out == 0.0
    assert state.dV_mix_served == 0.0
    assert state.dV_mix_unmet == 0.0


def test_the_request_is_stored_as_the_python_float_of_the_value():
    """A NumPy request is checked as given and stored as its Python float, like the other fields."""
    inputs = _inputs(15.0, 15.0, dV_mix_req=np.float32(1e-4))
    assert type(inputs.dV_mix_req) is float
    assert inputs.dV_mix_req == float(np.float32(1e-4))
    assert dc.solve_tank_step(inputs, 0.0).dV_mix_req == float(np.float32(1e-4))
