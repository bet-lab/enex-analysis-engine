"""Electric heater: non-physical properties and float64 overflow are ValueErrors naming the input.

* ``k = -0.05`` gave negative entropy generation, ``D = 0`` a ``ZeroDivisionError`` and
  ``epsilon_hs = -0.1`` an ``OverflowError``; negative density or specific heat and a room
  emissivity of 1.5 returned a success.
* ``dt = 1e308`` returned a history whose time was ``inf``.
"""

import math

import pytest

from enex_analysis.components import ElectricHeater


@pytest.mark.parametrize("step", [1e308, 1.5e308])
def test_a_time_step_whose_timestamp_overflows_is_rejected_before_the_history_grows(step):
    """``dt = 1e308`` returned ``time[-1] = inf`` as a success: the second timestamp, ``2 * dt``, overflows."""
    heater = ElectricHeater()
    heater.dt = step
    with pytest.raises(ValueError, match="dt"):
        heater.system_update()
    assert heater.time
    assert all(math.isfinite(t) for t in heater.time)
    lengths = {len(getattr(heater, name)) for name in vars(heater) if name.endswith("_list")}
    assert lengths == {len(heater.time)}


@pytest.mark.parametrize("name", ["T0", "T_mr", "E_heater"])
def test_a_heater_input_that_overflows_the_balance_is_a_value_error(name):
    heater = ElectricHeater()
    heater.dt = 3600
    setattr(heater, name, 1e300)
    with pytest.raises(ValueError, match="ElectricHeater"):
        heater.system_update()


# --- properties ---------------------------------------------------------------------

_POSITIVE: dict[str, list[float]] = {
    "c": [-500, -1e-9, 0],
    "rho": [-7800, 0],
    "k": [-1, -0.05, 0],
    "D": [-0.005, 0],
    "H": [-0.8, 0],
    "W": [-1.0, 0],
}
_EMISSIVITY: dict[str, list[float]] = {"epsilon_hs": [-0.1, -1e-12, 1.0000001, 1.5], "epsilon_rs": [-0.1, 1.5, 2]}
INVALID_PROPERTIES = [
    (name, value) for table in (_POSITIVE, _EMISSIVITY) for name, values in table.items() for value in values
]


@pytest.mark.parametrize(("name", "value"), INVALID_PROPERTIES, ids=str)
def test_a_non_physical_heater_property_is_rejected_naming_it(name, value):
    heater = ElectricHeater()
    heater.dt = 3600
    setattr(heater, name, value)
    with pytest.raises(ValueError, match=f"ElectricHeater.{name}"):
        heater.system_update()
    assert not hasattr(heater, "time")  # rejected before anything was derived or marched


@pytest.mark.parametrize(
    ("name", "value"),
    [("epsilon_hs", 0.0), ("epsilon_hs", 1.0), ("epsilon_rs", 0.0), ("epsilon_rs", 1.0)],
)
def test_emissivities_at_the_ends_of_the_interval_are_accepted(name, value):
    heater = ElectricHeater()
    heater.dt = 3600
    setattr(heater, name, value)
    heater.system_update()
    assert heater.S_g_hs >= 0.0
    assert heater.S_g_hb >= 0.0


def test_a_dimension_too_small_for_its_conductance_is_a_value_error():
    """``D = 5e-324`` is positive, but ``D / 2`` underflows to 0 and ``k / (D / 2)`` divided by zero."""
    heater = ElectricHeater()
    heater.dt = 3600
    heater.D = 5e-324
    with pytest.raises(ValueError, match="ElectricHeater"):
        heater.system_update()
