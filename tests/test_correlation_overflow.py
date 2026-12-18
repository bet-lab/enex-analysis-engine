"""A correlation that overflows float64 is a ValueError naming the input (the runner returns an error row).

``T0 = 1e200`` °C squared inside the heating COP polynomial: Python float arithmetic raised
``OverflowError`` before the COP finiteness test.
"""

import pytest

from enex_analysis.enex_engine import AirSourceHeatPump_heating
from enex_analysis.simulation_runner import simulate_ashp_step


@pytest.mark.parametrize("outdoor", [1e200, 1e300, 1.7e308])
def test_the_heating_correlation_overflowing_is_a_value_error_naming_the_input(outdoor):
    """``T0 = 1e200`` °C squared inside the COP polynomial: an ``OverflowError`` before the COP finiteness test."""
    model = AirSourceHeatPump_heating()
    model.T0 = outdoor
    with pytest.raises(ValueError, match="T0") as info:
        model.system_update()
    assert not isinstance(info.value, OverflowError)


@pytest.mark.parametrize("outdoor", [1e200, 1.7e308])
def test_the_runner_returns_an_error_row_for_a_correlation_overflow(outdoor):
    row = simulate_ashp_step((4, -5000.0, outdoor))
    assert row["Mode"] == "Heating"
    assert row["Hour"] == 5
    assert row["E_tot"] == 0
    assert "T0" in row["Error"]
