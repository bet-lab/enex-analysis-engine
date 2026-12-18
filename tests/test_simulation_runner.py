"""Simulation worker: response classification, load transfer, Off and totals.

The worker used to write an unused ``Q_iu`` attribute, so every mode ran at
the model's default 6000 W, and read total keys the models never set
(issue #15). The load and totals tests below pin the corrected contract.
"""

import math

import pytest

from enex_analysis.simulation_runner import simulate_ashp_step


@pytest.mark.parametrize(
    ("load", "mode"),
    [(0.0, "Off"), (99.0, "Off"), (-99.0, "Off"), (100.0, "Cooling"), (-100.0, "Heating")],
)
def test_response_labels_respect_sign_and_deadband(load, mode):
    """The response labels use a strict 100 W deadband and one-based hours."""
    result = simulate_ashp_step((7, load, 20.0))
    assert result["Hour"] == 8
    assert result["Mode"] == mode
    assert "Error" not in result
    assert result["X_Eff_percent"] == pytest.approx(result["X_eff"] * 100)


def test_numerical_failure_returns_error_row():
    """A real nonphysical ambient temperature yields a bounded error response."""
    result = simulate_ashp_step((2, 100.0, -400.0))
    assert result["Hour"] == 3
    assert result["Mode"] == "Cooling"
    assert result["Error"]
    assert result["E_tot"] == 0


@pytest.mark.parametrize("load", [0.0, 100.0, 5000.0, -5000.0])
def test_requested_load_reaches_the_model(load):
    """Issue #15: the row reports the requested magnitude, or 0 inside the deadband."""
    row = simulate_ashp_step((0, load, 20.0))
    assert "Error" not in row
    assert row["Q_r_int"] == (abs(load) if abs(load) >= 100 else 0)


@pytest.mark.parametrize("load", [0.0, 99.0, -99.0])
def test_off_rows_report_zero_power_and_exergy(load):
    row = simulate_ashp_step((0, load, 20.0))
    assert row["Mode"] == "Off"
    for key in ("Q_r_int", "E_cmp", "E_fan_int", "E_fan_ext", "E_tot", "X_in_tot", "X_out_tot", "X_eff"):
        assert row[key] == 0, key
    assert all(not (isinstance(v, float) and math.isnan(v)) for v in row.values())


@pytest.mark.parametrize(("load", "outdoor"), [(5000.0, 32.0), (-5000.0, 0.0), (100.0, 20.0), (-100.0, 20.0)])
def test_active_totals_are_the_model_values(load, outdoor):
    row = simulate_ashp_step((0, load, outdoor))
    assert row["E_tot"] == row["E_fan_int"] + row["E_cmp"] + row["E_fan_ext"]
    assert row["E_tot"] > 0
    assert row["X_in_tot"] == row["X_in"]
    assert row["X_out_tot"] == row["X_out"]
    assert row["T0"] == outdoor


def test_compressor_power_follows_the_requested_load():
    """A 100 W and a 5000 W request used to give the same 6000 W operating point."""
    small = simulate_ashp_step((0, 100.0, 32.0))
    large = simulate_ashp_step((0, 5000.0, 32.0))
    assert small["E_cmp"] < large["E_cmp"]
