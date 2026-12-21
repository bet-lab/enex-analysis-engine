"""Simulation worker: response classification, load transfer, Off and totals.

The worker used to write an unused ``Q_iu`` attribute, so every mode ran at
the model's default 6000 W, and read total keys the models never set
(issue #15). The load and totals tests below pin the corrected contract.
"""

import math

import numpy as np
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
    assert result["X_Eff_percent"] == pytest.approx(result["X_eff"] * 100, nan_ok=True)
    assert math.isnan(result["X_eff"]) == (mode == "Off")  # no input when Off, no efficiency (#17)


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
    for key in ("Q_r_int", "E_cmp", "E_fan_int", "E_fan_ext", "E_tot", "X_in_tot", "X_out_tot"):
        assert row[key] == 0, key
    # No exergy input, so the efficiency is undefined (#17); nothing else is NaN.
    assert math.isnan(row["X_eff"]) and math.isnan(row["X_Eff_percent"])
    nan_keys = {k for k, v in row.items() if isinstance(v, float) and math.isnan(v)}
    assert nan_keys == {"X_eff", "X_Eff_percent"}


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


INPUT_TYPES = (int, float, np.float32, np.float64, np.int64)


@pytest.mark.parametrize("kind", INPUT_TYPES, ids=lambda kind: kind.__name__)
@pytest.mark.parametrize("load", [0, 5000, -5000])
def test_row_does_not_depend_on_the_numeric_input_type(kind, load):
    """np.float32 loads gave 40 of 60 keys and np.int64 loads lost Q_r_int (issue #15).

    The isinstance filter dropped NumPy scalars from the row; inputs are now
    normalised to Python floats, so the row is the same for every real type.
    """
    reference = simulate_ashp_step((0, float(load), 20.0))
    row = simulate_ashp_step((0, kind(load), kind(20)))
    assert "Error" not in row
    assert set(row) == set(reference)
    same = {k: (v, reference[k]) for k, v in row.items()}
    assert all(a == b or (a != a and b != b) for a, b in same.values())  # NaN X_eff of Off rows (#17)
    assert "Q_r_int" in row and "hp_is_on" in row
    for key, value in row.items():
        assert type(value) in (bool, int, float, str), (key, type(value))


@pytest.mark.parametrize("bad", ["5000", None, True, 1j])
def test_non_real_load_is_rejected(bad):
    with pytest.raises(TypeError, match="q_load"):
        simulate_ashp_step((0, bad, 20.0))


def test_numpy_scalars_on_the_model_reach_the_row_as_python_scalars(monkeypatch):
    """A NumPy scalar on the model (np.float32 is not a float) is converted, not dropped."""
    import enex_analysis.simulation_runner as runner

    class NumpyCooling(runner.AirSourceHeatPump_cooling):
        def system_update(self) -> None:
            super().system_update()
            self.__dict__["COP"] = np.float32(self.__dict__["COP"])
            self.extra_ratio = np.float32(1.5)
            self.extra_flag = np.bool_(True)

    monkeypatch.setattr(runner, "AirSourceHeatPump_cooling", NumpyCooling)
    row = simulate_ashp_step((0, 5000.0, 20.0))
    assert row["extra_ratio"] == 1.5 and type(row["extra_ratio"]) is float
    assert row["extra_flag"] is True
    assert type(row["COP"]) is float


@pytest.mark.parametrize("kind", [int, np.int32, np.int64, np.uint8], ids=lambda kind: kind.__name__)
@pytest.mark.parametrize("load", [5000.0, 0.0])
def test_hour_is_a_python_int_one_past_the_step(kind, load):
    """``Hour = step + 1`` stayed an ``np.int64`` for a NumPy step, so JSON and ``type(...) is int`` checks failed."""
    row = simulate_ashp_step((kind(4), load, 20.0))
    assert row["Hour"] == 5
    assert type(row["Hour"]) is int


def test_hour_of_an_error_row_is_a_python_int():
    row = simulate_ashp_step((np.int64(4), 5000.0, -58.0))  # no refrigerant lift: an error row
    assert "Error" in row
    assert row["Hour"] == 5
    assert type(row["Hour"]) is int


@pytest.mark.parametrize("bad", ["20", None, True, 1j])
def test_non_real_outdoor_temperature_is_rejected(bad):
    """The model's own TypeError would be swallowed into an error row; the worker raises it first."""
    with pytest.raises(TypeError, match="t0_val"):
        simulate_ashp_step((0, 5000.0, bad))


@pytest.mark.parametrize(
    ("load", "outdoor"),
    [
        (0.0, math.inf),
        (0.0, -math.inf),
        (0.0, math.nan),
        (math.inf, 20.0),
        (-math.inf, 20.0),
        (math.nan, 20.0),
        (5000.0, math.inf),
        (-5000.0, math.nan),
    ],
)
def test_a_non_finite_operating_point_returns_an_error_row(load, outdoor):
    """``(0, 0, inf)`` returned an Off row with NaN exergy; ``(0, inf, 20)`` a Cooling row with infinite
    electricity and zero indoor flow, both without an ``Error``.  They now return the usual error row."""
    row = simulate_ashp_step((3, load, outdoor))
    assert row["Hour"] == 4
    assert "finite" in row["Error"]
    assert row["E_tot"] == 0
    assert "X_c" not in row and "X_out_tot" not in row


@pytest.mark.parametrize("kind", [np.float32, np.float64], ids=lambda kind: kind.__name__)
def test_a_numpy_non_finite_operating_point_returns_an_error_row(kind):
    assert "finite" in simulate_ashp_step((0, kind("inf"), kind(20)))["Error"]
    assert "finite" in simulate_ashp_step((0, kind(0), kind("nan")))["Error"]


# --- The step index is a non-negative integer -------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [math.nan, 2.0, True, np.True_, np.array([2]), np.array(2), "2", None, np.timedelta64(2, "ns")],
    ids=repr,
)
def test_a_step_that_is_not_an_integer_is_rejected(bad):
    """``(nan, 0, 20)`` gave ``Hour: nan``, ``array([2])`` gave ``Hour: array([3])`` and ``True`` gave hour 2.
    ``np.timedelta64`` is a NumPy signed integer subclass and gave hour 3 for ``timedelta64(2, "ns")``."""
    with pytest.raises(TypeError, match="step"):
        simulate_ashp_step((bad, 0.0, 20.0))


@pytest.mark.parametrize("bad", [-1, np.int64(-3)])
def test_a_negative_step_is_rejected(bad):
    with pytest.raises(ValueError, match="step"):
        simulate_ashp_step((bad, 0.0, 20.0))


# --- A non-finite load is reported as the caller gave it ------------------------------------


@pytest.mark.parametrize(
    ("load", "shown", "mode"), [(-math.inf, "-inf", "Heating"), (math.inf, "inf", "Cooling"), (math.nan, "nan", "Off")]
)
def test_a_non_finite_load_error_names_the_signed_request(load, shown, mode):
    """``q_load = -inf`` was reported as ``Q_r_int ... got inf``: the magnitude, not the caller's value.

    An infinite load keeps the direction its sign requests; NaN has no sign, so its row is ``Off``
    (it used to fall through every comparison and report ``Heating``).
    """
    row = simulate_ashp_step((0, load, 20.0))
    assert f"q_load must be finite, got {shown}" in row["Error"]
    assert row["E_tot"] == 0
    assert row["Mode"] == mode
