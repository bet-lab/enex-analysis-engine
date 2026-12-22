"""How the pieces of a split step become one step row.

Steps of 600 s are split at 300 s and 900 s (or 100 s and 700 s), so a
1,200 s run has four pieces, two per step, and the expected rows follow by
hand.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_tank_review_r6 import _boiler

from enex_analysis import dynamic_context as dc


class _Column:
    """A device reporting one column ``name`` (one value per piece) aggregated by ``rule``."""

    def __init__(self, name: str, values: list, rule: Any = None, extra: dict | None = None, cut: float = 300.0):
        self.name, self.values, self.extra, self.cut = name, values, extra or {}, cut
        self.aggregation = {name: rule} if rule else {}

    def breakpoints(self, t0, t1):
        return [t for t in (self.cut, 600.0 + self.cut) if t0 < t < t1]

    def step(self, *args):
        return {}

    def calc_exergy(self, df, T0_K):
        columns = {k: pd.Series(v).set_axis(df.index) for k, v in {self.name: self.values, **self.extra}.items()}
        return dc.SubsystemExergy(columns=columns, Xc=0.0)


def _rows(device: Any, dt: float = 600.0) -> pd.DataFrame:
    n = int(1200 / dt)
    return _boiler(subsystems={"meter": device}).analyze_dynamic(1200, dt, 45.0, [], [20.0] * n)


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize(
    "rule, expected",
    [
        (None, [(1 * 100 + 2 * 500) / 600, (3 * 100 + 5 * 500) / 600]),
        ("mean", [(1 * 100 + 2 * 500) / 600, (3 * 100 + 5 * 500) / 600]),
        ("sum", [3.0, 8.0]),
        ("first", [1.0, 3.0]),
        ("last", [2.0, 5.0]),
        ("ratio", [math.nan, math.nan]),
    ],
)
def test_each_rule_gives_its_row(rule, expected):
    """Pieces of 100 s and 500 s; numbers are averaged over time unless the device says otherwise."""
    df = _rows(_Column("meter [W]", [1.0, 2.0, 3.0, 5.0], rule, cut=100.0))
    assert df["meter [W]"].tolist() == pytest.approx(expected, rel=1e-15, nan_ok=True)


@pytest.mark.usefixtures("whole_step_pieces")
def test_a_mean_of_equal_pieces_is_that_value():
    """0.1 over 100 s and 500 s is 0.1, not 0.1 rounded through the sum."""
    df = _rows(_Column("meter [W]", [0.1] * 4, cut=100.0))
    assert df["meter [W]"].tolist() == [0.1, 0.1]


@pytest.mark.usefixtures("whole_step_pieces")
def test_flags_default_to_any_and_text_to_the_last_piece():
    assert _rows(_Column("on [-]", [False, True, False, False]))["on [-]"].tolist() == [True, False]
    assert _rows(_Column("on [-]", [False, True, True, True], "all"))["on [-]"].tolist() == [False, True]
    assert _rows(_Column("mode", ["a", "b", "c", "d"]))["mode"].tolist() == ["b", "d"]


@pytest.mark.usefixtures("whole_step_pieces")
def test_a_flow_weighted_temperature_leaves_out_the_pieces_without_flow():
    """10 °C at 2e-4 m³/s over 100 s and 20 °C at 1e-4 m³/s over 500 s mix to 120/7 °C.  A piece whose flow is
    zero, negative or missing has no weight, whatever its temperature, and a step where nothing flows reports
    its last piece's temperature."""
    rule = ("flow", "q [m3/s]")
    mixed = _rows(_Column("T [°C]", [10.0, 20.0, 5.0, 5.0], rule, {"q [m3/s]": [2e-4, 1e-4, 1e-4, 1e-4]}, cut=100.0))
    assert mixed["T [°C]"].tolist() == pytest.approx([(10 * 2 * 100 + 20 * 500) / 700, 5.0], rel=1e-14)
    for idle in (0.0, -1e-4, math.nan):
        df = _rows(_Column("T [°C]", [math.nan, 30.0, 25.0, 26.0], rule, {"q [m3/s]": [idle, 1e-4, idle, idle]}))
        assert df["T [°C]"].tolist() == [30.0, 26.0]


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize("missing", [None, math.nan, pd.NA])
def test_an_average_over_a_missing_value_is_missing(missing):
    df = _rows(_Column("meter [W]", [missing, 2.0, 3.0, 5.0], "mean"))
    assert df["meter [W]"].astype(float).tolist() == pytest.approx([math.nan, 4.0], nan_ok=True)


@pytest.mark.usefixtures("whole_step_pieces")
def test_a_column_that_holds_no_numbers_is_named():
    with pytest.raises(ValueError, match=r"column 'meter \[W\]' cannot be aggregated"):
        _rows(_Column("meter [W]", [1.0, "oops", 3.0, 5.0], "mean"))


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize(
    ("values", "rule"),
    [
        (pd.to_timedelta([1, 2, 3, 4], unit="s"), "mean"),
        (pd.date_range("2026-01-01", periods=4), "mean"),
        ([1 + 2j, 3j, 1j, 2 + 0j], None),
        (pd.array([True, False, True, pd.NA], dtype="boolean"), "any"),
        ([False, math.nan, True, True], "any"),
        ([True, None, True, True], "all"),
    ],
    ids=["durations", "dates", "complex", "missing flag", "NaN flag", "None flag"],
)
def test_values_without_a_time_average_or_truth_value_are_named(values, rule):
    """NumPy casts dates to clock ticks, drops imaginary parts and reads NaN as true without an error."""
    with pytest.raises(ValueError, match=r"column 'meter \[W\]'"):
        _rows(_Column("meter [W]", list(values) if rule is None else values, rule))


@pytest.mark.usefixtures("whole_step_pieces")
def test_a_rule_that_does_not_exist_is_named():
    with pytest.raises(ValueError, match=r"unknown aggregation rule 'median' for column 'meter \[W\]'"):
        _rows(_Column("meter [W]", [1.0, 2.0, 3.0, 5.0], "median"))


@pytest.mark.usefixtures("whole_step_pieces")
def test_a_flow_weight_nobody_reports_is_named():
    with pytest.raises(ValueError, match=r"'meter' weights its column 'T \[°C\]' by the column 'q \[m3/s\]'"):
        _rows(_Column("T [°C]", [1.0, 2.0, 3.0, 5.0], ("flow", "q [m3/s]")))


@pytest.mark.usefixtures("whole_step_pieces")
def test_unsplit_steps_keep_their_piece():
    df = _rows(_Column("meter [W]", [1.0, 2.0, 3.0, 5.0], "mean"), dt=300.0)
    assert df["meter [W]"].tolist() == [1.0, 2.0, 3.0, 5.0]
    assert df["n_pieces [-]"].tolist() == [1, 1, 1, 1]


class _Lamp:
    """A device that buys ``E_uv`` and leaves its exergy to the host (``X_uv = E_uv``)."""

    aggregation = {"E_uv [W]": "last"}

    def breakpoints(self, t0, t1):
        return [t for t in (300.0, 900.0) if t0 < t < t1]

    def step(self, ctx, *args):
        self.power = 10.0 + ctx.current_time_s
        return {"E_subsystem": self.power, "Q_contribution": self.power}

    def assemble_results(self, *args):
        return {"E_uv [W]": self.power}


@pytest.mark.usefixtures("whole_step_pieces")
def test_exergy_copied_from_an_electricity_column_equals_it_in_every_row():
    df = _rows(_Lamp())
    assert df["E_uv [W]"].tolist() == df["X_uv [W]"].tolist() == [310.0, 910.0]


def test_a_host_power_column_that_is_not_finite_stops_the_run(monkeypatch, tmp_path):
    """NaN in the host's ledger is not published next to ``solver_converged``."""
    model = _boiler()
    source = type(model)._source_columns
    monkeypatch.setattr(
        type(model), "_source_columns", lambda self, *args: source(self, *args) | {"E_heater [W]": np.nan}
    )
    csv = tmp_path / "steps.csv"
    with pytest.raises(ValueError, match=r"result column '.* \[W\]' is nan in the piece starting at 0\.0 s of step 0"):
        model.analyze_dynamic(600, 600, 45.0, [], [20.0], result_save_csv_path=str(csv))
    assert not csv.exists()
