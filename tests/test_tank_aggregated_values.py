"""A piece value that a step row must average, sum or weight is a number ``float()`` can read.

A device can ask for ``"mean"`` (or ``"sum"``, or a flow-weighted temperature)
on an ``object`` column. Before, a value that ``float()`` cannot read in such a
column stopped the run inside the aggregation with an unnamed ``TypeError``
(``pd.NA``), ``ValueError`` (a string) or ``OverflowError`` (``10**400``). Now
the run raises a ``ValueError`` naming the column, the step, the piece and the
value. ``None`` and NaN stay missing values, as NumPy reads ``None`` as NaN.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal
from fractions import Fraction
from typing import Any

import pandas as pd
import pytest
from test_tank_review_r6 import _boiler

from enex_analysis import dynamic_context as dc


class _Column:
    """A device reporting one object column ``name`` (one value per piece) aggregated by ``rule``.

    Steps of 600 s are split at 300 s and 900 s, so a 1,200 s run has four pieces, two per step.
    """

    def __init__(self, name: str, values: list, rule: Any, extra: dict | None = None) -> None:
        self.name, self.values, self.extra = name, values, extra or {}
        self.aggregation = {name: rule}

    def breakpoints(self, t0, t1):
        return [t for t in (300.0, 900.0) if t0 < t < t1]

    def step(self, *args):
        return {}

    def calc_exergy(self, df, T0_K):
        columns = {self.name: pd.Series(self.values, index=df.index, dtype=object)}
        columns |= {k: pd.Series(v, index=df.index, dtype=object) for k, v in self.extra.items()}
        return dc.SubsystemExergy(columns=columns, Xc=0.0)


UNREADABLE = [pd.NA, "oops", 10**400, 10**5000, object()]
IDS = ["pd.NA", "string", "10**400", "10**5000", "object"]


@pytest.mark.parametrize("bad", UNREADABLE, ids=IDS)
@pytest.mark.parametrize("name", ["meter [W]", "count [-]"])
@pytest.mark.parametrize("rule", ["mean", "sum"])
def test_an_unreadable_value_names_the_column_and_the_step(bad, name, rule, tmp_path):
    """The third piece (the first of step 1, starting at 600 s) holds the value; the run is not published."""
    model = _boiler(subsystems={"meter": _Column(name, [1.0, 2.0, bad, 4.0], rule)})
    csv = tmp_path / "steps.csv"
    message = (
        rf"^column {re.escape(repr(name))} cannot be aggregated by its rule {re.escape(repr(rule))} in step 1: "
        r"the piece starting at 600\.0 s holds .+, which float\(\) cannot read$"
    )
    with pytest.raises(ValueError, match=message):
        model.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0], result_save_csv_path=str(csv))
    assert not csv.exists()


@pytest.mark.parametrize("bad", UNREADABLE, ids=IDS)
def test_an_unreadable_flow_weight_names_the_flow_column(bad):
    """A flow-weighted temperature reads its weight column with the same rule."""
    device = _Column("T_dev [°C]", [20.0, 21.0, 22.0, 23.0], ("flow", "q [m3/s]"), {"q [m3/s]": [1.0, 1.0, bad, 1.0]})
    model = _boiler(subsystems={"meter": device})
    with pytest.raises(ValueError, match=r"^column 'q \[m3/s\]' cannot be aggregated .* in step 1: "):
        model.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


@pytest.mark.parametrize(
    "values, expected",
    [
        ([1.0, 2.0, 3.0, 5.0], [1.5, 4.0]),
        ([Fraction(1), Decimal(2), 3, 5.0], [1.5, 4.0]),
        ([None, 2.0, 3.0, math.nan], [math.nan, math.nan]),
    ],
    ids=["floats", "exact-numbers", "missing-values"],
)
def test_readable_values_are_averaged_as_before(values, expected):
    """Numbers of any real type are averaged; ``None`` and NaN stay missing (NaN in the step row)."""
    df = _boiler(subsystems={"meter": _Column("count [-]", values, "mean")}).analyze_dynamic(
        1200, 600, 45.0, [], [20.0, 20.0]
    )
    assert df["count [-]"].astype(float).tolist() == pytest.approx(expected, nan_ok=True, abs=0)


def test_a_value_that_is_not_averaged_is_published_as_it_is():
    """With 300 s steps nothing is split, so each step row is its piece row and no value is read."""
    df = _boiler(subsystems={"meter": _Column("count [-]", [1.0, pd.NA, "oops", 4.0], "mean")}).analyze_dynamic(
        1200, 300, 45.0, [], [20.0] * 4
    )
    assert df["count [-]"].iloc[1] is pd.NA
    assert df["count [-]"].iloc[2] == "oops"


@pytest.mark.parametrize(
    "bad, shown",
    [
        ("oops", "'oops' (str)"),
        (10**400, "1" + "0" * 56 + "... (int)"),
        (10**5000, "a value of type int that cannot be displayed"),
    ],
    ids=["string", "long-integer-cut", "integer-too-long-to-display"],
)
def test_the_message_shows_the_value_and_its_type(bad, shown):
    """The value is shown by ``repr`` cut at 60 characters; an integer ``repr`` refuses is named by its type."""
    model = _boiler(subsystems={"meter": _Column("count [-]", [1.0, 2.0, bad, 4.0], "mean")})
    with pytest.raises(ValueError, match=re.escape(f"holds {shown}, which float() cannot read")):
        model.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


class _HalfSplit(_Column):
    """Like ``_Column``, but only the first 600 s step is split (at 300 s): three pieces in 1,200 s."""

    def breakpoints(self, t0, t1):
        return [300.0] if t0 < 300.0 < t1 else []


@pytest.mark.parametrize(
    "first, expected", [(1.0, 1.5), (None, math.nan)], ids=["number", "missing-value-read-one-by-one"]
)
def test_only_the_pieces_of_split_steps_are_read(first, expected):
    """An unreadable value in the one piece of an unsplit step is that step's row; the split step is averaged,
    and a ``None`` in it is still a missing value when the column is read value by value."""
    df = _boiler(subsystems={"meter": _HalfSplit("count [-]", [first, 2.0, "oops"], "mean")}).analyze_dynamic(
        1200, 600, 45.0, [], [20.0, 20.0]
    )
    assert df["count [-]"].iloc[0] == pytest.approx(expected, nan_ok=True, abs=0)
    assert df["count [-]"].iloc[1] == "oops"
