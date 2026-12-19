"""A piece value that a step row must average, sum or weight is a number ``float()`` can read.

A device can ask for ``"mean"`` (or ``"sum"``, or a flow-weighted temperature)
on an ``object`` column. Before, a value that ``float()`` cannot read in such a
column stopped the run inside the aggregation with an unnamed ``TypeError``
(``pd.NA``), ``ValueError`` (a string) or ``OverflowError`` (``10**400``). Now
the run raises a ``ValueError`` naming the column, the step, the piece and the
value. ``None``, ``pd.NA`` and NaN are missing values, as a nullable ``Float64`` or
``Int64`` column already holds them as NaN. Each value is read by ``float()`` on
the value itself, once, and only in the pieces of split steps, so what another
step holds changes neither the result nor the error. A power column [W] whose
average of finite pieces overflows is rejected on the values read, an
aggregate is float64 even in a narrower float column, and a flow that is zero,
negative or missing carries no weight.
"""

from __future__ import annotations

import contextlib
import math
import re
import sys
import warnings
from collections import UserString
from decimal import Decimal
from fractions import Fraction
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from test_tank_review_r6 import _boiler

from enex_analysis import dynamic_context as dc

# float() reads a masked element as NaN and NumPy says so; that reading is what these tests check
pytestmark = pytest.mark.filterwarnings("ignore:Warning. converting a masked element to nan:UserWarning")


class _Column:
    """A device reporting one object column ``name`` (one value per piece) aggregated by ``rule``.

    Steps of 600 s are split at 300 s and 900 s, so a 1,200 s run has four pieces, two per step.
    """

    def __init__(self, name: str, values: list, rule: Any, extra: dict | None = None, dtype: Any = object) -> None:
        self.name, self.values, self.extra, self.dtype = name, values, extra or {}, dtype
        self.aggregation = {name: rule}

    def breakpoints(self, t0, t1):
        return [t for t in (300.0, 900.0) if t0 < t < t1]

    def step(self, *args):
        return {}

    def calc_exergy(self, df, T0_K):
        columns = {self.name: pd.Series(self.values, index=df.index, dtype=self.dtype)}
        columns |= {k: pd.Series(v, index=df.index, dtype=object) for k, v in self.extra.items()}
        return dc.SubsystemExergy(columns=columns, Xc=0.0)


class _FloatFails:
    """A value whose ``__float__`` raises an error of its own."""

    def __float__(self) -> float:
        raise RuntimeError("no reading")


class _Unshowable:
    """A value ``float()`` cannot read whose ``repr`` fails."""

    def __repr__(self) -> str:
        raise RuntimeError("no repr")


UNREADABLE = ["oops", 10**400, 10**5000, [1.0], object(), _FloatFails()]
IDS = ["string", "10**400", "10**5000", "list", "object", "float-raises"]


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
        ([pd.NA, 2.0, 3.0, 5.0], [math.nan, 4.0]),
        ([bytearray(b"9"), 2, "3", np.ma.masked], [5.5, math.nan]),
    ],
    ids=["floats", "exact-numbers", "missing-values", "pd.NA", "as-float-reads-them"],
)
def test_readable_values_are_averaged_as_before(values, expected):
    """Numbers of any real type are averaged; ``None``, ``pd.NA`` and NaN are missing (NaN in the step row);
    any other value is what ``float()`` reads (a masked element is NaN)."""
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
        (_Unshowable(), "a value of type _Unshowable that cannot be displayed"),
    ],
    ids=["string", "long-integer-cut", "value-that-cannot-be-displayed"],
)
def test_the_message_shows_the_value_and_its_type(bad, shown):
    """The value is shown by ``repr`` cut at 60 characters; a value whose ``repr`` fails is named by its type."""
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


@pytest.mark.parametrize("dtype", [object, "Float64", "Int64"])
def test_pd_na_is_missing_in_object_and_nullable_columns(dtype):
    """The same missing value gives the same step row whatever the column's type."""
    df = _boiler(subsystems={"meter": _Column("count [-]", [1, pd.NA, 3, 5], "mean", dtype=dtype)}).analyze_dynamic(
        1200, 600, 45.0, [], [20.0, 20.0]
    )
    assert df["count [-]"].astype(float).tolist() == pytest.approx([math.nan, 4.0], nan_ok=True, abs=0)


@pytest.mark.parametrize("other", [3.0, "oops", _FloatFails()], ids=["number", "string", "float-raises"])
@pytest.mark.parametrize(
    "first, expected",
    [(bytearray(b"9"), 5.5), (np.ma.masked_array([100.0], mask=[True]), math.nan)],
    ids=["bytearray", "masked"],
)
def test_a_split_step_does_not_depend_on_an_unsplit_one(first, expected, other):
    """The split step's mean is that of its own values, whatever the unsplit step holds."""
    df = _boiler(subsystems={"meter": _HalfSplit("count [-]", [first, 2, other], "mean")}).analyze_dynamic(
        1200, 600, 45.0, [], [20.0, 20.0]
    )
    assert df["count [-]"].iloc[0] == pytest.approx(expected, nan_ok=True, abs=0)
    assert df["count [-]"].iloc[1] is other


@pytest.mark.parametrize("other", [3.0, "oops"], ids=["number", "string"])
def test_the_first_unreadable_piece_is_reported_whatever_the_unsplit_step_holds(other):
    """A list in the first piece is reported at 0 s, before the string at 300 s."""
    model = _boiler(subsystems={"meter": _HalfSplit("count [-]", [[1.0], "bad", other], "mean")})
    with pytest.raises(ValueError, match=r"in step 0: the piece starting at 0\.0 s holds \[1\.0\] \(list\)"):
        model.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


def test_an_error_of_float_is_chained_with_the_piece():
    """A value whose ``__float__`` raises its own error is reported with its place, the error as the cause."""
    model = _boiler(subsystems={"meter": _Column("count [-]", [1.0, 2.0, _FloatFails(), 4.0], "mean")})
    with pytest.raises(ValueError, match=r"in step 1: the piece starting at 600\.0 s holds ") as caught:
        model.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert isinstance(caught.value.__cause__, RuntimeError)


@pytest.mark.parametrize("name", ["count [-]", "meter [W]"])
@pytest.mark.parametrize(
    "rule, extra",
    [("mean", None), ("sum", None), (("flow", "q [m3/s]"), {"q [m3/s]": [1.0, 1.0, _FloatFails()]})],
    ids=["mean", "sum", "flow-weight"],
)
def test_the_pieces_of_an_unsplit_step_are_not_read(rule, extra, name):
    """The unsplit step's value and flow weight are never converted: ``__float__`` would raise.  A power column
    [W] was read again by the check of the finished rows, which raised the device's ``RuntimeError``."""
    device = _HalfSplit(name, [1.0, 2.0, _FloatFails()], rule, extra)
    df = _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert isinstance(df[name].iloc[1], _FloatFails)


class _ReadOnce:
    """A value that ``float()`` reads as ``value`` the first time and cannot read again."""

    def __init__(self, value: float = 1e306) -> None:
        self.value, self.read = value, False

    def __float__(self) -> float:
        if self.read:
            raise ValueError("read twice")
        self.read = True
        return self.value


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_an_overflow_is_judged_on_the_values_the_average_read():
    """1e306 W and 5e305 W over 300 s each average to inf.  The check of the finished rows read the first value
    again, took the error for a missing value and published the inf."""
    model = _boiler(subsystems={"meter": _Column("meter [W]", [_ReadOnce(), 5e305, 3.0, 3.0], "mean")})
    with pytest.raises(ValueError, match=re.escape("'meter [W]' is inf in step 0: the time average of its finite")):
        model.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


@pytest.mark.parametrize("name", ["count [-]", "meter [W]"])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_a_narrow_float_column_holds_its_aggregate_in_float64(dtype, name):
    """Two float16 pieces of 49,984 sum to 99,968, beyond float16 (inf, and a power column [W] stopped the run),
    and 2,048 and 2,050 average to 2,049, which float16 rounds to 2,048."""
    values = [49984.0, 49984.0, 2048.0, 2050.0]
    sums = _boiler(subsystems={"meter": _Column(name, values, "sum", dtype=dtype)})
    means = _boiler(subsystems={"meter": _Column(name, values, "mean", dtype=dtype)})
    summed = sums.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])[name]
    averaged = means.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])[name]
    assert summed.dtype == averaged.dtype == np.float64
    assert summed.tolist() == [99968.0, 4098.0]
    assert averaged.tolist() == [49984.0, 2049.0]


@pytest.mark.parametrize("weight", [0.0, -1e-4, math.nan, None, pd.NA], ids=["zero", "negative", "nan", "none", "na"])
def test_a_flow_that_is_zero_negative_or_missing_carries_no_weight(weight):
    """Temperatures 10 °C and 20 °C with flows 2e-4 and -1e-4 m³/s gave 20 °C, and with a missing second flow
    the last piece's 20 °C: the weights a piece carries in the sum and in its total differed."""
    weights = {"q [m3/s]": [2e-4, weight, 1e-4, 1e-4]}
    device = _Column("T_dev [°C]", [10.0, 20.0, 25.0, 25.0], ("flow", "q [m3/s]"), weights)
    df = _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert df["T_dev [°C]"].astype(float).tolist() == [10.0, 25.0]


def test_a_flow_that_weights_several_columns_is_read_once():
    """A flow that weights two temperatures and is averaged itself was read once for each of the three."""
    weights = {"q [m3/s]": [_ReadOnce(1e-4), 1e-4, 1e-4, 1e-4], "T_b [°C]": [10.0, 20.0, 25.0, 25.0]}
    device = _Column("T_a [°C]", [10.0, 20.0, 25.0, 25.0], ("flow", "q [m3/s]"), weights)
    device.aggregation |= {"T_b [°C]": ("flow", "q [m3/s]"), "q [m3/s]": "mean"}
    df = _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert df["T_a [°C]"].tolist() == df["T_b [°C]"].tolist() == pytest.approx([15.0, 25.0], rel=1e-12)
    assert df["q [m3/s]"].tolist() == [1e-4, 1e-4]


@pytest.mark.parametrize("idle", [0.0, -1.0, math.nan], ids=["zero", "negative", "nan"])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_piece_without_flow_does_not_hide_an_overflow(idle):
    """1e306 W at a flow of 2 m³/s over 300 s overflows; the NaN of the second piece, which does not flow and
    does not enter the average, made the check pass and the row and the CSV hold inf."""
    device = _Column("meter [W]", [1e306, math.nan, 3.0, 3.0], ("flow", "q [m3/s]"), {"q [m3/s]": [2.0, idle, 1, 1]})
    model = _boiler(subsystems={"meter": device})
    with pytest.raises(ValueError, match=re.escape("'meter [W]' is inf in step 0: the flow-weighted average")):
        model.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


@pytest.mark.parametrize("name", ["meter [W]", "T_a [°C]"])
def test_flow_weights_that_sum_beyond_the_float_range_are_refused(name):
    """0.5 at 4e305 m³/s in both 300 s pieces: each weight (1.2e308) is finite, their sum is not, and the
    average was 0 instead of 0.5, in the row and the CSV."""
    device = _Column(name, [0.5, 0.5, 3.0, 3.0], ("flow", "q [m3/s]"), {"q [m3/s]": [4e305, 4e305, 1.0, 1.0]})
    model = _boiler(subsystems={"meter": device})
    message = f"column '{name}' cannot be aggregated by its rule ('flow', 'q [m3/s]') in step 0: the weights"
    with pytest.raises(ValueError, match=re.escape(message)):
        model.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


@pytest.mark.parametrize(
    "values, flows, expected",
    [
        ([math.nan, 2.0], [0.0, 0.0], 2.0),
        ([2.0, math.nan], [0.0, 0.0], math.nan),
        ([10.0, 20.0], [math.inf, 1.0], math.nan),
        ([math.inf, 1.0], [1e306, 1e-320], math.nan),
        ([math.inf, -1e306], [1e-320, 1.0], math.nan),
        ([-math.inf, 1e306], [1e-320, 1.0], math.nan),
        ([math.inf, 2.0], [0.0, 1.0], 2.0),
        ([-math.inf, 2.0], [-1.0, 1.0], 2.0),
        ([math.inf, 2.0], [math.nan, 1.0], 2.0),
    ],
    ids=[
        "no-flow-keeps-the-last-piece",
        "no-flow-keeps-a-missing-last-piece",
        "infinite-flow",
        "an-infinite-value-of-weights-summing-beyond-the-float-range",
        "an-infinite-value-beside-a-finite-product-that-overflows",
        "a-negative-infinite-value-beside-a-finite-product-that-overflows",
        "an-infinite-value-without-flow",
        "a-negative-infinite-value-of-a-negative-flow",
        "an-infinite-value-of-a-missing-flow",
    ],
)
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_flow_weighted_power_from_pieces_that_are_not_finite_is_kept(values, flows, expected):
    """A step without flow keeps its last piece, also a missing one; an infinite flow is a piece that is not
    finite, not an overflow.  Weights summing beyond the float range are plain float64 arithmetic, ∞/∞, also
    beside a weight below the normal range.  So is a finite value whose product with its weight overflows
    beside an infinite value of the other sign, ∞ − ∞ = NaN as before, also when the infinite value's weight is
    below the normal range: it was the infinity of that value.  An infinite value of a piece that does not flow
    (its flow 0, negative or missing) does not enter the average: the step averages the piece that flows."""
    weights = {"q [m3/s]": [*flows, 1.0, 1.0]}
    device = _Column("meter [W]", [*values, 3.0, 3.0], ("flow", "q [m3/s]"), weights)
    df = _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert float(df["meter [W]"].iloc[0]) == pytest.approx(expected, nan_ok=True)


@pytest.mark.parametrize(
    "values, rule, weights, outcome",
    [
        ([10.0, 20.0], ("flow", "q [m3/s]"), [math.inf, 1.0], math.nan),
        ([1.0, 1.0], ("flow", "q [m3/s]"), [4e305, 4e305], "the weights 'q [m3/s]' · dt of its finite pieces sum"),
        ([1.0, 1.0], ("flow", "q [m3/s]"), [1e306, 1.0], "the weights 'q [m3/s]' · dt of its finite pieces sum"),
        ([1e306, 5e305], "mean", [1.0, 1.0], "is inf in step 0: the time average of its finite pieces exceeds"),
        ([1e-200, 1e-200], ("flow", "q [m3/s]"), [1e-200, 1e-200], 1e-200),
        ([1e-200, 3e-200], ("flow", "q [m3/s]"), [1e-200, 3e-200], 2.5e-200),
        ([1e-200, 1.0], ("flow", "q [m3/s]"), [1e-200, 1e306], "the weights 'q [m3/s]' · dt of its finite pieces sum"),
        ([1e-200, 1.0], ("flow", "q [m3/s]"), [1e-200, math.inf], math.nan),
        (
            [1e306, 1.0],
            ("flow", "q [m3/s]"),
            [1.0, 1e-320],
            "is inf in step 0: the flow-weighted average of its finite",
        ),
        ([5e-324, 5e-324], ("flow", "q [m3/s]"), [1e-200, 1e-200], 5e-324),
        ([1.7e308, 1.7e308], ("flow", "q [m3/s]"), [0.99 * 2.0**-600] * 2, 1.7e308),
    ],
    ids=[
        "infinite-flow",
        "weights-and-numerator-overflow",
        "one-weight-overflows",
        "time-average-overflows",
        "tiny-product-underflows",
        "tiny-products-of-unequal-weights",
        "underflow-beside-a-weight-overflow",
        "underflow-beside-an-infinite-flow",
        "underflow-beside-a-numerator-overflow",
        "smallest-values-and-tiny-flows",
        "largest-values-and-tiny-flows",
    ],
)
@pytest.mark.parametrize("strict", ["raise", "warn"])
def test_numpy_error_settings_do_not_change_the_aggregation(values, rule, weights, outcome, strict):
    """Under ``np.errstate(... "raise")`` an infinite flow stopped the run with ``FloatingPointError`` instead
    of giving NaN, and so did the division or product before the check that names the column; under
    ``np.errstate(under="raise")`` so did the product of a tiny value and a tiny flow, also beside an infinite
    flow or weights summing beyond the float range.  Warnings turned into errors did the same.  Under the
    default settings that product underflowed to 0: 1e-200 W weighted by 1e-200 m³/s averaged to 0 W, and so
    did two values of 5e-324 W, the smallest float.  Values near the float limit weighted by tiny flows stay
    1.7e308 W."""

    def run():
        device = _Column("meter [W]", [*values, 3.0, 3.0], rule, {"q [m3/s]": [*weights, 1.0, 1.0]})
        return _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])

    if isinstance(outcome, str):
        with _strict(strict), pytest.raises(ValueError, match=re.escape(outcome)):
            run()
    else:
        with _strict(strict):
            df = run()
        assert float(df["meter [W]"].iloc[0]) == pytest.approx(outcome, nan_ok=True, abs=0)
        pd.testing.assert_frame_equal(df, run())  # the same as under NumPy's default settings


class _SplitAt(_Column):
    """Like ``_Column``, but only the first step is split, at ``cut`` seconds: three pieces in two steps."""

    def __init__(self, cut: float, *args: Any) -> None:
        super().__init__(*args)
        self.cut = cut

    def breakpoints(self, t0, t1):
        return [self.cut] if t0 < self.cut < t1 else []


@pytest.mark.parametrize(
    "cut, values, flows, expected",
    [
        (0.25, [10.0, 20.0], [5e-324, 0.0], 10.0),
        (0.25, [10.0, math.nan], [5e-324, 0.0], 10.0),
        (2e-6, [10.0, 20.0], [1e-319, 0.0], 10.0),
        (0.25, [10.0, 20.0], [5e-324, 5e-324], 19.995833333333334),
        (300.0, [0.75 * 2.0**-1000, 0.0], [2.0**-400, 2.0**-326], 5e-324),
        (256.0, [5e-324, 100.0], [2.0**-600, 0.0], 5e-324),
        (math.nextafter(1 / 6, 1), [1.0, 0.0], [1.5e-323, 0.0016], 5e-324),
        (0.25, [1e308, 0.0], [5e-324, 0.001], 2.0594649680752253e-16),
        (0.25, [math.inf, 0.0], [5e-324, 0.001], math.inf),
        (math.nextafter(1 / 6, 1), [math.inf, 0.0], [1.5e-323, 0.001], math.inf),
        (0.25, [math.nan, 0.0], [5e-324, 0.001], math.nan),
        (0.25, [-math.inf, 0.0], [5e-324, 0.001], -math.inf),
        (0.25, [math.inf, -math.inf], [5e-324, 0.001], math.nan),
        (0.25, [math.nan, math.inf], [5e-324, 0.001], math.nan),
        (0.25, [math.inf, 1e306], [5e-324, 1.0], math.inf),
        (0.25, [-math.inf, -1e306], [5e-324, 1.0], -math.inf),
        (0.25, [math.inf, -1e306], [5e-324, 1.0], math.nan),
        (0.25, [-math.inf, 1e306], [5e-324, 1.0], math.nan),
    ],
    ids=[
        "the-only-flow-in-a-short-piece",
        "beside-a-missing-value-without-flow",
        "two-microseconds",
        "two-tiny-flows",
        "normal-factors-of-a-subnormal-average",
        "beside-a-larger-value-without-flow",
        "a-weight-of-half-the-smallest-float",
        "a-weight-of-a-quarter-of-the-smallest-float",
        "an-infinite-value-of-a-weight-that-rounds-to-0",
        "an-infinite-value-of-a-weight-of-half-the-smallest-float",
        "a-missing-value-of-a-weight-that-rounds-to-0",
        "a-negative-infinite-value-of-a-weight-that-rounds-to-0",
        "infinite-values-of-both-signs",
        "a-missing-value-beside-an-infinite-one",
        "an-infinite-value-of-a-weight-that-rounds-to-0-beside-a-product-that-overflows",
        "a-negative-infinite-value-of-a-weight-that-rounds-to-0-beside-a-product-that-overflows",
        "an-infinite-value-of-a-weight-that-rounds-to-0-beside-an-overflow-of-the-other-sign",
        "a-negative-infinite-value-of-a-weight-that-rounds-to-0-beside-an-overflow-of-the-other-sign",
    ],
)
@pytest.mark.parametrize("strict", ["raise", "warn"])
def test_a_positive_flow_whose_weight_underflows_still_weighs(cut, values, flows, expected, strict, tmp_path):
    """A positive flow times its piece's width can round to 0 or to a few digits below the float range; the piece
    still flows and keeps its weight relative to the others, and the saved step is the exact average rounded
    once.  Before, 5e-324 m³/s over 0.25 s weighed 0 and the step, counted as one without flow, saved its last
    piece: 20 W, or NaN.  Two such flows gave 20 W instead of 19.9958 W, and values and flows of normal size
    whose average is 5e-324 W gave 0 W, also when the only flowing value is the smallest float beside a larger
    one that does not flow.  1e308 W weighted by a quarter of the smallest float beside 0 W gave 0 W, not
    2.06e-16 W, an infinite value in its place 0 W, not infinity of its sign, and a missing one 0 W, not NaN
    (also beside an infinite value; infinite values of both signs give NaN too).  A weight of half the smallest float keeps
    its value too: 1 W of it beside 0 W averages to 5e-324 W, and an infinite value to infinity.  An infinite
    value of a weight that rounds to 0 stays that infinity beside 1e306 W at 1 m³/s, whose product overflows:
    ∞ W, or −∞ W beside −1e306 W, and NaN, ∞ − ∞, beside the other sign, as with a weight of 1e-320 m³/s.
    The float64 product ∞ · 0 made the first two NaN.  The NumPy error settings change nothing."""

    def run(csv=None):
        device = _SplitAt(cut, "meter [W]", [*values, 30.0], ("flow", "q [m3/s]"), {"q [m3/s]": [*flows, 1.0]})
        return _boiler(subsystems={"meter": device}).analyze_dynamic(
            1200, 600, 45.0, [], [20.0, 20.0], result_save_csv_path=csv
        )

    csv = tmp_path / "steps.csv"
    with _strict(strict):
        df = run(str(csv))
    np.testing.assert_equal(float(df["meter [W]"].iloc[0]), expected)  # NaN equals NaN, the rest exactly
    np.testing.assert_equal(pd.read_csv(csv, float_precision="round_trip")["meter [W]"].iloc[0], expected)
    pd.testing.assert_frame_equal(df, run())


MAX = 1.7976931348623157e308  # the largest float
FLOW = ("flow", "q [m3/s]")


@pytest.mark.parametrize(
    "cut, values, rule, flows, expected",
    [
        (100.0, [0.0, 0.1], "mean", [7.0, 7.0], 0.08333333333333333),
        (100.0, [0.0, 0.1], FLOW, [1.0, 1.0], 0.08333333333333333),
        (300.0, [1e-308, -9.999999999999984e-309], "mean", [7.0, 7.0], 5e-324),
        (300.0, [1e-308, -9.999999999999984e-309], FLOW, [1.0, 1.0], 5e-324),
        (100.0, [1e-308, -9.999999999999974e-309], "mean", [7.0, 7.0], -6.66666666666665e-309),
        (1.0, [MAX, MAX], FLOW, [0.001, 0.001], 1.7976931348623155e308),
    ],
    ids=[
        "time-average",
        "flow-weighted",
        "normal-products-that-cancel-below-the-normal-range",
        "normal-weighted-products-that-cancel-below-the-normal-range",
        "a-quotient-alone-below-the-normal-range",
        "the-largest-float-over-1-s-and-599-s",
    ],
)
def test_a_step_of_normal_products_and_a_finite_quotient_keeps_its_float64_average(cut, values, rule, flows, expected):
    """Steps whose products are normal and whose quotient is finite keep float64 arithmetic and its rounding, as
    before.  0 W over 100 s and 0.1 W over 500 s average to 0.08333333333333333 W; rounding the exact average
    once would give 0.08333333333333334 W.  So do a numerator that normal products leave below the normal range
    by cancelling (5e-324 W, exactly 1e-323 W), a quotient that alone falls below it (-6.66666666666665e-309 W,
    exactly -6.666666666666643e-309 W), and the largest float weighted over 1 s and 599 s (one float below
    it)."""
    device = _SplitAt(cut, "meter [W]", [*values, 30.0], rule, {"q [m3/s]": [*flows, 1.0]})
    df = _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert float(df["meter [W]"].iloc[0]) == expected


@pytest.mark.parametrize(
    "cut, values, flows, power, temperature",
    [
        (100.0, [MAX, MAX], [0.001, 0.001], MAX, MAX),
        (299.9, [MAX, math.nextafter(MAX, 0)], [5e-311, 4e-311], MAX, MAX),
        (300.0, [MAX, MAX], [1.0, 1.0], "the flow-weighted average of its finite pieces exceeds", math.inf),
    ],
    ids=["only-the-quotient", "weights-below-the-normal-range", "the-products-overflow"],
)
@pytest.mark.parametrize("strict", ["raise", "warn"])
def test_an_average_whose_quotient_alone_leaves_the_float_range_is_finite(
    cut, values, flows, power, temperature, strict, tmp_path
):
    """Two values of the largest float weighted by 0.1 and 0.5 m³ (0.001 m³/s over 100 s and 500 s) sum to a
    finite numerator and weight, yet their float64 quotient exceeded the float range: the temperature was saved as inf and the power refused.
    Where only the quotient leaves the float range the average is exact, so these steps of the largest float
    average to the largest float, also when the weights are below the normal range (over 1 s and 599 s the
    quotient is finite, and float64 rounds it one float below).
    Products of the values and their weights that exceed the float range are still an overflow."""
    for name, expected in (("meter [W]", power), ("supply [°C]", temperature)):
        device = _SplitAt(cut, name, [*values, 30.0], ("flow", "q [m3/s]"), {"q [m3/s]": [*flows, 1.0]})
        model = _boiler(subsystems={"meter": device})
        csv = tmp_path / f"{name[:5]}.csv"
        if isinstance(expected, str):
            with _strict(strict), pytest.raises(ValueError, match=re.escape(expected)):
                model.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0], result_save_csv_path=str(csv))
            continue
        with _strict(strict):
            df = model.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0], result_save_csv_path=str(csv))
        assert float(df[name].iloc[0]) == expected
        assert pd.read_csv(csv, float_precision="round_trip")[name].iloc[0] == expected


class _SplitInThree(_Column):
    """Like ``_Column``, but only the first step is split, at the two times ``cuts``: three pieces, then one."""

    def __init__(self, cuts: tuple[float, float], *args: Any) -> None:
        super().__init__(*args)
        self.cuts = cuts

    def breakpoints(self, t0, t1):
        return [t for t in self.cuts if t0 < t < t1]


@pytest.mark.parametrize(
    "cuts, values, flows, expected",
    [
        ((200.0, 400.0), [-7.5e305, -7.5e305, math.inf], [1.0, 1.0, 1e-320], math.nan),
        ((0.25, 300.0), [math.inf, 4e305, 4e305], [5e-324, 1.0, 1.0], math.inf),
        ((0.25, 300.0), [math.inf, 4e305, 4e305], [1e-320, 1.0, 1.0], math.inf),
    ],
    ids=["of-the-other-sign", "of-the-same-sign-and-a-weight-that-rounds-to-0", "of-the-same-sign"],
)
@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["positive-infinity", "negative-infinity"])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_an_infinite_value_beside_finite_products_summing_beyond_the_float_range_is_float64(
    cuts, values, flows, expected, sign
):
    """Two values of ∓7.5e305 W at 1 m³/s over 200 s give finite products of ∓1.5e308 whose sum is not finite,
    beside ±∞ W at 1e-320 m³/s, a weight below the normal range.  A sum of finite values beyond the float range
    is plain float64 also beside an infinite value: ∓∞ ± ∞ is NaN, as before.  It was the infinity of that
    value.  Beside ±4e305 W at 1 m³/s over 299.75 s and 300 s, finite products whose sum overflows to ±∞, the
    infinite value gives that infinity, also where its weight (5e-324 m³/s over 0.25 s) rounds to 0: it was
    NaN, ∞ · 0."""
    q = {"q [m3/s]": [*flows, 1.0]}
    device = _SplitInThree(cuts, "meter [W]", [sign * v for v in values] + [3.0], FLOW, q)
    df = _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    np.testing.assert_equal(float(df["meter [W]"].iloc[0]), sign * expected)  # NaN equals NaN


@pytest.mark.parametrize(
    "cuts, values, rule, flows, expected",
    [
        ((0.25, 300.0), [math.inf, -4e305, -4e305], FLOW, [5e-324, 1.0, 1.0], math.inf),
        ((300.0, 599.75), [-4e305, -4e305, math.inf], FLOW, [1.0, 1.0, 5e-324], math.nan),
        ((200.0, 400.0), [math.inf, -7.5e305, -7.5e305], "mean", None, math.inf),
        ((200.0, 400.0), [-7.5e305, -7.5e305, math.inf], "mean", None, math.nan),
    ],
    ids=[
        "flow-weighted-infinity-first",
        "flow-weighted-infinity-last",
        "time-averaged-infinity-first",
        "time-averaged-infinity-last",
    ],
)
@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["positive-infinity", "negative-infinity"])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_an_infinite_value_and_finite_products_of_the_other_sign_meet_in_the_order_of_the_pieces(
    cuts, values, rule, flows, expected, sign
):
    """``Σ x · weight`` adds its terms in the order of the pieces.  Two finite products of the other sign, each
    finite but summing beyond the float range (∓4e305 W at 1 m³/s over 299.75 s and 300 s, or ∓7.5e305 W over
    200 s each), overflow only where they are added before the infinite value: the infinity added first stays
    that infinity, the overflow added first meets it as ∓∞ ± ∞ = NaN."""
    extra = None if flows is None else {"q [m3/s]": [*flows, 1.0]}
    device = _SplitInThree(cuts, "meter [W]", [sign * v for v in values] + [3.0], rule, extra)
    df = _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    np.testing.assert_equal(float(df["meter [W]"].iloc[0]), sign * expected)  # NaN equals NaN


@pytest.mark.parametrize("strict", ["raise", "warn"])
def test_a_time_average_of_the_smallest_values_over_short_pieces_is_not_lost(strict):
    """1 and 2 units of the smallest float (5e-324) over two 0.25 s pieces average to 1.5 units, rounded to 2
    (1e-323).  Before, each product with 0.25 s rounded to 0 and the average was 0."""

    def run():
        device = _SplitAt(0.25, "meter [W]", [5e-324, 1e-323, 3.0], "mean")
        return _boiler(subsystems={"meter": device}).analyze_dynamic(1.0, 0.5, 45.0, [], [20.0, 20.0])

    with _strict(strict):
        df = run()
    assert float(df["meter [W]"].iloc[0]) == 1e-323
    pd.testing.assert_frame_equal(df, run())


@contextlib.contextmanager
def _strict(how: Literal["raise", "warn"]):
    """NumPy errors of every kind raised (``"raise"``) or warned with warnings turned into errors (``"warn"``)."""
    with np.errstate(all=how), warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


class _Sensor:
    """A flow whose ``__float__`` takes the square root of −1 with NumPy (NaN, or an error under strict settings)."""

    def __float__(self) -> float:
        return float(np.sqrt(np.float64(-1.0)))


@pytest.mark.parametrize("first", ["meter [W]", "q [m3/s]"])
@pytest.mark.parametrize("strict", ["raise", "warn"])
def test_an_error_a_device_value_raises_when_read_is_kept(first, strict):
    """A flow that raises under the caller's NumPy settings stops the run with a ``ValueError`` naming the flow
    column, whether the flow is first read by its own rule or as the weight of the readings.  Read as a weight,
    the error was ignored: the flow became NaN and the readings 10 and 20 averaged to 20, saved."""
    columns = {"meter [W]": [10.0, 20.0, 3.0, 3.0], "q [m3/s]": [_Sensor(), 1.0, 1.0, 1.0]}
    second = next(c for c in columns if c != first)
    device = _Column(first, columns[first], None, {second: columns[second]})
    device.aggregation = {"meter [W]": ("flow", "q [m3/s]"), "q [m3/s]": "mean"}
    with _strict(strict), pytest.raises(ValueError, match=re.escape("column 'q [m3/s]' cannot be aggregated")):
        _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


class _UnhashableText(str):
    """A string that cannot be hashed."""

    __hash__ = None  # type: ignore[assignment]


@pytest.mark.parametrize("weight", [["q"], {}, _UnhashableText("q")], ids=["list", "dict", "unhashable-string"])
def test_a_weight_that_names_no_column_is_refused_only_where_it_is_used(weight):
    """A rule for a column the lamp does not report is not used, whatever its weight; preparing the rules hashed
    the weight and stopped the run with ``TypeError``.  Used, the weight is named in a ``ValueError``."""
    lamp = _Lamp([1.0, 1.0, 2.0], {"unused": ("flow", weight)}, [10, 20, 30])
    df = _boiler(subsystems={"lamp": lamp}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert df["reading [-]"].tolist() == [15.0, 30]
    lamp = _Lamp([1.0, 1.0, 2.0], {"reading [-]": ("flow", weight)}, [10, 20, 30])
    with pytest.raises(ValueError, match=re.escape(f"by {weight!r}, which cannot name a column: it cannot be hashed")):
        _boiler(subsystems={"lamp": lamp}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


def test_a_weight_equal_to_a_reported_column_but_unhashable_is_not_called_unreported():
    """``"X_uv [W]"`` is reported; a string equal to it that cannot be hashed still names no column, and the
    error says why instead of calling the column unreported."""
    lamp = _Lamp([1.0, 1.0, 2.0], {"reading [-]": ("flow", _UnhashableText("X_uv [W]"))}, [10, 20, 30])
    with pytest.raises(ValueError, match=r"by 'X_uv \[W\]', which cannot name a column: it cannot be hashed$"):
        _boiler(subsystems={"lamp": lamp}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    lamp = _Lamp([1.0, 1.0, 2.0], {"reading [-]": ("flow", "q")}, [10, 20, 30])
    with pytest.raises(ValueError, match=re.escape("by the column 'q', which no device reported in this run")):
        _boiler(subsystems={"lamp": lamp}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


@pytest.mark.parametrize("step", [600, 300], ids=["split", "unsplit"])
def test_a_set_weight_beside_its_frozenset_column_says_it_cannot_be_hashed(step):
    """A set is found among the reported columns when one of them is the frozenset of its elements, yet cannot be
    looked up as a column.  The run stopped with an unnamed ``TypeError``, also without a split step; now the
    ``ValueError`` names the device, the column and why."""
    n = 1200 // step + (step == 600)
    device = _HalfSplit("reading [-]", [10.0] * n, ("flow", {"q"}), {frozenset({"q"}): [1.0] * n})
    with pytest.raises(ValueError, match=re.escape("by {'q'}, which cannot name a column: it cannot be hashed")):
        _boiler(subsystems={"meter": device}).analyze_dynamic(1200, step, 45.0, [], [20.0] * (1200 // step))


class _Unshown(str):
    """A column name whose ``repr`` fails."""

    def __repr__(self) -> str:
        raise RuntimeError("no repr")


@pytest.mark.parametrize("step", [600, 300], ids=["split", "unsplit"])
def test_a_weight_whose_repr_fails_still_weighs(step):
    """A weight that names its column but cannot be displayed is used as it is: the split step averaged 10 and
    20 weighted by 3 and 1 to 12.5.  It was displayed for a message before any error and stopped the run."""
    n = 1200 // step + (step == 600)
    device = _HalfSplit(
        "reading [-]", [10.0, 20.0, 30.0, 40.0][:n], ("flow", _Unshown("q")), {"q": [3.0, 1.0, 1.0, 1.0][:n]}
    )
    df = _boiler(subsystems={"meter": device}).analyze_dynamic(1200, step, 45.0, [], [20.0] * (1200 // step))
    assert df["reading [-]"].tolist() == ([12.5, 30.0] if step == 600 else [10.0, 20.0, 30.0, 40.0])


@pytest.mark.parametrize(
    "weight, shown", [([_Unshown("q")], "list"), ({10**5000}, "set")], ids=["failing-repr", "integer-too-long"]
)
def test_a_weight_that_cannot_be_displayed_is_named_by_its_type(weight, shown):
    """An unhashable weight whose ``repr`` fails, or holds an integer too long to display, is named by its type;
    the message keeps the device, the column and why.  The run stopped with the error of ``repr``.  The limit on
    the digits of a displayed integer is Python's default (4,300) during the test, whatever the interpreter was
    given, so the integer of 5,001 digits cannot be displayed."""
    device = _HalfSplit("reading [-]", [10.0] * 3, ("flow", weight), {"q": [1.0] * 3})
    message = (
        f"subsystem 'meter' weights its column 'reading [-]' by <{shown} object that cannot be displayed>, which "
        "cannot name a column: it cannot be hashed"
    )
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    finally:
        sys.set_int_max_str_digits(limit)


def test_an_unreadable_weight_whose_name_cannot_be_displayed_is_named_by_its_type():
    """The message for a flow that ``float()`` cannot read names the flow column by its type when its ``repr``
    fails, and keeps the column it weights, the step and the value."""
    device = _HalfSplit("reading [-]", [10.0] * 3, ("flow", _Unshown("q")), {"q": ["oops", 1.0, 1.0]})
    message = (
        "column <_Unshown object that cannot be displayed> cannot be aggregated as the flow weight of "
        "'reading [-]' in step 0: the piece starting at 0.0 s holds 'oops' (str), which float() cannot read"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


class _OddKey:
    """A key equal in hash to ``"X_uv [W]"`` whose comparison gives an array, which has no truth value."""

    def __hash__(self) -> int:
        return hash("X_uv [W]")

    def __eq__(self, other: object) -> Any:
        return np.array([True, False])


def test_an_unused_rule_does_not_compare_its_weight():
    """A rule for a column the lamp does not report is not used: its weight is not compared with the copied
    exergy columns.  Mapping weights that name a copy compared it and stopped the run with ``ValueError``."""
    lamp = _Lamp([1.0, 1.0, 2.0], {"unused": ("flow", _OddKey())}, [10, 20, 30])
    df = _boiler(subsystems={"lamp": lamp}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert df["reading [-]"].tolist() == [15.0, 30]


class _Lamp:
    """A device reporting its electricity ``E_uv [W]`` (one value per 300 s piece, the first 600 s step split)."""

    def __init__(self, values: list, aggregation: dict, readings: list | None = None) -> None:
        self.values, self.aggregation, self.readings = values, aggregation, readings

    def breakpoints(self, t0, t1):
        return [300.0] if t0 < 300.0 < t1 else []

    def step(self, *args):
        return {}

    def assemble_results(self, ctx, *args):
        k = int(ctx.current_time_s // 300)
        return {"E_uv [W]": self.values[k]} | ({"reading [-]": self.readings[k]} if self.readings else {})


def test_the_exergy_copied_from_a_device_electricity_is_that_electricity():
    """``X_uv`` copies ``E_uv`` in every row: it is not read again, by the average or by the check of the host's
    rows.  The check read it, so a value read once stopped the run, and an unsplit value that cannot be read
    raised the device's ``RuntimeError``."""
    lamp = _Lamp([_ReadOnce(1.0), 2.0, _FloatFails()], {"E_uv [W]": "mean"})
    df = _boiler(subsystems={"lamp": lamp}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert df["E_uv [W]"].iloc[0] == df["X_uv [W]"].iloc[0] == 1.5
    assert df["E_uv [W]"].iloc[1] is df["X_uv [W]"].iloc[1]


def test_the_copied_exergy_follows_the_rule_of_the_electricity():
    """``E_uv`` taken at the end of the step: ``X_uv`` is that value, not an average of its own (1e306 W and
    5e305 W over 300 s each, which overflowed)."""
    lamp = _Lamp([1e306, 5e305, 3.0], {"E_uv [W]": "last"})
    df = _boiler(subsystems={"lamp": lamp}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert df["E_uv [W]"].tolist() == df["X_uv [W]"].tolist() == [5e305, 3.0]


@pytest.mark.parametrize(
    "weight",
    ["E_uv [W]", "X_uv [W]", np.str_("X_uv [W]"), UserString("X_uv [W]")],
    ids=["electricity", "copy", "numpy-string", "user-string"],
)
def test_a_weight_naming_the_copied_exergy_reads_the_electricity_once(weight):
    """Readings of 10 and 20 weighted by the lamp's power (1 W in both pieces) average to 15 whichever of the
    two equal columns names the weight, also by a key equal to the copy's name.  By ``X_uv`` the first power
    was read a second time (a value read once stopped the run; one that reads 1, then 3, gave 12.5)."""
    lamp = _Lamp([_ReadOnce(1.0), 1.0, 2.0], {"E_uv [W]": "mean", "reading [-]": ("flow", weight)}, [10, 20, 30])
    df = _boiler(subsystems={"lamp": lamp}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert df["reading [-]"].tolist() == [15.0, 30]
    assert df["E_uv [W]"].tolist() == df["X_uv [W]"].tolist() == [1.0, 2.0]


def test_a_value_the_copied_exergy_holds_is_named_in_the_electricity_column():
    lamp = _Lamp([1.0, "bad", 3.0], {"E_uv [W]": "mean"})
    with pytest.raises(ValueError, match=r"column 'E_uv \[W\]' cannot .* starting at 300\.0 s holds 'bad'"):
        _boiler(subsystems={"lamp": lamp}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


def test_the_copied_exergy_takes_no_rule_of_its_own():
    """A rule for ``X_uv`` would only make it differ from ``E_uv``."""
    lamp = _Lamp([1.0, 2.0, 3.0], {"E_uv [W]": "mean", "X_uv [W]": "sum"})
    with pytest.raises(ValueError, match=re.escape("which the host copies from 'E_uv [W]' in every row")):
        _boiler(subsystems={"lamp": lamp}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


def test_a_flow_weighted_column_reads_its_values_before_its_weights():
    """A weight that cannot be read at 0 s is not reported before the column's own value at 300 s."""
    weights = {"q [m3/s]": ["first", 1e-4, 1e-4, 1e-4]}
    device = _Column("T_dev [°C]", [10.0, "bad", 25.0, 25.0], ("flow", "q [m3/s]"), weights)
    model = _boiler(subsystems={"meter": device})
    with pytest.raises(ValueError, match=r"column 'T_dev \[°C\]' cannot .* starting at 300\.0 s holds 'bad'"):
        model.analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])


@pytest.mark.parametrize(
    "device",
    [_HalfSplit("count [-]", [1.0, 2.0, 1e306], "mean"), _Column("count [-]", [1.0, 2.0, 1e306, 1e306], "mean")],
    ids=["unsplit", "equal-pieces"],
)
def test_no_product_is_formed_that_the_row_does_not_use(device):
    """With overflow raising, a large value of an unsplit step, or the equal pieces of a split step next to one
    that is averaged (the common value is published as it is), never enter a ``value · dt`` product."""
    with np.errstate(over="raise"):
        df = _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert df["count [-]"].tolist() == [1.5, 1e306]


def test_a_flow_weighted_temperature_leaves_out_the_pieces_without_flow():
    """An idle piece's undefined temperature (NaN, no flow) does not enter the flow-weighted mean, and a step
    with no flow at all reports its last piece's temperature."""
    weights = {"q [m3/s]": [0.0, 1e-4, 0.0, 0.0]}
    device = _Column("T_dev [°C]", [math.nan, 30.0, 25.0, math.nan], ("flow", "q [m3/s]"), weights)
    df = _boiler(subsystems={"meter": device}).analyze_dynamic(1200, 600, 45.0, [], [20.0, 20.0])
    assert df["T_dev [°C]"].astype(float).tolist() == pytest.approx([30.0, math.nan], nan_ok=True, abs=0)
