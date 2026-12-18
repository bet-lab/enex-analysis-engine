"""``product_quotient``: ``x*y/z`` over the whole float64 exponent range, against exact rational values."""

import math
import random
import struct
import sys
from fractions import Fraction

import pytest

from enex_analysis._exponent_range import product_quotient

U = Fraction(1, 2**53)
HALF_SUBNORMAL = Fraction(1, 2**1075)
OVERFLOW = Fraction(2**1024)


def _exact(x: float, y: float, z: float) -> Fraction:
    return Fraction(x) * Fraction(y) / Fraction(z)


def _assert_within_the_documented_error(x: float, y: float, z: float) -> None:
    exact = _exact(x, y, z)
    result = product_quotient(x, y, z)
    if math.isinf(result):
        assert abs(exact) * (1 + U) ** 2 >= OVERFLOW, (x, y, z, result)
        assert math.copysign(1.0, result) == (1.0 if exact > 0 else -1.0)
        return
    assert abs(exact) * (1 + U) ** 2 < OVERFLOW or abs(exact) <= Fraction(sys.float_info.max), (x, y, z, result)
    assert abs(Fraction(result) - exact) <= (2 * U + U * U) * abs(exact) + HALF_SUBNORMAL, (x, y, z, result)
    assert result == 0 or (result > 0) == (exact > 0)


def _any_float(rng: random.Random) -> float:
    """A finite float64 of either sign from uniformly drawn bits (every binade, subnormals included)."""
    while True:
        value: float = struct.unpack("<d", rng.getrandbits(64).to_bytes(8, "little"))[0]
        if math.isfinite(value) and value != 0:
            return value


def test_random_arguments_over_the_whole_range_stay_within_the_documented_error():
    rng = random.Random(20261219)
    for _ in range(20000):
        _assert_within_the_documented_error(_any_float(rng), _any_float(rng), _any_float(rng))


def test_results_near_the_subnormal_and_overflow_limits_stay_within_the_documented_error():
    """Arguments whose result lies within a few binades of the smallest subnormal, the smallest normal or the largest
    float64, where the scaling rounds or the result overflows."""
    rng = random.Random(7)
    for target in (-1074, -1060, -1022, -1000, 1000, 1023, 1024):
        for _ in range(2000):
            x = math.ldexp(rng.uniform(0.5, 1.0), rng.randint(-1074, 1024))
            z = math.ldexp(rng.uniform(0.5, 1.0), rng.randint(-1074, 1024))
            # y such that x*y/z is near 2**target, kept inside the float64 range
            exponent = target - math.frexp(x)[1] + math.frexp(z)[1]
            if not -1074 <= exponent <= 1023:
                continue
            y = math.ldexp(rng.uniform(0.5, 1.0), exponent) * rng.choice((1.0, -1.0))
            _assert_within_the_documented_error(x, y, z)


@pytest.mark.parametrize(
    ("x", "y", "z", "expected"),
    [
        # Air cooled by 2.6e-18 K at an inlet 1e306 degC below the 3e306 degC dead state: the first term of the coil
        # exergy change.  D/T_in_K is 2.6e-324 and rounds to 4.94e-324 (r*(T_in - T0) = 9.88e-18 K); D*(T_in - T0)
        # overflows.
        (-2.6e-18, -2e306, 1e306, _exact(-2.6e-18, -2e306, 1e306)),
        # A product that is subnormal while the result is normal: 1e-200 * 1e-200 / 1e-300.
        (1e-200, 1e-200, 1e-300, _exact(1e-200, 1e-200, 1e-300)),
        # A product that overflows while the result is normal: 1e300 * 1e300 / 1e300.
        (1e300, 1e300, 1e300, _exact(1e300, 1e300, 1e300)),
        # Subnormal arguments: 5e-324 * 1e300 / 1e-10.
        (5e-324, 1e300, 1e-10, _exact(5e-324, 1e300, 1e-10)),
    ],
    ids=["coil first term", "product underflows", "product overflows", "subnormal argument"],
)
def test_a_value_whose_intermediates_leave_the_range_is_returned(x, y, z, expected):
    assert float(expected) == pytest.approx(product_quotient(x, y, z), rel=4e-16, abs=0)
    _assert_within_the_documented_error(x, y, z)


def test_zero_signed_zero_overflow_underflow_and_division_by_zero():
    assert product_quotient(0.0, 5.0, 2.0) == 0.0
    assert math.copysign(1.0, product_quotient(-0.0, 5.0, 2.0)) == -1.0
    assert math.copysign(1.0, product_quotient(3.0, 0.0, -2.0)) == -1.0
    assert product_quotient(1e300, 1e300, 1e-300) == math.inf
    assert product_quotient(-1e300, 1e300, 1e-300) == -math.inf
    assert product_quotient(1e-300, 1e-300, 1e300) == 0.0
    assert math.copysign(1.0, product_quotient(-1e-300, 1e-300, 1e300)) == -1.0
    assert product_quotient(5e-324, 0.5, 1.0) in (0.0, 5e-324)  # exactly half the smallest subnormal
    assert product_quotient(5e-324, 0.75, 1.0) == 5e-324
    with pytest.raises(ZeroDivisionError):
        product_quotient(1.0, 1.0, 0.0)
