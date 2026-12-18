"""``product_quotient``: the exact value of a product over a product, rounded once to float64.

Every result is compared for equality with the correct rounding of the exact rational value, formed here by integer
arithmetic independent of the helper (round to nearest, ties to even, subnormals and overflow included).
"""

import math
import random
import struct
import sys
from fractions import Fraction

import pytest

from enex_analysis._exponent_range import product_quotient

SMALLEST_NORMAL = sys.float_info.min
LARGEST = sys.float_info.max


def _correctly_rounded(value: Fraction) -> float:
    """``value`` rounded to the nearest float64, ties to even; an infinity where it rounds to 2**1024 or beyond."""
    if value == 0:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    # 2**exponent <= magnitude < 2**(exponent + 1)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < Fraction(2) ** exponent:
        exponent -= 1
    quantum = max(exponent - 52, -1074)  # the float64 spacing at that exponent, never below the smallest subnormal
    scaled = magnitude / Fraction(2) ** quantum
    whole, rest = divmod(scaled.numerator, scaled.denominator)
    if 2 * rest > scaled.denominator or (2 * rest == scaled.denominator and whole % 2 == 1):
        whole += 1
    if whole * Fraction(2) ** quantum >= Fraction(2) ** 1024:
        return sign * math.inf
    return sign * math.ldexp(whole, quantum)


def _exact(factors: tuple[float, ...], divisors: tuple[float, ...] = ()) -> Fraction:
    value = Fraction(1)
    for factor in factors:
        value *= Fraction(factor)
    for divisor in divisors:
        value /= Fraction(divisor)
    return value


def _assert_rounded_once(factors: tuple[float, ...], divisors: tuple[float, ...] = ()) -> None:
    exact = _exact(factors, divisors)
    want = _correctly_rounded(exact)
    got = product_quotient(factors, divisors)
    assert got == want, (factors, divisors, got, want)
    if got == 0:
        # A value below half the smallest subnormal rounds to the zero of its sign.
        assert math.copysign(1.0, got) == (-1.0 if exact < 0 else 1.0), (factors, divisors, got)


def _any_float(rng: random.Random) -> float:
    """A finite nonzero float64 of either sign from uniformly drawn bits (every binade, subnormals included)."""
    while True:
        value: float = struct.unpack("<d", rng.getrandbits(64).to_bytes(8, "little"))[0]
        if math.isfinite(value) and value != 0:
            return value


def test_the_correct_rounding_of_the_test_is_that_of_float64():
    """The reference rounding agrees with float64 where float64 itself rounds once: a product or quotient of two
    floats, and the conversion of a decimal string."""
    rng = random.Random(3)
    for _ in range(2000):
        x, y = _any_float(rng), _any_float(rng)
        assert _correctly_rounded(Fraction(x) * Fraction(y)) == x * y
        assert _correctly_rounded(Fraction(x) / Fraction(y)) == x / y
    assert _correctly_rounded(Fraction(1, 2**1075)) == 0.0  # half the smallest subnormal: the tie goes to even 0
    assert _correctly_rounded(Fraction(3, 2**1076)) == 5e-324
    assert _correctly_rounded(Fraction(2**1024 - 2**970)) == math.inf  # the tie above the largest float64
    assert _correctly_rounded(Fraction(2**1024 - 2**970 - 1)) == LARGEST


def test_random_quotients_over_the_whole_range_are_rounded_once():
    rng = random.Random(20261219)
    for _ in range(20000):
        _assert_rounded_once((_any_float(rng), _any_float(rng)), (_any_float(rng),))


def test_random_products_of_several_factors_are_rounded_once():
    rng = random.Random(20261220)
    for _ in range(5000):
        factors = tuple(_any_float(rng) for _ in range(rng.randint(1, 6)))
        divisors = tuple(_any_float(rng) for _ in range(rng.randint(0, 2)))
        _assert_rounded_once(factors, divisors)


@pytest.mark.parametrize(
    ("x_exponent", "y_exponent"),
    [(1023, 1), (-511, -511), (-525, -550), (-537, -537)],
    ids=["largest float64", "smallest normal", "smallest subnormal", "subnormal range"],
)
def test_values_at_the_edges_of_the_float64_range_are_rounded_once(x_exponent, y_exponent):
    """``x*y/z`` within a few roundings of a power of two where float64 changes: the largest finite value and
    overflow, the smallest normal value, and the subnormal range down to its smallest value.  ``z`` is the float64
    product of the two mantissas or the next float above it, so the exact value lies just below or above the edge.
    Two roundings (of the mantissas, then of the scaling) can land on the other side of it there."""
    rng = random.Random(1411)
    for _ in range(4000):
        a, b = rng.uniform(0.75, 1.0), rng.uniform(0.75, 1.0)
        for z in (a * b, math.nextafter(a * b, math.inf)):
            _assert_rounded_once((math.ldexp(a, x_exponent), math.ldexp(b, y_exponent)), (z,))


@pytest.mark.parametrize(
    ("x", "y", "z", "expected"),
    [
        (1.1827012458889093e-154, 1.3142333168384533e-154, 0.6985590052531383, math.nextafter(SMALLEST_NORMAL, 0.0)),
        (1.40389173137205e-154, 1.3542986993386576e-154, 0.854483431433164, math.nextafter(SMALLEST_NORMAL, 0.0)),
        (7.894560289131191e-159, 2.152023886184521e-166, 0.687733804450476, 5e-324),
        (8.427789845651016e307, 1.6179017190394154, 0.7584907242818185, LARGEST),
        (8.45954421544434e307, 1.81581768405038, 0.854483431433164, math.nextafter(LARGEST, 0.0)),
        (8.864529025955753e307, 1.8609874478344322, 0.9176636951184174, LARGEST),
    ],
    ids=[
        "just below the smallest normal",
        "just below the smallest normal, second",
        "smallest subnormal",
        "largest float64, not overflow",
        "just below the largest float64",
        "largest float64 although the exact value is above it",
    ],
)
def test_values_that_two_roundings_put_across_an_edge_are_rounded_once(x, y, z, expected):
    """Rounding the mantissas first and the scaling after gave the smallest normal value, 0, inf and the largest
    float64 for the first, third, fourth and fifth inputs; the last exact value is 0.238 of a spacing above the
    largest float64 and rounds to it."""
    assert product_quotient((x, y), (z,)) == expected
    _assert_rounded_once((x, y), (z,))


@pytest.mark.parametrize(
    ("factors", "divisors"),
    [
        ((-2.6e-18, -2e306), (1e306,)),  # 5.2e-18 although the quotient -2.6e-18/1e306 is subnormal
        ((1e-200, 1e-200), (1e-300,)),  # 1e-100 although the product 1e-200*1e-200 underflows to 0
        ((1e300, 1e300), (1e300,)),  # 1e300 although the product 1e300*1e300 overflows
        ((5e-324, 1e300), (1e-10,)),  # a subnormal argument
        ((1005, 1.225, 7.9e-310, 3e25, 1e-10), ()),  # c_a*rho_a*dV is subnormal before the large factors
    ],
    ids=["quotient subnormal", "product underflows", "product overflows", "subnormal argument", "several factors"],
)
def test_a_value_whose_intermediates_leave_the_range_is_returned(factors, divisors):
    _assert_rounded_once(factors, divisors)
    assert math.isfinite(product_quotient(factors, divisors))
    assert product_quotient(factors, divisors) >= SMALLEST_NORMAL


def test_zero_signed_zero_overflow_underflow_and_division_by_zero():
    assert product_quotient((0.0, 5.0), (2.0,)) == 0.0
    assert math.copysign(1.0, product_quotient((-0.0, 5.0), (2.0,))) == -1.0
    assert math.copysign(1.0, product_quotient((3.0, 0.0), (-2.0,))) == -1.0
    assert math.copysign(1.0, product_quotient((-3.0, -0.0), (-2.0,))) == -1.0
    assert math.copysign(1.0, product_quotient((-0.0, -0.0), (2.0,))) == 1.0
    assert product_quotient((1e300, 1e300), (1e-300,)) == math.inf
    assert product_quotient((-1e300, 1e300), (1e-300,)) == -math.inf
    assert product_quotient((1e300, 1e300), (-1e-300,)) == -math.inf
    assert product_quotient((1e-300, 1e-300), (1e300,)) == 0.0
    assert math.copysign(1.0, product_quotient((-1e-300, 1e-300), (1e300,))) == -1.0
    assert product_quotient((5e-324, 0.5), (1.0,)) == 0.0  # exactly half the smallest subnormal: ties to even 0
    assert product_quotient((5e-324, 0.75), (1.0,)) == 5e-324
    assert product_quotient((3.0,)) == 3.0
    with pytest.raises(ZeroDivisionError):
        product_quotient((1.0, 1.0), (0.0,))
    with pytest.raises(ZeroDivisionError):
        product_quotient((0.0, 1.0), (-0.0,))
