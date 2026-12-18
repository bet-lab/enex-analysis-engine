"""Products and quotients evaluated over the whole float64 exponent range."""

import math
from collections.abc import Iterable


def product_quotient(factors: Iterable[float], divisors: Iterable[float] = ()) -> float:
    """The exact value of ``prod(factors)/prod(divisors)`` rounded once to float64.

    Evaluated one operation at a time, a product or quotient of several floats can overflow, or underflow to a
    subnormal or to 0, in an intermediate result although its value is an ordinary float64 (``1e-200*1e-200`` is 0
    before the division by ``1e-300``), and each operation rounds again.  Here every argument is taken as the exact rational number it is
    (:meth:`float.as_integer_ratio`), the numerator and denominator are multiplied out as integers, and one integer
    true division (which CPython rounds correctly, to the nearest float64 with ties to even, subnormals included)
    gives the result.  So the result underflows or overflows only with the value itself.

    Arguments: finite floats of either sign, subnormal ones included; a non-finite argument raises the
    :class:`OverflowError` or :class:`ValueError` of :meth:`float.as_integer_ratio`.

    * A zero factor returns a zero with the sign of the product of the arguments' signs, as evaluating the
      expression in float64 does (``-0.0`` counts as negative); a zero divisor raises :class:`ZeroDivisionError`.
    * A value below half the smallest subnormal rounds to a zero of the value's sign.
    * A value that rounds to 2**1024 or beyond returns the infinity of its sign (the integer division raises
      :class:`OverflowError` there); the caller's finiteness check then names it.
    """
    numerator = denominator = 1
    negative = False
    zero = False
    for value in factors:
        if value == 0:
            zero = True
            negative ^= math.copysign(1.0, value) < 0
            continue
        top, bottom = value.as_integer_ratio()
        numerator *= top
        denominator *= bottom
    for value in divisors:
        if value == 0:
            raise ZeroDivisionError("product_quotient: a divisor is zero")
        top, bottom = value.as_integer_ratio()
        numerator *= bottom
        denominator *= top
    if zero:
        negative ^= (numerator < 0) != (denominator < 0)
        return -0.0 if negative else 0.0
    try:
        return numerator / denominator
    except OverflowError:
        return math.inf if (numerator > 0) == (denominator > 0) else -math.inf
