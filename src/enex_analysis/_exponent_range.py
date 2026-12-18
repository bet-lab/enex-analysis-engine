"""Products and quotients evaluated over the whole float64 exponent range."""

import math


def product_quotient(x: float, y: float, z: float) -> float:
    """``x*y/z`` that underflows or overflows only with its value.

    ``x*y`` can overflow or lose its digits as a subnormal, and ``x/z`` or ``y/z`` can do the same, although the
    value of ``x*y/z`` is an ordinary float64.  Here each argument is split into its mantissa in [0.5, 1) and its binary
    exponent (:func:`math.frexp`, exact also for subnormal arguments), the mantissas are multiplied and divided, which
    gives a number in (0.25, 2) that neither underflows nor overflows, and the exponents are added; one
    :func:`math.ldexp` then scales the result.

    Arguments: finite floats of either sign, subnormal ones included, and ``z != 0``.  A zero ``x`` or ``y`` returns
    the signed zero of ``x*y/z``; ``z == 0`` raises :class:`ZeroDivisionError` as ``x*y/z`` does.  Non-finite
    arguments are not supported.

    Result and error, with ``u = 2**-53``: the two mantissa operations round once each, so before the scaling the
    result is the exact value times ``(1 + d1)*(1 + d2)`` with ``|d1|, |d2| <= u``.

    * Normal result: the scaling is exact, so the relative error is at most ``2*u + u**2`` (about 2.2e-16).
    * Subnormal result: the scaling rounds again, to the subnormal spacing 2**-1074, adding at most half of it
      (2**-1075) to the absolute error; the two roundings need not give the correctly rounded value.  Below half the
      smallest subnormal the result is a zero of the value's sign.
    * Overflow: when the rounded result reaches 2**1024 the signed infinity is returned (:func:`math.ldexp` raises
      :class:`OverflowError`).  That happens only where the exact value is at least ``2**1024/(1 + u)**2``, i.e. it
      overflows or is within two roundings of doing so; the caller's finiteness check then names it.
    """
    if x == 0 or y == 0:
        return x * y / z
    x_mantissa, x_exponent = math.frexp(x)
    y_mantissa, y_exponent = math.frexp(y)
    z_mantissa, z_exponent = math.frexp(z)
    mantissa = x_mantissa * y_mantissa / z_mantissa
    try:
        return math.ldexp(mantissa, x_exponent + y_exponent - z_exponent)
    except OverflowError:
        return math.copysign(math.inf, mantissa)
