"""Tri-diagonal solvers and the stratified-tank loop coefficient helper.

Provides:

- ``TDMA``: solve a tri-diagonal system with LAPACK's partially pivoted
  tri-diagonal LU (``dgttrf``/``dgttrs``, O(N)) and reject matrices that are
  singular to working precision.
- ``solve_tridiagonal_with_entry``: solve a tri-diagonal system plus one
  extra coefficient anywhere in the matrix (Sherman–Morrison update, with a
  dense LU fallback when the update is numerically unreliable).
- ``_add_loop_advection_terms``: inject the implicit advection terms of a
  closed external loop into padded-N coefficient arrays.

Off-diagonal conventions. Both ``TDMA`` and ``solve_tridiagonal_with_entry`` accept exactly two layouts
for the lower diagonal ``a`` and the upper diagonal ``c`` of an N×N matrix
``A`` with main diagonal ``b``:

- compact: ``len(a) == len(c) == N - 1``; ``A[i + 1, i] = a[i]`` and
  ``A[i, i + 1] = c[i]``.
- padded: ``len(a) == len(c) == N``; ``A[i, i - 1] = a[i]`` and
  ``A[i, i + 1] = c[i]``. The slots ``a[0]`` and ``c[N - 1]`` lie outside the
  matrix and are ignored whatever they contain.

Any other combination of lengths (including one compact and one padded array)
raises ``ValueError``.

Scaling. Each equation is first divided by the power of two nearest above its
largest coefficient (row equilibration). The right-hand side is then scaled
as a whole only where that loses nothing: when its largest entry is below 0.5
it is multiplied by the power of two that brings that entry into [0.5, 1),
which is exact; otherwise it is left alone. If that solve overflows, it is
repeated once with the right-hand side divided by the power of two that
brings its largest entry into [0.5, 1). The solution is multiplied back by the power used. Both the
test below and the solve use this scaled system, so pivots are chosen on
comparable rows and the test is independent of the units of each equation:
``1e-310 · I x = 1e-310 · 1`` solves to ``x = 1``, and a finite solution near
the overflow limit is not lost to an overflowing intermediate.

The row scaling is exact except where a coefficient lies more than the
exponent range (about 1e-308) below the largest coefficient of its row: the
scaled coefficient is then subnormal and loses digits. When that happens the
solution is refined once: the residual is formed from the original
coefficients, each product carrying its exponent separately so that nothing
is rounded to the subnormal range, and the correction is solved with the
same factorization. A solution component that depends on such a coefficient
(``1e-299 · x0 + 2.9e17 · x3 = 9e-158`` next to ``x0 = 4.6e219``) is then
correct to working precision instead of to the 8 digits the subnormal
coefficient keeps. The refined solution is kept only if no equation
is satisfied worse than before: each row's componentwise backward error
``|d - A x|_i / (|d| + |A| |x|)_i`` (formed after dividing the row by its
largest term, so that nothing overflows when ``x`` is near the overflow
limit) must stay below the larger of twice its previous value and
``1024 eps``, and the error of some row above that tolerance must at least
halve.
When the rounded coefficient made one component wrong by orders of
magnitude, the correction can pass through a pivot row where it is the
difference of large terms and spoil a component that was right; that row's
error rises to order one and the unrefined solution is kept. Right-hand side entries are rounded likewise only when
the scaled entry is subnormal; arithmetic on such an entry has the absolute
precision 2**-1074, so a component computed from it can keep fewer digits
(``x0 = -3.58e-308`` from ``d0 = 5.1e-322`` came back 5e-12 off, relative,
once in 60 000 random systems). Scaling the right-hand side down — only
in the repeated solve, after the first one overflowed — rounds only entries
more than the exponent range below its largest one. The guarantee is
normwise, as for any partially pivoted LU: solution components smaller than
about ``eps · ‖x‖∞ · cond`` carry no guaranteed digits. For example, in
``2 x1 = 6.5e-162``, ``1.7e18 x1 - 1.1e9 x2 = -5.7e109`` pivoting takes
``x1`` from the second equation, where it is the difference of two terms of
size 5.7e109; ``x1`` comes back as 4.9e75 instead of 3.25e-162, an error of
``1e-25 · ‖x‖∞``. Refinement in working precision does not remove such an
error, which only a different pivot order would avoid.

Singularity test. The scaled matrix ``A`` is treated as singular when LAPACK meets an exact
zero pivot or when its reciprocal condition number in the ∞-norm,
``rcond = 1 / (‖A‖∞ ‖A⁻¹‖∞)``, is below ``N · eps`` (``eps`` = 2.2e-16 for
float64). Partially pivoted LU has a backward error of order ``N · eps``, so
the relative forward error of the computed solution is bounded by roughly
``N · eps / rcond``; below the threshold that bound exceeds one and no digit
of the solution is guaranteed.

``‖A⁻¹‖∞`` is not computed exactly (that would cost O(N²)). The test uses the
largest of three lower bounds, each of which can only make ``rcond`` larger
than the truth, never smaller, so a matrix whose true ``rcond`` passes is not
rejected:

1. LAPACK's Hager–Higham estimate (``dgtcon``/``dgecon``). It is usually
   within a small factor of ``‖A⁻¹‖∞`` but can miss it by many orders of
   magnitude, e.g. on exactly singular matrices whose null vector is
   orthogonal to the estimator's probe vectors.
2. The smallest pivot. With ``A = P L U``, ``|L| ≤ 1`` and unit diagonal,
   subtracting ``u_kk · P L e_k e_kᵀ`` (∞-norm ``|u_kk|``) makes ``A``
   singular, so ``‖A⁻¹‖∞ ≥ 1 / min_k |u_kk|``. A pivot at rounding level
   flags a singular matrix even when the right-hand side lies in its range.
3. The solution itself: ``‖A⁻¹‖∞ ≥ ‖x‖∞ / ‖d‖∞`` for ``d ≠ 0``. A singular
   system without a solution makes LU return ``‖x‖ ≈ ‖d‖ / eps``.

Remaining limitation: all three are lower bounds. A matrix whose true
``rcond`` is below ``N · eps`` is still accepted when the estimate falls
short, every computed pivot stays above rounding level and ``d`` lies (to
rounding) in the range of ``A`` — a consistent, nearly singular system. The
returned ``x`` then satisfies ``A x ≈ d`` to a small backward error but is
not unique, and its components along the near null space are not reliable.

Only rows are equilibrated. A system that becomes well conditioned only after
its columns are scaled too — typically one whose solution components differ
by more than about ``1 / (N eps)`` in magnitude, such as ``x = (1, 1e300)``
coupled through rows of ordinary size — has a row-equilibrated ``rcond``
below ``N · eps`` and is rejected, although a column-scaled solve could
return it accurately.
"""

import numbers
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from scipy.linalg import lapack

__all__ = ["TDMA", "solve_tridiagonal_with_entry"]

_EPS = float(np.finfo(float).eps)
_TINY = float(np.finfo(float).tiny)  # smallest normal double
# A refinement step may leave a row's componentwise backward error up to this
# (rounding level of a backward-stable tri-diagonal solve), see ``_refine``.
_REFINE_ROW_TOLERANCE = 1024 * _EPS
# Accepted normwise backward error of the Sherman–Morrison solution, in units
# of N·eps; a backward-stable solve stays well below it.
_RESIDUAL_TOL_FACTOR = 64.0


def _singular_threshold(n):
    """Smallest reciprocal condition number accepted for an N×N matrix (N · eps)."""
    return n * _EPS


def _integer_value(value, name):
    """Return ``value`` as an int if it is an integer or an integer-valued real.

    Python and NumPy integers and integer-valued floats (``5.0``) are
    accepted; ``bool``, fractional, non-finite and non-numeric values raise
    ``ValueError`` instead of being truncated.
    """
    if isinstance(value, bool | np.bool_):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real) and np.isfinite(value) and float(value).is_integer():
        return int(value)
    raise ValueError(f"{name} must be an integer, got {value!r}")


def _real_array(name, value):
    """Return ``value`` as a float array, or raise ValueError unless it holds only real numbers.

    Complex input is refused before any cast, in every form NumPy would
    otherwise reduce to its real part (with at most a ``ComplexWarning``) or
    reject with an unrelated error: complex dtypes, Python ``complex`` and
    NumPy complex scalars, also inside object arrays and lists. Object-array
    items must be ``numbers.Real``; strings and other non-numeric values are
    refused as well. Finiteness and shape are left to the caller.
    """
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real number or an array of real numbers, got {value!r}") from None
    kind = arr.dtype.kind
    if kind == "c":
        raise ValueError(f"{name} is complex; only real values are supported")
    if kind == "O":
        for item in arr.flat:
            if isinstance(item, numbers.Complex) and not isinstance(item, numbers.Real):
                raise ValueError(f"{name} is complex; only real values are supported")
            if not isinstance(item, numbers.Real):
                raise ValueError(f"{name} must hold real numbers, got {item!r}")
    elif kind not in "biuf":
        raise ValueError(f"{name} must hold real numbers, got dtype {arr.dtype}")
    # Every complex form has been refused above, so this cast never drops an imaginary part.
    try:
        return np.array(arr, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must hold real numbers, got {value!r}") from None


def _normalize_tridiagonal(a, b, c, d):
    """Validate a tri-diagonal system and return compact float arrays.

    Parameters
    ----------
    a, c : array_like
        Lower and upper diagonals in the compact (N-1) or padded (N)
        convention described in the module docstring.
    b : array_like
        Main diagonal, length N ≥ 1.
    d : array_like
        Right-hand side, length N.

    Returns
    -------
    tuple of np.ndarray
        ``(lower, main, upper, rhs)`` as new 1-D float arrays with lengths
        ``(N-1, N, N-1, N)``. The inputs are not modified.

    Raises
    ------
    ValueError
        If any argument is complex, non-numeric or not one-dimensional,
        N < 1, ``d`` does not have length N, the off-diagonal lengths match
        neither convention, or any used coefficient is not finite.
    """
    arrays = [_real_array(f"TDMA argument {name}", x) for name, x in zip("abcd", (a, b, c, d), strict=True)]
    for name, arr in zip("abcd", arrays, strict=True):
        if arr.ndim != 1:
            raise ValueError(f"TDMA argument {name} must be one-dimensional, got shape {arr.shape}")
    lower, main, upper, rhs = arrays
    n = main.size
    if n < 1:
        raise ValueError("TDMA main diagonal b must contain at least one entry")
    if rhs.size != n:
        raise ValueError(f"TDMA right-hand side d has length {rhs.size}, expected len(b) = {n}")
    if lower.size == n - 1 and upper.size == n - 1:
        pass  # compact convention
    elif lower.size == n and upper.size == n:
        lower = lower[1:]  # padded: a[0] is outside the matrix
        upper = upper[:-1]  # padded: c[N-1] is outside the matrix
    else:
        raise ValueError(
            "TDMA off-diagonal lengths must both be N-1 (compact) or both be N (padded); "
            f"got len(a)={lower.size}, len(c)={upper.size} for N={n}"
        )
    for name, arr in (("a", lower), ("b", main), ("c", upper), ("d", rhs)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"TDMA argument {name} contains non-finite coefficients")
    return lower.copy(), main.copy(), upper.copy(), rhs.copy()


class _Equilibrated(NamedTuple):
    """A row-equilibrated system (see ``_equilibrate_rows``).

    ``rhs`` is ``R d · 2**-rhs_exponent`` with the row scaling ``R =
    diag(2**shift)``; ``rhs_top`` is the exponent that puts the largest entry
    of ``R d`` into [0.5, 1) (``_normalized_rhs``). ``original`` holds the
    unscaled ``(lower, main, upper, entry, rhs)``; ``rounded`` is True when a
    scaled coefficient lost digits (it is subnormal or flushed to zero), in
    which case the solution is refined (``_refine``).
    """

    lower: np.ndarray
    main: np.ndarray
    upper: np.ndarray
    rhs: np.ndarray
    value: float | None
    rhs_exponent: int
    rhs_top: int
    shift: np.ndarray
    original: tuple
    rounded: bool

    @property
    def rhs_normalized(self):
        """True when ``rhs`` already has its largest entry in [0.5, 1) (or is zero)."""
        return self.rhs_exponent == self.rhs_top


class _SolutionOverflow(np.linalg.LinAlgError):
    """A solve produced non-finite values; with an unnormalized right-hand side it is retried."""


def _scaled_rhs(rhs, shift, rhs_exponent):
    """Return ``rhs · 2**(shift - rhs_exponent)``.

    Entries below the subnormal range round to zero; entries beyond the
    overflow limit become ``inf``, which makes the solve overflow and be
    repeated with ``rhs_exponent = rhs_top`` (``_solve_scaled``).
    """
    with np.errstate(under="ignore", over="ignore"):
        return np.ldexp(rhs, shift - rhs_exponent)


def _equilibrate_rows(lower, main, upper, rhs, entry=None):
    """Scale every equation by a power of two so that its largest coefficient lies in [0.5, 1).

    The right-hand side is scaled with its row and then, as a whole, by
    ``2**-rhs_exponent``: a vector whose largest entry is below 0.5 is scaled
    up into [0.5, 1), which is exact; any other is left alone
    (``rhs_exponent = 0``; all zero stays zero). The scaled system has the
    solution ``x · 2**-rhs_exponent``. A coefficient or right-hand side entry
    more than the exponent range below the largest coefficient of its row is
    rounded at the subnormal level (module docstring); a right-hand side entry
    that the row scaling takes beyond the overflow limit becomes ``inf`` and
    makes the solve overflow. ``_normalized_rhs`` gives the same system with
    the right-hand side scaled into [0.5, 1), for a solve that overflowed.

    Parameters
    ----------
    lower, main, upper, rhs : np.ndarray
        Compact tri-diagonal system (lengths N-1, N, N-1, N).
    entry : tuple, optional
        ``(row, col, value)`` of one extra coefficient; it counts towards the
        size of its row and is scaled with it.

    Returns
    -------
    _Equilibrated
        Scaled ``lower``, ``main``, ``upper``, ``rhs``, ``value`` (None
        without ``entry``) and ``rhs_exponent``.

    Raises
    ------
    numpy.linalg.LinAlgError
        If an equation has no non-zero coefficient (the matrix is singular).
    """
    row_max = np.abs(main)
    row_max[1:] = np.maximum(row_max[1:], np.abs(lower))
    row_max[:-1] = np.maximum(row_max[:-1], np.abs(upper))
    if entry is not None:
        row_max[entry[0]] = max(row_max[entry[0]], abs(entry[2]))
    zero_rows = np.flatnonzero(row_max == 0.0)
    if zero_rows.size:
        raise np.linalg.LinAlgError(f"matrix is singular: row {int(zero_rows[0])} has no non-zero coefficient")
    shift = -np.frexp(row_max)[1].astype(np.int64)
    # Exponent of max_i |d_i| 2**shift_i, found from mantissas and exponents so that nothing overflows.
    mantissa, exponent = np.frexp(np.abs(rhs))
    total = np.where(mantissa > 0.0, exponent.astype(np.int64) + shift, np.int64(-(2**62)))
    top = int(np.argmax(total))
    # max_i |d_i| 2**shift_i lies in [2**(rhs_top - 1), 2**rhs_top).
    rhs_top = int(total[top]) if mantissa[top] > 0.0 else 0
    # Scale up into [0.5, 1) (exact); never down: an entry that overflows makes the
    # solve overflow, and _solve_scaled repeats it with the vector scaled into [0.5, 1).
    rhs_exponent = min(rhs_top, 0)
    with np.errstate(under="ignore"):
        value = None if entry is None else float(np.ldexp(float(entry[2]), int(shift[entry[0]])))
        scaled = (np.ldexp(lower, shift[1:]), np.ldexp(main, shift), np.ldexp(upper, shift[:-1]))
    # Scaling by a power of two is exact unless the result is subnormal (or flushed to zero).
    rounded = any(
        bool(np.any((orig != 0.0) & (np.abs(new) < _TINY)))
        for orig, new in zip((lower, main, upper), scaled, strict=True)
    )
    if entry is not None and entry[2] != 0.0 and abs(value) < _TINY:
        rounded = True
    return _Equilibrated(
        *scaled,
        _scaled_rhs(rhs, shift, rhs_exponent),
        value,
        rhs_exponent,
        rhs_top,
        shift,
        (lower, main, upper, entry, rhs),
        rounded,
    )


class _Residual(NamedTuple):
    """``eq.rhs - R A x`` row by row as ``normalized · 2**exponent`` (``_scaled_residual``)."""

    normalized: np.ndarray
    exponent: np.ndarray
    row_errors: np.ndarray  # |d - A x|_i / (|d| + |A| |x|)_i, inf where it cannot be formed

    @property
    def backward_error(self):
        """Componentwise backward error ``max_i row_errors_i`` (Oettli–Prager)."""
        return float(self.row_errors.max())


def _scaled_residual(eq, x):
    """Residual of the scaled system for the scaled solution ``x``, from the original coefficients.

    Each product ``2**shift_i · a_ij · x_j`` is formed from the mantissas and
    exponents of ``a_ij`` and ``x_j`` with one rounding, so a coefficient that
    the row scaling would have taken into the subnormal range enters with all
    its digits; so does ``2**(shift_i - rhs_exponent) · d_i``. Every row is then divided by ``2**E_i``, ``E_i`` the binary
    exponent of its largest term (right-hand side included), so that its
    terms are at most 1 and neither the residual nor ``|d| + |A| |x|``
    overflows, whatever the size of ``x``. The componentwise backward error
    ``max_i |d - A x|_i / (|d| + |A| |x|)_i`` (Oettli–Prager) is formed from
    these normalized rows; ``row_errors`` keeps it row by row.
    """
    lower, main, upper, entry, rhs = eq.original
    shift = eq.shift
    n = x.size
    missing = np.int64(-(2**62))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        mx, ex = np.frexp(x)
        ex = ex.astype(np.int64)

        def product(coef, m, e, sh):
            mc, ec = np.frexp(coef)
            return mc * m, ec.astype(np.int64) + e + sh

        parts = [
            (slice(None), *product(main, mx, ex, shift)),
            (slice(1, None), *product(lower, mx[:-1], ex[:-1], shift[1:])),
            (slice(None, -1), *product(upper, mx[1:], ex[1:], shift[:-1])),
        ]
        if entry is not None:
            row, col, value = entry
            m, e = product(np.float64(value), mx[col], ex[col], shift[row])
            parts.append((slice(row, row + 1), np.atleast_1d(m), np.atleast_1d(e)))
        # From the unscaled d as well: the row scaling may have flushed R d to zero.
        rhs_m, rhs_e = np.frexp(rhs)
        rhs_e = rhs_e.astype(np.int64) + shift - eq.rhs_exponent
        exponent = np.where(rhs_m != 0.0, rhs_e, missing)
        for where, m, e in parts:
            exponent[where] = np.maximum(exponent[where], np.where(m != 0.0, e, missing))
        exponent = np.where(exponent == missing, np.int64(0), exponent)
        normalized = np.ldexp(rhs_m, rhs_e - exponent)
        size = np.abs(normalized)
        for where, m, e in parts:
            t = np.ldexp(m, e - exponent[where])
            normalized[where] -= t
            size[where] += np.abs(t)
        ratio = np.divide(np.abs(normalized), size, out=np.zeros(n), where=size > 0.0)
    ratio = np.where(np.isfinite(normalized) & np.isfinite(ratio), ratio, np.inf)
    return _Residual(normalized, exponent, ratio)


def _correction(apply_inverse, residual):
    """Solve for the residual ``normalized · 2**exponent`` without letting it overflow.

    The residual is used as it is when it is finite; otherwise it is divided
    by the power of two that brings its largest entry below 2**1022 and the
    correction is multiplied back.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        r = np.ldexp(residual.normalized, residual.exponent)
        if np.all(np.isfinite(r)):
            return apply_inverse(r)
        m, e = np.frexp(residual.normalized)
        top = int(np.max(np.where(m != 0.0, e.astype(np.int64) + residual.exponent, np.int64(-(2**62)))))
        down = top - 1022
        return np.ldexp(apply_inverse(np.ldexp(residual.normalized, residual.exponent - down)), down)


def _refine(x, apply_inverse, eq):
    """One step of iterative refinement against the unrounded coefficients (``_scaled_residual``).

    ``apply_inverse(r)`` solves the scaled (rounded) system for ``r``. The
    refined solution is returned only if no equation is satisfied worse than
    before and one is satisfied better, judged row by row with the original
    coefficients. A row is worse if its componentwise backward error exceeds
    the larger of twice its value for ``x`` and ``_REFINE_ROW_TOLERANCE``
    (twice: a component in the subnormal range moves the error of its row by
    a unit of that range). A row is better if its error was above the
    tolerance and at least halves. A correction that has to undo a large error in
    one component can pass through a pivot row where it is the difference of
    large terms and spoil another component that was right; that row's error
    then rises to order one and ``x`` is kept. Rows whose exact solution lies
    below the subnormal range have an error of order one for every
    representable solution; they neither block nor force the step. When
    every row that was off stays as far off, the step only moves the error
    between components and ``x`` is kept.
    """
    residual = _scaled_residual(eq, x)
    with np.errstate(over="ignore", invalid="ignore"):
        refined = x + _correction(apply_inverse, residual)
    if not np.all(np.isfinite(refined)):
        return x
    before = residual.row_errors
    after = _scaled_residual(eq, refined).row_errors
    worse = after > np.maximum(2.0 * before, _REFINE_ROW_TOLERANCE)
    better = (before > _REFINE_ROW_TOLERANCE) & (after <= 0.5 * before)
    return refined if not np.any(worse) and np.any(better) else x


def _normalized_rhs(eq, rhs):
    """Return ``eq`` with the right-hand side ``rhs`` (unscaled) scaled into [0.5, 1)."""
    return eq._replace(rhs=_scaled_rhs(rhs, eq.shift, eq.rhs_top), rhs_exponent=eq.rhs_top)


def _solve_scaled(attempt, eq, rhs, what):
    """Run ``attempt(eq, final)`` and return its solution of the unscaled system.

    ``attempt`` returns the scaled solution and a function that applies the
    inverse of the scaled matrix, or raises ``_SolutionOverflow`` when its
    solve leaves the floating-point range. If the right-hand side was not yet
    normalized, the attempt is repeated once with it scaled into [0.5, 1)
    (``final=True``). When the row scaling rounded a coefficient, the
    solution is refined once (``_refine``).
    """
    try:
        x, apply_inverse = attempt(eq, eq.rhs_normalized)
    except _SolutionOverflow:
        if eq.rhs_normalized:
            raise
        eq = _normalized_rhs(eq, rhs)
        x, apply_inverse = attempt(eq, True)
    if eq.rounded:
        x = _refine(x, apply_inverse, eq)
    return _unscale_solution(x, eq, what)


def _unscale_solution(x, eq, what):
    """Return ``x · 2**rhs_exponent``, or raise LinAlgError if the solution overflows."""
    with np.errstate(over="ignore", under="ignore"):
        x = np.ldexp(x, eq.rhs_exponent)
    if not np.all(np.isfinite(x)):
        raise np.linalg.LinAlgError(f"{what}: the solution exceeds the floating-point range")
    return x


class _Factorization(NamedTuple):
    """An LU factorization with what the singularity test needs.

    ``solve(rhs, transpose=False)`` returns ``A⁻¹ rhs`` (or ``A⁻ᵀ rhs``); it
    is None when LAPACK met an exact zero pivot. ``anorm`` is ``‖A‖∞``.
    ``inverse_norm`` is the larger of the LAPACK estimate of ``‖A⁻¹‖∞`` and
    the pivot bound ``1 / min_k |u_kk|`` (module docstring); both are lower
    bounds on ``‖A⁻¹‖∞``. It is ``inf`` when the factorization failed.
    """

    solve: Callable[..., np.ndarray] | None
    anorm: float
    inverse_norm: float


def _inverse_norm_from(rcond_estimate, anorm, pivots):
    """Combine the LAPACK rcond estimate and the pivot bound into a lower bound on ``‖A⁻¹‖∞``."""
    smallest_pivot = float(np.abs(pivots).min())
    if not (rcond_estimate > 0.0 and smallest_pivot > 0.0):
        return np.inf
    return max(1.0 / (rcond_estimate * anorm), 1.0 / smallest_pivot)


def _dense_factor(matrix):
    """LU-factor a dense matrix with LAPACK ``dgetrf`` and bound ``‖A⁻¹‖∞`` from below (``dgecon``, pivots)."""
    anorm = float(np.abs(matrix).sum(axis=1).max())
    lu, piv, info = lapack.dgetrf(matrix)
    if info != 0 or not anorm > 0.0:
        return _Factorization(None, anorm, np.inf)
    rcond, info = lapack.dgecon(lu, anorm, norm="I")
    if info != 0:
        return _Factorization(None, anorm, np.inf)

    def solve(rhs, transpose=False):
        return lapack.dgetrs(lu, piv, rhs, trans=int(transpose))[0]

    return _Factorization(solve, anorm, _inverse_norm_from(float(rcond), anorm, np.diag(lu)))


def _tridiagonal_dense(lower, main, upper):
    """Assemble the compact tri-diagonal matrix as a dense N×N array."""
    return np.diag(main) + np.diag(lower, -1) + np.diag(upper, 1)


def _tridiagonal_factor(lower, main, upper):
    """LU-factor a compact tri-diagonal matrix and bound ``‖A⁻¹‖∞`` from below.

    Uses LAPACK ``dgttrf`` (partial pivoting, O(N)) and ``dgtcon``; the
    pivots are the diagonal ``d`` of the returned ``U``. SciPy's ``dgttrf``
    wrapper rejects N < 3 (its second super-diagonal workspace has length
    N-2), so 1×1 and 2×2 matrices go through ``dgetrf``/``dgecon``.
    """
    n = main.size
    if n < 3:
        return _dense_factor(_tridiagonal_dense(lower, main, upper))
    # ∞-norm: row i holds lower[i-1], main[i] and upper[i].
    anorm = float((np.abs(main) + np.r_[np.abs(upper), 0.0] + np.r_[0.0, np.abs(lower)]).max())
    dl, d, du, du2, ipiv, info = lapack.dgttrf(lower, main, upper)
    if info != 0 or not anorm > 0.0:
        return _Factorization(None, anorm, np.inf)
    rcond, info = lapack.dgtcon(dl, d, du, du2, ipiv, anorm, norm="I")
    if info != 0:
        return _Factorization(None, anorm, np.inf)

    def solve(rhs, transpose=False):
        return lapack.dgttrs(dl, d, du, du2, ipiv, rhs, trans="T" if transpose else "N")[0]

    return _Factorization(solve, anorm, _inverse_norm_from(float(rcond), anorm, d))


def _solver(solve, n):
    """Wrap a LAPACK solve as ``r -> A⁻¹ r`` returning a flat float array."""
    return lambda r: np.asarray(solve(r), dtype=float).reshape(n)


def _with_solution_bound(inverse_norm, x, rhs):
    """Raise a lower bound on ``‖A⁻¹‖∞`` with ``‖x‖∞ / ‖d‖∞`` for ``A x = d``, ``d ≠ 0``."""
    rhs_norm = float(np.abs(rhs).max())
    if rhs_norm > 0.0:
        return max(inverse_norm, float(np.abs(x).max()) / rhs_norm)
    return inverse_norm


def _checked_solve(factorization, rhs, what):
    """Apply a factorization, or raise LinAlgError if the matrix is singular to working precision."""
    n = rhs.size
    threshold = _singular_threshold(n)
    solve, anorm, inverse_norm = factorization
    if solve is None or not 1.0 / (anorm * inverse_norm) >= threshold:
        raise np.linalg.LinAlgError(f"{what} is singular to working precision")
    x = np.array(solve(rhs), dtype=float).reshape(n)
    if not np.all(np.isfinite(x)):
        raise _SolutionOverflow(f"{what} solve produced non-finite values")
    rcond = 1.0 / (anorm * _with_solution_bound(inverse_norm, x, rhs))
    if not rcond >= threshold:
        raise np.linalg.LinAlgError(
            f"{what} is singular to working precision "
            f"(reciprocal condition number ≤ {rcond:.3g} < N·eps = {threshold:.3g})"
        )
    return x


def _solve_compact(lower, main, upper, rhs):
    """Solve a validated compact tri-diagonal system with equilibrated, pivoted LU.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the matrix is singular to working precision.
    """
    what = "tri-diagonal matrix"
    eq = _equilibrate_rows(lower, main, upper, rhs)
    factorization = _tridiagonal_factor(eq.lower, eq.main, eq.upper)

    def attempt(eq, final):
        return _checked_solve(factorization, eq.rhs, what), _solver(factorization.solve, main.size)

    return _solve_scaled(attempt, eq, rhs, what)


def TDMA(a, b, c, d):
    """Solve a tri-diagonal linear system ``A x = d``.

    The rows are equilibrated by powers of two, the matrix is factored with
    LAPACK's partially pivoted tri-diagonal LU (``dgttrf``) and solved with
    ``dgttrs``, all O(N). For the diagonally dominant matrices of implicit
    heat-balance schemes the result equals the Thomas algorithm to rounding;
    unlike Thomas it stays accurate when a pivot is small or zero. A matrix
    that is singular to working precision (reciprocal ∞-norm condition number
    below ``N · eps`` by the bounds in the module docstring) raises instead of
    returning a meaningless solution.

    Reference: https://doi.org/10.1016/j.ijheatmasstransfer.2017.09.057
    [Appendix B - Eq.(B7)]

    Parameters
    ----------
    a : array_like
        Lower diagonal: length N-1 (compact, ``A[i+1, i] = a[i]``) or N
        (padded, ``A[i, i-1] = a[i]``, ``a[0]`` ignored).
    b : array_like
        Main diagonal, length N ≥ 1.
    c : array_like
        Upper diagonal: length N-1 (compact) or N (padded, ``c[N-1]``
        ignored), ``A[i, i+1] = c[i]``. Must use the same convention as ``a``.
    d : array_like
        Right-hand side, a 1-D array of length N. A column vector of shape
        (N, 1) is rejected (it was accepted before the inputs were validated).

    Returns
    -------
    np.ndarray
        Solution vector, shape (N,). The inputs are not modified.

    Raises
    ------
    ValueError
        If an argument is complex (also inside an object array), non-numeric
        or not one-dimensional, the lengths match neither convention, the
        conventions of ``a`` and ``c`` differ, ``d`` has the wrong length, or
        a coefficient is not finite.
    numpy.linalg.LinAlgError
        If the matrix is singular to working precision. The test rests on
        lower bounds of ``‖A⁻¹‖``; see the module docstring for the
        nearly singular, consistent systems it can still accept.
    """
    return _solve_compact(*_normalize_tridiagonal(a, b, c, d))


def _apply_with_entry(lower, main, upper, row, col, value, x):
    """Return ``(A + value · e_row e_colᵀ) x`` for a compact tri-diagonal ``A``."""
    y = main * x
    y[:-1] += upper * x[1:]
    y[1:] += lower * x[:-1]
    y[row] += value * x[col]
    return y


def _sherman_morrison(lower, main, upper, rhs, row, col, value):
    """Off-band update by Sherman–Morrison: the solution, or None when it cannot be trusted.

    See ``_sherman_morrison_solver``, which also returns the update as a solver.
    """
    result = _sherman_morrison_solver(lower, main, upper, rhs, row, col, value)
    return None if result is None else result[0]


def _sherman_morrison_solver(lower, main, upper, rhs, row, col, value):
    """Off-band update by Sherman–Morrison, or None when it cannot be trusted.

    Returns ``(x, apply_inverse)``; ``apply_inverse(r)`` applies ``A'⁻¹`` with
    the same ``z`` and ``δ`` (one more tri-diagonal solve).

    Works on an equilibrated system. With ``A y = d``, ``A z = e_row``,
    ``Aᵀ w = e_col`` and ``δ = 1 + value · z[col]``, the updated matrix
    ``A' = A + value · e_row e_colᵀ`` has ``A'⁻¹ = A⁻¹ - (value / δ) z wᵀ`` and
    ``x = y - (value · y[col] / δ) z``. Returns None, so that the caller
    falls back to dense LU, when any of these fails:

    - ``A`` passes the singularity test of the module docstring, with the
      extra lower bounds ``‖A⁻¹‖∞ ≥ ‖y‖∞/‖d‖∞``, ``‖z‖∞`` (column ``row`` of
      ``A⁻¹``) and ``‖w‖₁`` (row ``col`` of ``A⁻¹``);
    - ``A'`` passes it with ``‖A'⁻¹‖∞`` taken as the largest of
      ``‖A⁻¹‖∞ + |value| ‖z‖∞ ‖w‖₁ / |δ|`` (an upper bound if the estimate of
      ``‖A⁻¹‖∞`` were exact) and the lower bounds ``‖z‖∞ / |δ|``,
      ``‖w‖₁ / |δ|`` (``A'⁻¹ e_row = z / δ``, ``e_colᵀ A'⁻¹ = wᵀ / δ``) and
      ``‖x‖∞ / ‖d‖∞``. Rounding leaves ``δ`` near ``eps`` instead of 0 when
      ``A'`` is singular; these bounds then exceed ``1 / (N eps ‖A'‖∞)``;
    - ``x`` satisfies the updated equations to a normwise backward error of
      ``_RESIDUAL_TOL_FACTOR · N · eps``::

          ‖A' x - d‖∞ ≤ tol · (‖A'‖∞ ‖x‖∞ + ‖d‖∞)

    Raises ``_SolutionOverflow`` instead when ``y``, ``x`` or the residual
    leave the floating-point range, which with a large right-hand side can
    happen to a system that is solvable once ``d`` is scaled down.
    """
    n = main.size
    threshold = _singular_threshold(n)
    solve, anorm, inverse_norm = _tridiagonal_factor(lower, main, upper)
    if solve is None:
        return None
    unit_row = np.zeros(n)
    unit_row[row] = 1.0
    unit_col = np.zeros(n)
    unit_col[col] = 1.0
    y = np.asarray(solve(rhs), dtype=float).reshape(n)
    z = np.asarray(solve(unit_row), dtype=float).reshape(n)
    w = np.asarray(solve(unit_col, transpose=True), dtype=float).reshape(n)
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(w))):
        return None
    if not np.all(np.isfinite(y)):
        raise _SolutionOverflow("Sherman–Morrison solve produced non-finite values")
    z_norm = float(np.abs(z).max())
    w_norm = float(np.abs(w).sum())
    inverse_norm = max(_with_solution_bound(inverse_norm, y, rhs), z_norm, w_norm)
    if not 1.0 / (anorm * inverse_norm) >= threshold:
        return None
    denom = 1.0 + value * z[col]
    if not np.isfinite(denom) or denom == 0.0:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        x = y - (value * y[col] / denom) * z
    if not np.all(np.isfinite(x)):
        raise _SolutionOverflow("Sherman–Morrison update produced non-finite values")
    updated_inverse_norm = max(
        inverse_norm + abs(value) * z_norm * w_norm / abs(denom),
        z_norm / abs(denom),
        w_norm / abs(denom),
    )
    updated_inverse_norm = _with_solution_bound(updated_inverse_norm, x, rhs)
    row_sums = np.abs(main)
    row_sums[:-1] += np.abs(upper)
    row_sums[1:] += np.abs(lower)
    row_sums[row] += abs(value)
    updated_anorm = float(row_sums.max())
    if not 1.0 / (updated_anorm * updated_inverse_norm) >= threshold:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        # On x/8 and d/8 (exact up to subnormal rounding, irrelevant to a normwise test):
        # the rows hold at most four coefficients of size ≤ 1, so nothing overflows
        # even when x is near the overflow limit.
        x8, rhs8 = x * 0.125, rhs * 0.125
        residual = np.abs(_apply_with_entry(lower, main, upper, row, col, value, x8) - rhs8).max()
        scale = updated_anorm * np.abs(x8).max() + np.abs(rhs8).max()
    if not (np.isfinite(residual) and np.isfinite(scale)):
        raise _SolutionOverflow("Sherman–Morrison residual left the floating-point range")
    if residual > _RESIDUAL_TOL_FACTOR * threshold * scale:
        return None

    def apply_inverse(r):
        v = np.asarray(solve(r), dtype=float).reshape(n)
        return v - (value * v[col] / denom) * z

    return x, apply_inverse


def solve_tridiagonal_with_entry(a, b, c, d, row, col, value):
    """Solve ``(A + value · e_row e_colᵀ) x = d`` for tri-diagonal ``A``.

    The extra coefficient may lie anywhere in the matrix. Inside the band it is
    folded into the diagonals and the system is solved by ``TDMA``. Outside
    the band the rows are equilibrated and the Sherman–Morrison identity is
    used (three tri-diagonal solves for ``y``, ``z`` and ``w``, O(N), and a
    fourth for the refinement step when equilibration rounded a coefficient,
    see the module docstring) when the
    tri-diagonal part and the updated matrix both pass the singularity test
    of the module docstring and the result satisfies the updated equations to
    a backward error of order ``N · eps`` (see ``_sherman_morrison``).
    Otherwise — e.g. a singular tri-diagonal part whose update is well
    conditioned — the updated matrix is assembled densely and solved with
    LAPACK ``dgetrf``/``dgetrs`` under the same singularity test. That
    fallback costs O(N²) memory and O(N³) time; a cyclic permutation matrix
    (``b = 0``, ``a = 1``, extra coefficient 1 at ``(0, N-1)``) always takes
    it. The closed-loop matrices of ``StratifiedTankTDMA`` are diagonally
    dominant and stay on the O(N) path.

    Parameters
    ----------
    a, b, c, d : array_like
        Tri-diagonal system in either convention accepted by ``TDMA``.
    row, col : int
        0-based position of the extra coefficient, ``0 <= row, col < N``.
        Integer-valued floats are accepted; fractional values are not.
    value : float
        Finite real value added to ``A[row, col]``.

    Returns
    -------
    np.ndarray
        Solution vector, shape (N,). The inputs are not modified.

    Raises
    ------
    ValueError
        As ``TDMA``, or if ``row``/``col`` are not integers in range or
        ``value`` is complex or not finite.
    numpy.linalg.LinAlgError
        If the updated matrix is singular to working precision (with the
        limitation stated in the module docstring).
    """
    lower, main, upper, rhs = _normalize_tridiagonal(a, b, c, d)
    n = main.size
    row, col = _integer_value(row, "row"), _integer_value(col, "col")
    if not (0 <= row < n and 0 <= col < n):
        raise ValueError(f"extra coefficient position ({row}, {col}) lies outside a {n}x{n} matrix")
    value = _real_array("extra coefficient value", value)
    if value.ndim != 0:
        raise ValueError(f"extra coefficient value must be a scalar, got shape {value.shape}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("extra coefficient value must be finite")
    if row == col:
        main[row] += value
        return _solve_compact(lower, main, upper, rhs)
    if col == row - 1:
        lower[col] += value
        return _solve_compact(lower, main, upper, rhs)
    if col == row + 1:
        upper[row] += value
        return _solve_compact(lower, main, upper, rhs)
    what = "tri-diagonal matrix with the extra coefficient"
    eq = _equilibrate_rows(lower, main, upper, rhs, (row, col, value))
    dense = []  # the dense factorization, built at most once

    def attempt(eq, final):
        try:
            result = _sherman_morrison_solver(eq.lower, eq.main, eq.upper, eq.rhs, row, col, eq.value)
        except _SolutionOverflow:
            if not final:
                raise  # retried with the right-hand side scaled into [0.5, 1)
            result = None  # overflow with a normalized right-hand side: the update is unreliable
        if result is not None:
            return result
        if not dense:
            matrix = _tridiagonal_dense(eq.lower, eq.main, eq.upper)
            matrix[row, col] += eq.value
            dense.append(_dense_factor(matrix))
        return _checked_solve(dense[0], eq.rhs, what), _solver(dense[0].solve, n)

    return _solve_scaled(attempt, eq, rhs, what)


def _add_loop_advection_terms(a, b, c, d, in_idx, out_idx, G_loop, Q_loop):
    """Add the implicit terms of a closed external loop to padded-N coefficients.

    Water leaves the tank at node ``out_idx`` at that node's new temperature
    ``T_out``, gains ``Q_loop`` in the loop, and returns at node ``in_idx`` at
    ``T_out + Q_loop / G_loop`` evaluated at the same (new) time level. Inside
    the tank the stream moves one node at a time from ``in_idx`` to
    ``out_idx``. Summed over all rows, the added terms contribute exactly
    ``Q_loop``: the loop neither creates nor destroys energy.

    Indices are 0-based (node 1 -> idx 0). ``in_idx > out_idx`` means upward
    flow (bottom→top), otherwise downward (top→bottom).

    Parameters
    ----------
    a, b, c, d : np.ndarray
        Padded-N coefficient arrays (see ``TDMA``), modified in place.
    in_idx, out_idx : int
        Distinct 0-based return and draw-off nodes, within ``range(len(b))``.
    G_loop : float
        Loop heat-capacity flow rate ρ c V̇ [W/K], > 0.
    Q_loop : float
        Heat added to the loop stream outside the tank [W].

    Returns
    -------
    float
        Coefficient of ``T_out`` in row ``in_idx`` that is not stored in the
        arrays. It is ``-G_loop`` when the nodes are not adjacent (pass it to
        ``solve_tridiagonal_with_entry`` at ``(in_idx, out_idx)``) and ``0.0``
        when they are adjacent, because then it is folded into ``a`` or ``c``.

    Raises
    ------
    ValueError
        If ``G_loop`` is not positive or the node indices are equal or out of
        range.
    """
    n = len(b)
    if not G_loop > 0.0:
        raise ValueError(f"loop heat-capacity flow G_loop must be positive, got {G_loop}")
    if in_idx == out_idx or not (0 <= in_idx < n and 0 <= out_idx < n):
        raise ValueError(f"loop nodes must be distinct indices in range({n}); got in={in_idx}, out={out_idx}")

    # Return node: inflow G·(T_out + Q/G); outflow to the next node at its own T.
    b[in_idx] += G_loop
    d[in_idx] += Q_loop

    if in_idx > out_idx:
        # Upward: each node from out_idx to in_idx-1 receives the stream from below.
        for k in range(out_idx, in_idx):
            b[k] += G_loop
            c[k] -= G_loop
    else:
        # Downward: each node from in_idx+1 to out_idx receives the stream from above.
        for k in range(in_idx + 1, out_idx + 1):
            a[k] -= G_loop
            b[k] += G_loop

    # Return-row coupling to the outlet temperature (same time level).
    if out_idx == in_idx - 1:
        a[in_idx] -= G_loop
        return 0.0
    if out_idx == in_idx + 1:
        c[in_idx] -= G_loop
        return 0.0
    return -G_loop
