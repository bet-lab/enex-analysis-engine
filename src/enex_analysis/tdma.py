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

Singularity test. Each equation is first divided by the power of two nearest
above its largest coefficient (row equilibration). This does not change the
solution and makes the test independent of the units of each equation:
``1e-310 · I x = 1e-310 · 1`` solves to ``x = 1``. The scaling is exact unless
a row spans more than the floating-point exponent range, so that a scaled
coefficient or right-hand side would fall into the subnormal range (losing
digits) or the right-hand side would overflow. Such a system is still tested
on the equilibrated matrix, but its solution is computed from the unscaled
equations with a second factorization, so no digit of ``x`` is lost and a
finite solution is not turned into an overflow.
The equilibrated matrix ``A`` is treated as singular when LAPACK meets an exact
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
"""

import numbers
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from scipy.linalg import lapack

__all__ = ["TDMA", "solve_tridiagonal_with_entry"]

_EPS = float(np.finfo(float).eps)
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
    """A row-equilibrated system (see ``_equilibrate_rows``)."""

    lower: np.ndarray
    main: np.ndarray
    upper: np.ndarray
    rhs: np.ndarray
    value: float | None
    exact: bool
    rhs_norm: tuple[float, int]
    shift: np.ndarray


def _equilibrate_rows(lower, main, upper, rhs, entry=None):
    """Scale every equation by a power of two so that its largest coefficient lies in [0.5, 1).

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
        The scaled ``lower``, ``main``, ``upper``, ``rhs`` and ``value``
        (None without ``entry``); ``exact``, True when every scaled number
        scales back to its original (no subnormal rounding, no overflow), so
        that the scaled system can be solved in place of the original; and
        ``rhs_norm = (m, e)`` with ``‖R d‖∞ = m · 2**e`` computed without
        rounding, for the solution bound ``‖x‖∞ / ‖R d‖∞``; ``shift``, the
        power of two applied to each row (``R = diag(2**shift)``).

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
    shift = -np.frexp(row_max)[1]
    parts = [(lower, shift[1:]), (main, shift), (upper, shift[:-1]), (rhs, shift)]
    if entry is not None:
        parts.append((np.array([float(entry[2])]), shift[entry[0] : entry[0] + 1]))
    with np.errstate(over="ignore", under="ignore"):
        scaled = [np.ldexp(values, k) for values, k in parts]
        exact = all(np.array_equal(np.ldexp(s, -k), values) for s, (values, k) in zip(scaled, parts, strict=True))
    # ‖R d‖∞ as mantissa and exponent: max_i |m_i| 2**(e_i + shift_i), free of under- and overflow.
    mantissa, exponent = np.frexp(np.abs(rhs))
    total = np.where(mantissa > 0.0, exponent.astype(np.int64) + shift, np.int64(-(2**62)))
    top = int(np.argmax(total))
    tied = total == total[top]
    rhs_norm = (float(mantissa[tied].max()), int(total[top]))
    value = None if entry is None else float(scaled[4][0])
    return _Equilibrated(scaled[0], scaled[1], scaled[2], scaled[3], value, exact, rhs_norm, shift)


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


def _with_solution_bound(inverse_norm, x, rhs_norm):
    """Raise a lower bound on ``‖A⁻¹‖∞`` with ``‖x‖∞ / ‖d‖∞`` for ``A x = d``, ``d ≠ 0``.

    ``rhs_norm`` is ``(m, e)`` with ``‖d‖∞ = m · 2**e`` (``m = 0`` for d = 0),
    so that the ratio is formed without under- or overflow; a ratio beyond
    the float range becomes ``inf``.
    """
    mantissa, exponent = rhs_norm
    if mantissa > 0.0:
        x_mantissa, x_exponent = np.frexp(float(np.abs(x).max()))
        with np.errstate(over="ignore"):
            ratio = float(np.ldexp(x_mantissa / mantissa, int(x_exponent) - exponent))
        return max(inverse_norm, ratio)
    return inverse_norm


def _checked_solve(factorization, rhs_norm, what, solve, rhs):
    """Solve with ``solve(rhs)`` after the singularity test of ``factorization``.

    ``factorization`` is the factored equilibrated matrix and ``rhs_norm`` the
    norm of its right-hand side (``_Equilibrated.rhs_norm``). ``solve`` and
    ``rhs`` give the system actually solved: the equilibrated one or, when
    equilibration was not exact, the unscaled one; both have the same solution.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the matrix is singular to working precision or the solution is not
        finite.
    """
    n = rhs.size
    threshold = _singular_threshold(n)
    _, anorm, inverse_norm = factorization
    if factorization.solve is None or solve is None or not 1.0 / (anorm * inverse_norm) >= threshold:
        raise np.linalg.LinAlgError(f"{what} is singular to working precision")
    with np.errstate(over="ignore", invalid="ignore"):
        x = np.array(solve(rhs), dtype=float).reshape(n)
    if not np.all(np.isfinite(x)):
        raise np.linalg.LinAlgError(f"{what} solve produced non-finite values")
    rcond = 1.0 / (anorm * _with_solution_bound(inverse_norm, x, rhs_norm))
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
    eq = _equilibrate_rows(lower, main, upper, rhs)
    factorization = _tridiagonal_factor(eq.lower, eq.main, eq.upper)
    if eq.exact:
        return _checked_solve(factorization, eq.rhs_norm, "tri-diagonal matrix", factorization.solve, eq.rhs)
    unscaled = _tridiagonal_factor(lower, main, upper)
    return _checked_solve(factorization, eq.rhs_norm, "tri-diagonal matrix", unscaled.solve, rhs)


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


def _sherman_morrison(eq, row, col, original=None):
    """Off-band update by Sherman–Morrison, or None when it cannot be trusted.

    ``eq`` is the equilibrated system (``_equilibrate_rows`` with the entry);
    every test below runs on it. With ``A y = d``, ``A z = e_row``,
    ``Aᵀ w = e_col`` and ``δ = 1 + value · z[col]``, the updated matrix
    ``A' = A + value · e_row e_colᵀ`` has ``A'⁻¹ = A⁻¹ - (value / δ) z wᵀ`` and
    ``x = y - (value · y[col] / δ) z``. ``y`` and ``x`` are the same vectors
    for the scaled and the unscaled system; when the scaling was not exact,
    ``original = (lower, main, upper, rhs, value)`` is given and they are
    computed from the unscaled one. Returns None, so that the caller falls
    back to dense LU, when any of these fails:

    - ``A`` passes the singularity test of the module docstring, with the
      extra lower bounds ``‖A⁻¹‖∞ ≥ ‖y‖∞/‖d‖∞``, ``‖z‖∞`` (column ``row`` of
      ``A⁻¹``) and ``‖w‖₁`` (row ``col`` of ``A⁻¹``);
    - ``A'`` passes it with ``‖A'⁻¹‖∞`` taken as the largest of
      ``‖A⁻¹‖∞ + |value| ‖z‖∞ ‖w‖₁ / |δ|`` (an upper bound if the estimate of
      ``‖A⁻¹‖∞`` were exact) and the lower bounds ``‖z‖∞ / |δ|``,
      ``‖w‖₁ / |δ|`` (``A'⁻¹ e_row = z / δ``, ``e_colᵀ A'⁻¹ = wᵀ / δ``) and
      ``‖x‖∞ / ‖d‖∞``. Rounding leaves ``δ`` near ``eps`` instead of 0 when
      ``A'`` is singular; these bounds then exceed ``1 / (N eps ‖A'‖∞)``;
    - ``x`` satisfies the equilibrated equations to a normwise backward error
      of ``_RESIDUAL_TOL_FACTOR · N · eps``::

          ‖R (A' x - d)‖∞ ≤ tol · (‖R A'‖∞ ‖x‖∞ + ‖R d‖∞)
    """
    lower, main, upper, value = eq.lower, eq.main, eq.upper, eq.value
    n = main.size
    threshold = _singular_threshold(n)
    solve, anorm, inverse_norm = _tridiagonal_factor(lower, main, upper)
    if solve is None:
        return None
    unit_row = np.zeros(n)
    unit_row[row] = 1.0
    unit_col = np.zeros(n)
    unit_col[col] = 1.0
    z = np.asarray(solve(unit_row), dtype=float).reshape(n)
    w = np.asarray(solve(unit_col, transpose=True), dtype=float).reshape(n)
    # The system x is computed from: the equilibrated one, or the unscaled one.
    if original is None:
        x_lower, x_main, x_upper, x_rhs, x_value = lower, main, upper, eq.rhs, value
        x_solve, x_z = solve, z
    else:
        x_lower, x_main, x_upper, x_rhs, x_value = original
        x_solve = _tridiagonal_factor(x_lower, x_main, x_upper).solve
        if x_solve is None:
            return None
        x_z = np.asarray(x_solve(unit_row), dtype=float).reshape(n)
    with np.errstate(over="ignore", invalid="ignore"):
        y = np.asarray(x_solve(x_rhs), dtype=float).reshape(n)
    if not all(np.all(np.isfinite(v)) for v in (y, z, w, x_z)):
        return None
    z_norm = float(np.abs(z).max())
    w_norm = float(np.abs(w).sum())
    inverse_norm = max(_with_solution_bound(inverse_norm, y, eq.rhs_norm), z_norm, w_norm)
    if not 1.0 / (anorm * inverse_norm) >= threshold:
        return None
    denom = 1.0 + value * z[col]
    x_denom = 1.0 + x_value * x_z[col]
    if not (np.isfinite(denom) and np.isfinite(x_denom)) or denom == 0.0 or x_denom == 0.0:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        x = y - (x_value * y[col] / x_denom) * x_z
    if not np.all(np.isfinite(x)):
        return None
    updated_inverse_norm = max(
        inverse_norm + abs(value) * z_norm * w_norm / abs(denom),
        z_norm / abs(denom),
        w_norm / abs(denom),
    )
    updated_inverse_norm = _with_solution_bound(updated_inverse_norm, x, eq.rhs_norm)
    row_sums = np.abs(main)
    row_sums[:-1] += np.abs(upper)
    row_sums[1:] += np.abs(lower)
    row_sums[row] += abs(value)
    updated_anorm = float(row_sums.max())
    if not 1.0 / (updated_anorm * updated_inverse_norm) >= threshold:
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        residual = _apply_with_entry(x_lower, x_main, x_upper, row, col, x_value, x) - x_rhs
        if original is not None:
            residual = np.ldexp(residual, eq.shift)
        scale = updated_anorm * np.abs(x).max() + float(np.ldexp(eq.rhs_norm[0], eq.rhs_norm[1]))
    if not np.abs(residual).max() <= _RESIDUAL_TOL_FACTOR * threshold * scale:
        return None
    return x


def solve_tridiagonal_with_entry(a, b, c, d, row, col, value):
    """Solve ``(A + value · e_row e_colᵀ) x = d`` for tri-diagonal ``A``.

    The extra coefficient may lie anywhere in the matrix. Inside the band it is
    folded into the diagonals and the system is solved by ``TDMA``. Outside
    the band the rows are equilibrated and the Sherman–Morrison identity is
    used (three tri-diagonal solves for ``y``, ``z`` and ``w``, O(N)) when the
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
    eq = _equilibrate_rows(lower, main, upper, rhs, (row, col, value))
    original = None if eq.exact else (lower, main, upper, rhs, value)
    x = _sherman_morrison(eq, row, col, original)
    if x is not None:
        return x
    matrix = _tridiagonal_dense(eq.lower, eq.main, eq.upper)
    matrix[row, col] += eq.value
    factorization = _dense_factor(matrix)
    what = "tri-diagonal matrix with the extra coefficient"
    if eq.exact:
        return _checked_solve(factorization, eq.rhs_norm, what, factorization.solve, eq.rhs)
    unscaled = _tridiagonal_dense(lower, main, upper)
    unscaled[row, col] += value
    return _checked_solve(factorization, eq.rhs_norm, what, _dense_factor(unscaled).solve, rhs)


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
