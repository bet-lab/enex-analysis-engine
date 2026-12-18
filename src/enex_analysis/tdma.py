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

Singularity test. A matrix is treated as singular when LAPACK meets an exact
zero pivot or when its estimated reciprocal condition number in the 1-norm,
``rcond = 1 / (‖A‖₁ ‖A⁻¹‖₁)``, is below ``N · eps`` (``eps`` = 2.2e-16 for
float64). Partially pivoted LU has a backward error of order ``N · eps``, so
the relative forward error of the computed solution is bounded by roughly
``N · eps / rcond``; below the threshold that bound exceeds one and no digit
of the solution is guaranteed. LAPACK's expert drivers (``xGESVX``,
``xGTSVX``) flag the same condition with ``eps`` alone.
"""

import numbers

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


def _real_vector(name, value):
    """Return ``value`` as a float array, refusing complex input."""
    arr = np.asarray(value)
    if np.iscomplexobj(arr):
        raise ValueError(f"TDMA argument {name} is complex; only real coefficients are supported")
    return np.asarray(arr, dtype=float)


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
        If any argument is complex or not one-dimensional, N < 1, ``d`` does
        not have length N, the off-diagonal lengths match neither convention,
        or any used coefficient is not finite.
    """
    arrays = [_real_vector(name, x) for name, x in zip("abcd", (a, b, c, d), strict=True)]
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


def _tridiagonal_dense(lower, main, upper):
    """Assemble the compact tri-diagonal matrix as a dense N×N array."""
    return np.diag(main) + np.diag(lower, -1) + np.diag(upper, 1)


def _dense_factor(matrix):
    """LU-factor a dense matrix with LAPACK ``dgetrf`` and estimate its 1-norm rcond.

    Returns
    -------
    tuple
        ``(solve, rcond, anorm)``. ``solve(rhs, transpose=False)`` returns
        ``A⁻¹ rhs`` (or ``A⁻ᵀ rhs``); it is None when ``dgetrf`` met an exact
        zero pivot, and ``rcond`` is then 0. ``anorm`` is ``‖A‖₁``.
    """
    anorm = float(np.abs(matrix).sum(axis=0).max())
    lu, piv, info = lapack.dgetrf(matrix)
    if info != 0 or not anorm > 0.0:
        return None, 0.0, anorm
    rcond, info = lapack.dgecon(lu, anorm)
    if info != 0:
        return None, 0.0, anorm
    return (lambda rhs, transpose=False: lapack.dgetrs(lu, piv, rhs, trans=int(transpose))[0]), float(rcond), anorm


def _tridiagonal_factor(lower, main, upper):
    """LU-factor a compact tri-diagonal matrix and estimate its 1-norm rcond.

    Uses LAPACK ``dgttrf`` (partial pivoting, O(N)) and ``dgtcon``. SciPy's
    ``dgttrf`` wrapper rejects N < 3 (its second super-diagonal workspace has
    length N-2), so 1×1 and 2×2 matrices go through ``dgetrf``/``dgecon``.

    Returns
    -------
    tuple
        ``(solve, rcond, anorm)`` as ``_dense_factor``.
    """
    n = main.size
    if n < 3:
        return _dense_factor(_tridiagonal_dense(lower, main, upper))
    # 1-norm: column j holds upper[j-1], main[j] and lower[j].
    anorm = float((np.abs(main) + np.r_[0.0, np.abs(upper)] + np.r_[np.abs(lower), 0.0]).max())
    dl, d, du, du2, ipiv, info = lapack.dgttrf(lower, main, upper)
    if info != 0 or not anorm > 0.0:
        return None, 0.0, anorm
    rcond, info = lapack.dgtcon(dl, d, du, du2, ipiv, anorm)
    if info != 0:
        return None, 0.0, anorm
    return (
        (lambda rhs, transpose=False: lapack.dgttrs(dl, d, du, du2, ipiv, rhs, trans="T" if transpose else "N")[0]),
        float(rcond),
        anorm,
    )


def _checked_solve(solve, rcond, rhs, what):
    """Apply a factorization, or raise LinAlgError if it is singular to working precision."""
    n = rhs.size
    threshold = _singular_threshold(n)
    if solve is None or not rcond >= threshold:
        raise np.linalg.LinAlgError(
            f"{what} is singular to working precision (reciprocal condition number {rcond:.3g} < N·eps = {threshold:.3g})"
        )
    x = np.array(solve(rhs), dtype=float).reshape(n)
    if not np.all(np.isfinite(x)):
        raise np.linalg.LinAlgError(f"{what} solve produced non-finite values")
    return x


def _solve_compact(lower, main, upper, rhs):
    """Solve a validated compact tri-diagonal system with pivoted LU.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the matrix is singular to working precision.
    """
    solve, rcond, _ = _tridiagonal_factor(lower, main, upper)
    return _checked_solve(solve, rcond, rhs, "tri-diagonal matrix")


def TDMA(a, b, c, d):
    """Solve a tri-diagonal linear system ``A x = d``.

    The matrix is factored with LAPACK's partially pivoted tri-diagonal LU
    (``dgttrf``) and solved with ``dgttrs``, both O(N). For the diagonally
    dominant matrices of implicit heat-balance schemes the result equals the
    Thomas algorithm to rounding; unlike Thomas it stays accurate when a
    pivot is small or zero. A matrix that is singular to working precision
    (estimated 1-norm reciprocal condition number below ``N · eps``, see the
    module docstring) raises instead of returning a meaningless solution.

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
        If an argument is complex or not one-dimensional, the lengths match
        neither convention, the conventions of ``a`` and ``c`` differ, ``d``
        has the wrong length, or a coefficient is not finite.
    numpy.linalg.LinAlgError
        If the matrix is singular to working precision.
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
    """Off-band update by Sherman–Morrison, or None when it cannot be trusted.

    Returns None if the tri-diagonal part is singular to working precision,
    the updated matrix ``A' = A + value · e_row e_colᵀ`` may be (see below),
    or the result does not satisfy the updated equations to a normwise
    backward error of ``_RESIDUAL_TOL_FACTOR · N · eps``::

        ‖A' x - d‖∞ ≤ tol · (‖A'‖∞ ‖x‖∞ + ‖d‖∞)

    With ``A z = e_row``, ``Aᵀ w = e_col`` and ``δ = 1 + value · z[col]``,
    ``A'⁻¹ = A⁻¹ - (value / δ) z wᵀ``, so

        ‖A'⁻¹‖₁ ≤ ‖A⁻¹‖₁ + |value| ‖z‖₁ ‖w‖∞ / |δ|.

    The reciprocal condition number of ``A'`` implied by this bound must
    reach ``N · eps``. The residual test alone cannot catch a singular
    ``A'``: rounding leaves ``δ`` at about ``eps`` instead of 0, ``x`` grows
    to about ``1/eps`` and the residual stays small relative to ``‖x‖``.
    """
    n = main.size
    threshold = _singular_threshold(n)
    solve, rcond, anorm = _tridiagonal_factor(lower, main, upper)
    if solve is None or not rcond >= threshold:
        return None
    unit_row = np.zeros(n)
    unit_row[row] = 1.0
    unit_col = np.zeros(n)
    unit_col[col] = 1.0
    y = np.asarray(solve(rhs), dtype=float).reshape(n)
    z = np.asarray(solve(unit_row), dtype=float).reshape(n)
    w = np.asarray(solve(unit_col, transpose=True), dtype=float).reshape(n)
    denom = 1.0 + value * z[col]
    if not np.isfinite(denom) or denom == 0.0:
        return None
    inverse_norm = 1.0 / (rcond * anorm) + abs(value) * np.abs(z).sum() * np.abs(w).max() / abs(denom)
    col_sums = np.abs(main)
    col_sums[1:] += np.abs(upper)
    col_sums[:-1] += np.abs(lower)
    col_sums[col] += abs(value)
    if not 1.0 / (col_sums.max() * inverse_norm) >= threshold:
        return None
    x = y - (value * y[col] / denom) * z
    if not np.all(np.isfinite(x)):
        return None
    row_sums = np.abs(main)
    row_sums[:-1] += np.abs(upper)
    row_sums[1:] += np.abs(lower)
    row_sums[row] += abs(value)
    residual = _apply_with_entry(lower, main, upper, row, col, value, x) - rhs
    scale = row_sums.max() * np.abs(x).max() + np.abs(rhs).max()
    if np.abs(residual).max() > _RESIDUAL_TOL_FACTOR * threshold * scale:
        return None
    return x


def solve_tridiagonal_with_entry(a, b, c, d, row, col, value):
    """Solve ``(A + value · e_row e_colᵀ) x = d`` for tri-diagonal ``A``.

    The extra coefficient may lie anywhere in the matrix. Inside the band it is
    folded into the diagonals and the system is solved by ``TDMA``. Outside
    the band the Sherman–Morrison identity is used (two tri-diagonal solves,
    O(N)) when the tri-diagonal part is well conditioned, a bound on the
    condition number of the updated matrix passes the ``N · eps`` test and
    the result satisfies the updated equations to a backward error of order ``N · eps``. Otherwise — e.g. a
    nearly singular tri-diagonal part whose update is well conditioned — the
    updated matrix is assembled densely and solved with LAPACK ``dgetrf`` /
    ``dgetrs`` after the ``N · eps`` reciprocal-condition test of ``TDMA``.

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
        If the updated matrix is singular to working precision.
    """
    lower, main, upper, rhs = _normalize_tridiagonal(a, b, c, d)
    n = main.size
    row, col = _integer_value(row, "row"), _integer_value(col, "col")
    if not (0 <= row < n and 0 <= col < n):
        raise ValueError(f"extra coefficient position ({row}, {col}) lies outside a {n}x{n} matrix")
    if np.iscomplexobj(value):
        raise ValueError("extra coefficient value is complex; only real coefficients are supported")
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
    x = _sherman_morrison(lower, main, upper, rhs, row, col, value)
    if x is not None:
        return x
    matrix = _tridiagonal_dense(lower, main, upper)
    matrix[row, col] += value
    solve, rcond, _ = _dense_factor(matrix)
    return _checked_solve(solve, rcond, rhs, "tri-diagonal matrix with the extra coefficient")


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
