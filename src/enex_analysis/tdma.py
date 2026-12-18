"""Tri-diagonal solvers and the stratified-tank loop coefficient helper.

Provides:

- ``TDMA``: solve a tri-diagonal system with the Thomas algorithm (O(N)) when
  the matrix is diagonally dominant, and with a partially pivoted banded LU
  otherwise.
- ``solve_tridiagonal_with_entry``: solve a tri-diagonal system plus one
  extra coefficient anywhere in the matrix (Sherman–Morrison update).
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
"""

import numpy as np
from scipy.linalg import solve_banded

__all__ = ["TDMA", "solve_tridiagonal_with_entry"]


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
        If any argument is not one-dimensional, N < 1, ``d`` does not have
        length N, the off-diagonal lengths match neither convention, or any
        used coefficient is not finite.
    """
    arrays = [np.asarray(x, dtype=float) for x in (a, b, c, d)]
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


def _thomas(lower, main, upper, rhs):
    """Solve a compact tri-diagonal system; return None on a vanishing pivot.

    Parameters
    ----------
    lower, main, upper, rhs : np.ndarray
        Validated compact arrays of lengths N-1, N, N-1, N. Not modified.

    Returns
    -------
    np.ndarray or None
        The solution, or None when an elimination pivot is zero, non-finite or
        smaller than 1e-14 times the magnitude of the terms that formed it. The
        Thomas algorithm does not pivot, so such systems are handed to a
        pivoted solver instead.
    """
    n = main.size
    c_star = np.empty(max(n - 1, 0))
    d_star = np.empty(n)
    pivot = main[0]
    if not np.isfinite(pivot) or pivot == 0.0:
        return None
    if n > 1:
        c_star[0] = upper[0] / pivot
    d_star[0] = rhs[0] / pivot
    for i in range(1, n):
        correction = lower[i - 1] * c_star[i - 1]
        pivot = main[i] - correction
        if not np.isfinite(pivot) or pivot == 0.0 or abs(pivot) <= 1e-14 * max(abs(main[i]), abs(correction)):
            return None
        if i < n - 1:
            c_star[i] = upper[i] / pivot
        d_star[i] = (rhs[i] - lower[i - 1] * d_star[i - 1]) / pivot
    x = d_star
    for i in range(n - 2, -1, -1):
        x[i] -= c_star[i] * x[i + 1]
    return x


def _is_diagonally_dominant(lower, main, upper):
    """Return True if the compact matrix is weakly diagonally dominant by rows or columns.

    Thomas elimination without pivoting is backward stable for such matrices;
    for any other matrix a small non-zero pivot can destroy the solution.
    """
    off_lower = np.abs(np.r_[0.0, lower])  # A[i, i-1]
    off_upper = np.abs(np.r_[upper, 0.0])  # A[i, i+1]
    diag = np.abs(main)
    rows = np.all(diag >= off_lower + off_upper)
    # Column j holds A[j-1, j] = upper[j-1] and A[j+1, j] = lower[j].
    cols = np.all(diag >= np.r_[0.0, np.abs(upper)] + np.r_[np.abs(lower), 0.0])
    return bool(rows or cols)


def _solve_compact(lower, main, upper, rhs):
    """Solve a validated compact system.

    Diagonally dominant matrices (by rows or columns) are solved with the
    Thomas algorithm; all others, and dominant ones that still hit a zero
    pivot, with partially pivoted banded LU.

    Returns
    -------
    np.ndarray
        Solution vector of length N.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the matrix is singular, or the solution is not finite.
    """
    x = _thomas(lower, main, upper, rhs) if _is_diagonally_dominant(lower, main, upper) else None
    if x is None:
        n = main.size
        ab = np.zeros((3, n))
        ab[0, 1:] = upper
        ab[1, :] = main
        ab[2, :-1] = lower
        x = solve_banded((1, 1), ab, rhs)
    if not np.all(np.isfinite(x)):
        raise np.linalg.LinAlgError("tri-diagonal solve produced non-finite values (singular matrix)")
    return np.asarray(x, dtype=float)


def TDMA(a, b, c, d):
    """Solve a tri-diagonal linear system ``A x = d``.

    Weakly diagonally dominant matrices (by rows or by columns), such as
    those of implicit heat-balance schemes, are solved with the Thomas
    algorithm, which is backward stable and O(N) for them. Any other matrix,
    or a dominant one whose elimination meets a zero pivot, is solved with a
    partially pivoted banded LU (``scipy.linalg.solve_banded``), because
    unpivoted elimination can lose the solution at a small non-zero pivot.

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
        Right-hand side, length N.

    Returns
    -------
    np.ndarray
        Solution vector, shape (N,). The inputs are not modified.

    Raises
    ------
    ValueError
        If the lengths match neither convention, the conventions of ``a`` and
        ``c`` differ, ``d`` has the wrong length, or a coefficient is not finite.
    numpy.linalg.LinAlgError
        If the matrix is singular.
    """
    return _solve_compact(*_normalize_tridiagonal(a, b, c, d))


def solve_tridiagonal_with_entry(a, b, c, d, row, col, value):
    """Solve ``(A + value · e_row e_colᵀ) x = d`` for tri-diagonal ``A``.

    The extra coefficient may lie anywhere in the matrix. Inside the band it is
    folded into the diagonals; outside it is handled with the Sherman–Morrison
    identity, which costs two tri-diagonal solves and stays O(N).

    Parameters
    ----------
    a, b, c, d : array_like
        Tri-diagonal system in either convention accepted by ``TDMA``.
    row, col : int
        0-based position of the extra coefficient, ``0 <= row, col < N``.
    value : float
        Finite value added to ``A[row, col]``.

    Returns
    -------
    np.ndarray
        Solution vector, shape (N,). The inputs are not modified.

    Raises
    ------
    ValueError
        As ``TDMA``, or if ``row``/``col`` are out of range or ``value`` is not
        finite.
    numpy.linalg.LinAlgError
        If the tri-diagonal part or the updated matrix is singular.
    """
    lower, main, upper, rhs = _normalize_tridiagonal(a, b, c, d)
    n = main.size
    row, col = int(row), int(col)
    if not (0 <= row < n and 0 <= col < n):
        raise ValueError(f"extra coefficient position ({row}, {col}) lies outside a {n}x{n} matrix")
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
    y = _solve_compact(lower, main, upper, rhs)
    unit = np.zeros(n)
    unit[row] = 1.0
    z = _solve_compact(lower, main, upper, unit)
    denom = 1.0 + value * z[col]
    if not np.isfinite(denom) or abs(denom) <= 1e-14 * max(1.0, abs(value * z[col])):
        raise np.linalg.LinAlgError("tri-diagonal matrix with the extra coefficient is singular")
    return y - (value * y[col] / denom) * z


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
