"""Tri-diagonal systems of the stratified tank.

``TDMA`` solves ``A x = d`` for a tri-diagonal ``A``;
``solve_tridiagonal_with_entry`` adds one coefficient anywhere in the matrix
(Sherman–Morrison); ``_add_loop_advection_terms`` writes the closed-loop
coefficients of ``StratifiedTankTDMA``.

The off-diagonals ``a`` (lower) and ``c`` (upper) of an N×N matrix with main
diagonal ``b`` are both compact, length N-1 with ``A[i + 1, i] = a[i]`` and
``A[i, i + 1] = c[i]``, or both padded, length N with ``A[i, i - 1] = a[i]``
and ``A[i, i + 1] = c[i]`` (``a[0]`` and ``c[N - 1]`` are not used).
"""

import operator

import numpy as np
from scipy.linalg.lapack import dgtsvx

from ._inputs import as_float64, as_python_float

__all__ = ["TDMA", "solve_tridiagonal_with_entry"]


def _system(a, b, c, d):
    """``(a, b, c, d)`` as checked float64 arrays with compact off-diagonals."""
    a, b, c, d = (
        np.atleast_1d(as_float64(f"TDMA argument {name}", x)) for name, x in zip("abcd", (a, b, c, d), strict=True)
    )
    n = b.size
    if not (n >= 1 and b.shape == d.shape == (n,)):
        raise ValueError(f"TDMA needs one-dimensional b and d of equal length, got shapes {b.shape} and {d.shape}")
    if a.shape == c.shape == (n,):  # padded: a[0] and c[N-1] lie outside the matrix
        a, c = a[1:], c[:-1]
    elif not a.shape == c.shape == (n - 1,):
        raise ValueError(
            "TDMA off-diagonals must both have length N-1 (compact) or both N (padded); "
            f"got len(a)={a.size}, len(c)={c.size} for N={n}"
        )
    for name, x in zip("abcd", (a, b, c, d), strict=True):
        if not np.isfinite(x).all():
            raise ValueError(f"TDMA argument {name} must hold finite numbers")
    return a, b, c, d


def _solve(a, b, c, rhs):
    """``(x, error)``: solution of the system for each column of ``rhs`` and a bound of its relative error.

    LAPACK's expert driver estimates the condition number of the matrix, so a
    singular matrix whose elimination leaves a rounding error in place of a
    zero pivot is found whatever the right-hand side is.
    """
    n = b.size
    if n == 1:  # the wrapper takes no empty off-diagonals
        a = c = np.zeros(1)
    *_, x, _, error, _, info = dgtsvx(a, b, c, rhs)
    if info > 0:  # a zero pivot, or a reciprocal condition number below the machine precision
        raise ValueError("the tri-diagonal matrix is singular to working precision")
    return x, error


def TDMA(a, b, c, d):
    """Solve the tri-diagonal system ``A x = d``.

    Parameters
    ----------
    a, b, c : array_like
        Lower, main and upper diagonal (compact or padded, see the module
        docstring); ``b`` has length N ≥ 1.
    d : array_like
        Right-hand side, length N.

    Returns
    -------
    np.ndarray
        Solution, shape (N,).  The inputs are not modified.

    Raises
    ------
    TypeError
        For an argument that does not hold real numbers.
    ValueError
        For lengths that do not fit together, a NaN or infinite coefficient
        (the message names the argument) or a matrix that is singular to
        working precision (estimated reciprocal condition number below
        1.1e-16).
    """
    a, b, c, d = _system(a, b, c, d)
    return _solve(a, b, c, d[:, None])[0][:, 0]


def solve_tridiagonal_with_entry(a, b, c, d, row, col, value):
    """Solve ``(A + value · e_row e_colᵀ) x = d`` for a nonsingular tri-diagonal ``A``.

    Two solves with ``A`` give ``y = A⁻¹ d`` and ``z = A⁻¹ value·e_row``, and
    ``x = y - z · y[col] / (1 + z[col])`` (Sherman–Morrison).

    Parameters
    ----------
    a, b, c, d : array_like
        Tri-diagonal system as in :func:`TDMA`.
    row, col : int
        0-based position of the extra coefficient, ``0 <= row, col < N``.
    value : float
        Coefficient added to ``A[row, col]``.

    Returns
    -------
    np.ndarray
        Solution, shape (N,).  The inputs are not modified.

    Raises
    ------
    TypeError
        As :func:`TDMA`, or for a position that is not an integer.
    ValueError
        As :func:`TDMA` (``A`` itself must be nonsingular), for a position
        outside the matrix, or if the matrix with the entry is singular.
    """
    a, b, c, d = _system(a, b, c, d)
    n = d.size
    value = as_python_float("extra coefficient", value)
    if not np.isfinite(value):
        raise ValueError(f"extra coefficient must be finite, got {value}")
    row, col = operator.index(row), operator.index(col)
    if not (0 <= row < n and 0 <= col < n):
        raise ValueError(f"extra coefficient position (row {row}, col {col}) lies outside a {n}x{n} matrix")
    unit = np.zeros(n)
    unit[row] = value
    (y, z), (_, error) = (r.T for r in _solve(a, b, c, np.column_stack([d, unit])))
    if abs(1.0 + z[col]) <= error * np.abs(z).max():  # zero within the error of z
        raise ValueError("the matrix with the extra coefficient is singular")
    return y - z * (y[col] / (1.0 + z[col]))


def _add_loop_advection_terms(a, b, c, d, in_idx, out_idx, G_loop, Q_loop):
    """Add the implicit terms of a closed external loop to padded coefficients.

    Water leaves the tank at node ``out_idx`` at that node's new temperature
    ``T_out``, gains ``Q_loop`` in the loop and returns at node ``in_idx`` at
    ``T_out + Q_loop / G_loop`` of the same time level.  Inside the tank the
    stream moves one node at a time from ``in_idx`` to ``out_idx``.  Summed
    over all rows the added terms contribute exactly ``Q_loop``: the loop
    neither creates nor destroys energy.

    Parameters
    ----------
    a, b, c, d : np.ndarray
        Padded coefficient arrays (see :func:`TDMA`), modified in place.
    in_idx, out_idx : int
        Distinct 0-based return and draw-off nodes (0 is the top).
    G_loop : float
        Loop heat-capacity flow rate ρ c V̇ [W/K], > 0.
    Q_loop : float
        Heat added to the loop stream outside the tank [W].

    Returns
    -------
    float
        Coefficient of ``T_out`` in row ``in_idx`` that no array holds: pass it
        to :func:`solve_tridiagonal_with_entry` at ``(in_idx, out_idx)``.  It is
        0 for adjacent nodes, whose coefficient is in ``a`` or ``c``.

    Raises
    ------
    ValueError
        If ``G_loop`` is not positive or the nodes are equal or out of range.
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
