"""Tri-diagonal systems of the stratified tank.

``TDMA`` solves ``A x = d`` for a tri-diagonal ``A``;
``solve_tridiagonal_with_entry`` adds one coefficient anywhere in the matrix,
such as the return of an external loop between two nodes of a tank.

The off-diagonals ``a`` (lower) and ``c`` (upper) of an N×N matrix with main
diagonal ``b`` are both compact, length N-1 with ``A[i + 1, i] = a[i]`` and
``A[i, i + 1] = c[i]``, or both padded, length N with ``A[i, i - 1] = a[i]``
and ``A[i, i + 1] = c[i]`` (``a[0]`` and ``c[N - 1]`` are not used).
"""

import operator

import numpy as np
from scipy.linalg.lapack import dgesvx, dgtsvx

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


def _solution(result):
    """Solution in the output of a LAPACK expert driver, which also estimates the condition number of the matrix.

    A singular matrix is therefore found whatever the right-hand side is, even
    where the elimination leaves a rounding error in place of a zero pivot.
    """
    *_, x, _, _, _, info = result
    if info > 0:  # a zero pivot, or a reciprocal condition number below the machine precision
        raise ValueError("the matrix is singular to working precision")
    return x[:, 0]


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
    if b.size == 1:  # the wrapper takes no empty off-diagonals
        a = c = np.zeros(1)
    return _solution(dgtsvx(a, b, c, d[:, None]))


def solve_tridiagonal_with_entry(a, b, c, d, row, col, value):
    """Solve ``(A + value · e_row e_colᵀ) x = d`` for a tri-diagonal ``A``, as a full N×N system.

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
        As :func:`TDMA`, for the matrix with the coefficient, or for a
        position outside the matrix.
    """
    a, b, c, d = _system(a, b, c, d)
    n = d.size
    value = as_python_float("extra coefficient", value)
    if not np.isfinite(value):
        raise ValueError(f"extra coefficient must be finite, got {value}")
    row, col = operator.index(row), operator.index(col)
    if not (0 <= row < n and 0 <= col < n):
        raise ValueError(f"extra coefficient position (row {row}, col {col}) lies outside a {n}x{n} matrix")
    matrix = np.diag(b) + np.diag(a, -1) + np.diag(c, 1)
    matrix[row, col] += value
    return _solution(dgesvx(matrix, d[:, None], fact="N"))
