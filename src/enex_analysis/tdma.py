"""Tri-diagonal solvers for strictly row diagonally dominant systems.

Provides ``TDMA`` (Thomas algorithm), ``solve_tridiagonal_with_entry``
(Thomas plus one extra coefficient anywhere, by Sherman–Morrison) and
``_add_loop_advection_terms`` (the closed-loop coefficients of
``StratifiedTankTDMA``).

Off-diagonal conventions. ``a`` (lower) and ``c`` (upper) of an N×N matrix with
main diagonal ``b`` are either compact, ``len(a) == len(c) == N - 1`` with
``A[i + 1, i] = a[i]`` and ``A[i, i + 1] = c[i]``, or padded,
``len(a) == len(c) == N`` with ``A[i, i - 1] = a[i]`` and ``A[i, i + 1] = c[i]``
(``a[0]`` and ``c[N - 1]`` are ignored). Anything else raises ``ValueError``.

Contract. Let ``M`` be the matrix solved (the band, plus ``value`` at
``(row, col)``) and ``δ_i = |M_ii| - Σ_{j≠i} |M_ij|`` its row margins. ``M`` must
be strictly row diagonally dominant, ``δ = min_i δ_i > 0``; otherwise
``ValueError`` names the first offending row. Margins and row sums are summed
exactly (``math.fsum``, correctly rounded), so the test is decided exactly.
Write ``u = eps/2 = 2⁻⁵³``, ``γ_k = k u / (1 - k u)``, ``κ = ‖M‖∞ / δ``, ``L`` the
lower and ``U`` the upper diagonal of the band ``A``, ``D = ‖d‖∞``.

1. Pivots. Thomas computes ``c'_i = U_i / β_i``, ``β_0 = A_00``,
   ``β_i = A_ii - L_{i-1} c'_{i-1}``. Induction: if ``|c'_{i-1}| ≤ 1`` then
   ``|β_i| ≥ |A_ii| - |L_{i-1}| = δ_i(A) + |U_i|``, so ``|β_i| ≥ δ_i(A) > 0`` and
   ``|c'_i| = |U_i| / |β_i| < 1``. ``A`` is dominant whenever ``M`` is: dropping
   the extra entry raises row ``row``'s margin by ``|value|``.
2. Varah's bound. If ``|x_k| = ‖x‖∞`` then ``|(Mx)_k| ≥ δ_k ‖x‖∞``, so
   ``‖M⁻¹‖∞ ≤ 1/δ`` and ``‖x‖∞ ≤ D/δ``. Intermediates: the forward values are
   ``d'_i = x_i + c'_i x_{i+1}``, so ``|d'_i| ≤ 2‖x‖∞``, and since
   ``2|L_{i-1}| ≤ |A_ii| + |L_{i-1}|`` the forward step ``d_i - L_{i-1} d'_{i-1}``
   stays below ``D + ‖A‖∞ D/δ ≤ (1 + κ) D``.
3. Sherman–Morrison, for an entry off the band. ``A y = d``, ``A z = value·e_row``,
   ``x = y - s z`` with ``s = y_col / (1 + z_col)``; ``s = x_col`` because
   ``A x = d - value·x_col·e_row``. Varah applied to ``A z = value·e_row`` at the
   largest ``|z_k|`` forces ``k = row``, so ``‖z‖∞ ≤ |value| / (δ_row + |value|) < 1``:
   ``1 + z_col > 0`` always, and ``1/(1 + z_col) = 1 - value·(M⁻¹)_{col,row}``
   gives ``|1/(1 + z_col)| ≤ 1 + |value|/δ``. No fallback is needed.
4. Rounding (``fl(a∘b) = (a∘b)(1+ε)``, ``|ε| ≤ u``). The computed factors satisfy
   ``L̂Û = A + ΔF`` with ``|ΔF| ≤ γ_1 |L̂||Û|``, and one forward and back
   substitution add ``γ_2`` and ``γ_1``; so a computed solve ``ĝ`` of ``A g = h``
   satisfies ``(A + ΔA) ĝ = h`` with ``|ΔA| ≤ γ_4 |L̂||Û|``. By 1 (which survives
   rounding while ``δ_i > 3u Σ_j |A_ij|``, implied by the acceptance below) each row of
   ``|L̂||Û|`` sums to at most ``(1+u)²(|A_ii| + 3|L_{i-1}| + |U_i|) ≤ 2(1+u)² Σ_j |A_ij|``,
   so ``‖ΔA‖∞ ≤ η ‖A‖∞`` with ``η = 2(1+u)² γ_4 ≈ 4 eps``. No factor N appears:
   each row is touched by a fixed number of operations.
   For Sherman–Morrison let ``x̃ = ŷ - ŝ ẑ`` in exact arithmetic on the computed
   ``ŷ = (A + ΔA₁)⁻¹ d`` and ``ẑ = (A + ΔA₂)⁻¹ value·e_row``. Since ``x̃_col = ŝ``,
   ``(M + ΔA₁) x̃ = d - ŝ (ΔA₁ - ΔA₂) ẑ``, hence ``‖x̃ - x‖∞ ≤ 3ηκ ‖x̃‖∞``; the
   final ``s`` and ``y - s z`` roundings add ``f ‖x̃‖∞`` with ``f = u + (1+u)γ_3``.
   A plain Thomas solve, and a folded in-band entry (one more rounding of one
   coefficient), stay below the same bound. Altogether::

       ‖x̂ - x‖∞ ≤ E ‖x‖∞,   E = (3ηκ + f) / (1 - 3ηκ)  ≈ (12κ + 2) eps.

Rejections, all derived:

- not strictly dominant, or a row sum that overflows ("too large");
- ``E ≥ 1``, i.e. ``κ ≥ (1 - f) / (6η) ≈ 1.9e14``: no digit of the solution would
  be guaranteed. ``1/δ`` bounds ``‖M⁻¹‖∞`` from above, so this can reject a
  dominant matrix whose true conditioning is better; that is the accepted price;
- the a priori bound on the intermediates, ``2(1+u)³ · max((1+κ) D, 2D/δ)`` (with
  ``‖M‖∞`` for the ``z`` solve), overflows. By 2 and 3 the exact intermediates
  stay below the max; ``E < 1`` lets computed ones exceed them by at most ``2(1+u)³``.

Underflow. No scaling is applied. A product or quotient that lands in the
subnormal range carries an absolute error up to ``μ = 2⁻¹⁰⁷⁵`` (half the
subnormal spacing 2⁻¹⁰⁷⁴; sums are then exact). Carried through the same steps,
each solve gets an extra residual of at most ``μ (1 + 3‖A‖∞)(1 + ‖ĝ‖∞)`` per row
and the update ``2μ``, which adds to the bound above::

    ‖x̂ - x‖∞ ≤ (3ηκ + f) X + 2⁻¹⁰⁷⁴ (1 + (1 + 3‖M‖∞)(1 + 4X) / δ),
    X = (‖x̂‖∞ + 2⁻¹⁰⁷⁴) / (1 - f),

where 2⁻¹⁰⁷⁴ = 2μ absorbs the ``(1 + O(u))`` factors: near the subnormal range
the error is absolute, of order ``2⁻¹⁰⁷⁴ (1/δ + 3κ)(1 + 4‖x‖∞)``.
"""

import math
import numbers

import numpy as np

__all__ = ["TDMA", "solve_tridiagonal_with_entry"]

_U = 2.0**-53  # unit roundoff of float64 (eps / 2)


def _gamma(k):
    return k * _U / (1.0 - k * _U)


_ETA = 2.0 * (1.0 + _U) ** 2 * _gamma(4)  # backward error of one Thomas solve, per ‖A‖∞
_FINAL = _U + (1.0 + _U) * _gamma(3)  # rounding of s = y_col / (1 + z_col) and y - s z
_GROWTH = 2.0 * (1.0 + _U) ** 3  # computed intermediates over their exact bound when E < 1


def _relative_error_bound(kappa):
    """Return ``E = (3ηκ + f) / (1 - 3ηκ)``, or ``inf`` once ``E ≥ 1`` (see the module docstring)."""
    t = 3.0 * _ETA * kappa
    bound = (t + _FINAL) / (1.0 - t) if t < 1.0 else math.inf
    return bound if bound < 1.0 else math.inf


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


def _check_system(lower, main, upper, rhs, entry):
    """Raise ValueError for each rejection of the module docstring.

    ``entry`` is ``None`` or an off-band ``(row, col, value)``.
    """
    n = len(main)
    norm, delta = 0.0, math.inf
    for i in range(n):
        off = [abs(lower[i - 1])] if i > 0 else []
        if i < n - 1:
            off.append(abs(upper[i]))
        if entry is not None and i == entry[0]:
            off.append(abs(entry[2]))
        try:
            row_sum = math.fsum([abs(main[i]), *off])
            margin = math.fsum([abs(main[i]), *(-t for t in off)])
        except OverflowError:
            row_sum = math.inf
        if not math.isfinite(row_sum):
            raise ValueError(f"row {i} of the matrix: the coefficients are too large, their absolute sum overflows")
        if not margin > 0.0:
            raise ValueError(
                f"row {i} of the matrix is not strictly diagonally dominant: "
                f"|M[{i},{i}]| - sum of |off-diagonal| = {margin:.6g}"
            )
        norm, delta = max(norm, row_sum), min(delta, margin)
    kappa = norm / delta
    if _relative_error_bound(kappa) == math.inf:
        raise ValueError(
            f"||M||inf / min margin = {kappa:.3g} reaches the limit (1 - f) / (6 eta) = "
            f"{(1.0 - _FINAL) / (6.0 * _ETA):.3g}: the error bound reaches 1, so no digit "
            "of the solution would be guaranteed"
        )
    big = max(abs(x) for x in rhs)
    bound = _GROWTH * max((1.0 + kappa) * big, 2.0 * big / delta, norm if entry is not None else 0.0)
    if not math.isfinite(bound):
        raise ValueError(
            f"the a priori bound on the solution and its intermediates ({bound:.3g}) "
            "overflows: ||d||inf is too large for the smallest row margin"
        )


def _factor(lower, main, upper):
    """Thomas factors: pivots ``β`` and multipliers ``c' = U / β`` (no pivoting)."""
    beta, cp = [main[0]], []
    for i in range(1, len(main)):
        cp.append(upper[i - 1] / beta[i - 1])
        beta.append(main[i] - lower[i - 1] * cp[i - 1])
    return beta, cp


def _substitute(lower, beta, cp, rhs):
    """Forward and back substitution with the Thomas factors."""
    n = len(beta)
    x = [rhs[0] / beta[0]]
    for i in range(1, n):
        x.append((rhs[i] - lower[i - 1] * x[i - 1]) / beta[i])
    for i in range(n - 2, -1, -1):
        x[i] = x[i] - cp[i] * x[i + 1]
    return x


def _solve(lower, main, upper, rhs, entry=None):
    """Solve the validated compact system, with an optional off-band ``(row, col, value)``."""
    lower, main, upper, rhs = (v.tolist() for v in (lower, main, upper, rhs))
    _check_system(lower, main, upper, rhs, entry)
    beta, cp = _factor(lower, main, upper)
    y = _substitute(lower, beta, cp, rhs)
    if entry is not None:
        row, col, value = entry
        unit = [0.0] * len(main)
        unit[row] = value
        z = _substitute(lower, beta, cp, unit)
        s = y[col] / (1.0 + z[col])
        y = [yi - s * zi for yi, zi in zip(y, z, strict=True)]
    return np.array(y)


def TDMA(a, b, c, d):
    """Solve a strictly row diagonally dominant tri-diagonal system ``A x = d``.

    Thomas algorithm (Gaussian elimination without pivoting, O(N)). Narrowed
    contract: ``main`` inverted any nonsingular matrix densely; this solver
    accepts only strictly row diagonally dominant matrices, for which every
    pivot is provably non-zero and the error bound of the module docstring
    holds, and raises ``ValueError`` for everything else.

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
        Right-hand side, a 1-D array of length N.

    Returns
    -------
    np.ndarray
        Solution, shape (N,), with ``‖x̂ - x‖∞ ≤ E ‖x‖∞`` away from underflow
        (module docstring). The inputs are not modified.

    Raises
    ------
    ValueError
        If an argument is complex (also inside an object array), non-numeric
        or not one-dimensional, the lengths match neither convention or each
        other, a coefficient is not finite; if a row is not strictly
        diagonally dominant (the message names it) or its absolute sum
        overflows; if ``‖A‖∞ / min margin`` is so large that the error bound
        reaches 1; or if the a priori bound on the solution overflows.
    """
    return _solve(*_normalize_tridiagonal(a, b, c, d))


def solve_tridiagonal_with_entry(a, b, c, d, row, col, value):
    """Solve ``(A + value · e_row e_colᵀ) x = d`` for tri-diagonal ``A``.

    Inside the band the extra coefficient is folded into the diagonals and the
    system is solved by ``TDMA``. Outside it, two Thomas solves with one
    factorization give ``y = A⁻¹ d`` and ``z = A⁻¹ value·e_row`` and
    ``x = y - z · y[col] / (1 + z[col])`` (Sherman–Morrison, O(N)). The whole
    matrix, entry included, must be strictly row diagonally dominant; then
    ``1 + z[col] > 0`` and the bound of the module docstring holds. The
    closed-loop matrices of ``StratifiedTankTDMA`` are.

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
        As ``TDMA`` for the matrix with the entry, or if ``row``/``col`` are not
        integers in range or ``value`` is complex, not a scalar or not finite.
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
        main[row] = float(main[row]) + value  # Python float: an overflow becomes inf, caught as too large
    elif col == row - 1:
        lower[col] = float(lower[col]) + value
    elif col == row + 1:
        upper[row] = float(upper[row]) + value
    else:
        return _solve(lower, main, upper, rhs, (row, col, value))
    return _solve(lower, main, upper, rhs)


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
