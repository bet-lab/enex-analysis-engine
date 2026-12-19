"""Tri-diagonal solvers for strictly row diagonally dominant systems.

Provides ``TDMA`` (Thomas algorithm), ``solve_tridiagonal_with_entry``
(Thomas plus one extra coefficient anywhere, by Sherman–Morrison) and
``_add_loop_advection_terms`` (the closed-loop coefficients of
``StratifiedTankTDMA``).

Off-diagonal conventions. ``a`` (lower) and ``c`` (upper) of an N×N matrix with
main diagonal ``b`` are either compact, ``len(a) == len(c) == N - 1`` with
``A[i + 1, i] = a[i]`` and ``A[i, i + 1] = c[i]``, or padded,
``len(a) == len(c) == N`` with ``A[i, i - 1] = a[i]`` and ``A[i, i + 1] = c[i]``.
Anything else raises ``ValueError``. The pads ``a[0]`` and ``c[N - 1]`` pass the
type and exact-conversion checks below like every coefficient; only their
finiteness and value are then ignored (a NaN pad is fine, a string pad is not).

Inputs. Every coefficient must be real and convert to binary64 exactly: complex
values, booleans, strings, and integers, long doubles or fractions that binary64 would
round raise ``ValueError`` naming the argument; float16/32/64 and integers up to
2⁵³ convert exactly. A masked array with a masked entry raises ``ValueError``
naming the argument: a masked entry has no value. Below, all data are binary64.
Positions must be integers.

Contract. ``M`` is the band ``A`` plus ``value`` at ``(row, col)``,
``δ_i = |M_ii| - Σ_{j≠i} |M_ij|`` its row margins, ``δ = min_i δ_i``,
``κ = ‖M‖∞ / δ`` and ``D = ‖d‖∞``. With ``u = 2⁻⁵³``, ``γ_k = ku / (1 - ku)``,
``η = 2(1+u)²γ_4`` and ``f = u + (1+u)γ_3``, a system is solved only if

(a) every ``δ_i > 0`` (strict row dominance) and ``δ ≥ 2⁻¹⁰²²`` (the smallest
    normal number);
(b) ``κ < κ* = (1 - f) / (6η) ≈ 1.876e14``;
(c) ``Γ = max(2(1+κ)D, 3D/δ, (1+u)²‖M‖∞)`` does not exceed the largest float;

otherwise ``ValueError`` names the first failing row or the failing check. For
``3ηκ < 1`` let ``E = (3ηκ + f) / (1 - 3ηκ)``; it increases with κ, and ``E < 1``
exactly when ``κ < κ*`` (for ``3ηκ ≥ 1`` the formula has no meaning and no bound
is claimed). For every system solved the result ``x̂`` is finite and, with ``x``
the exact solution::

    ‖x̂ - x‖∞ ≤ E ‖x‖∞ + 2⁻¹⁰⁷⁴ (1/δ + 4κ + 2).

The absolute term, below 2⁻⁵¹, accounts for subnormal results and intermediates.
``1/δ`` bounds ``‖M⁻¹‖∞`` from above, so (b) can reject a dominant matrix whose
true conditioning is better; that is the accepted price.

Checks. (a) is exact: every margin and row sum is one ``math.fsum`` (correctly
rounded) of exact signed pieces. The entry's cell contributes its band
coefficient and ``value``, each times the sign of their exact sum, so the sign
of every margin, the first failing row and the comparison with 2⁻¹⁰²² (below
which a margin is computed exactly) are exact. (b) and (c) use the rounded norm
``N̂``, margin ``δ̂`` and ``κ̂ = fl(N̂/δ̂)``, so ``κ ≤ κ̂(1+u)³`` and every term of
``Γ`` is at most ``(1+u)⁵`` times its float evaluation (or tiny, if that
underflows). The solver therefore
requires ``κ̂ < κ*/(1+u)³`` and each float term ``≤ max/(1+u)⁵``, both limits
rounded down from exact fractions at import: a few values just below a limit
are rejected, none above it. Such a rejection does not mean that the exact
``κ`` reaches ``κ*`` or that anything overflows, only that the rounded quantity
fails the conservative cutoff; the message names that check and the cutoff.

Proof. Thomas factors a band ``B``: ``A``, or for an entry inside the band ``A``
with ``fl(A_rc + value)`` in its cell, one rounding, ``|B_rc - M_rc| ≤ u|M_rc|``.
``L``, ``U`` are its lower and upper diagonals, ``Σ_i`` its absolute row sums.
When the exact result is normal and rounds to a finite float,
``fl(a∘b) = (a∘b)(1+ε)``, ``|ε| ≤ u``; when the exact product or quotient is
below 2⁻¹⁰²² in magnitude (even if it rounds up to 2⁻¹⁰²²) its absolute error
is ``≤ μ = 2⁻¹⁰⁷⁵`` instead, and a subnormal sum is exact. (a) gives ``μ ≤ uδ`` and (b) gives ``δ > 6η‖M‖∞``, so
``uκ < 1/48`` and ``δ_i(B) ≥ (47/48)δ``.

1. Pivots. ``β_0 = B_00``, ``c'_i = fl(U_i/β_i)``,
   ``β_i = fl(B_ii - fl(L_{i-1} c'_{i-1}))``. If ``|c'_{i-1}| ≤ 1``, monotone
   rounding gives ``|fl(L_{i-1} c'_{i-1})| ≤ |L_{i-1}|``, so the exact difference
   exceeds ``|U_i|`` in magnitude. It is a non-zero multiple of 2⁻¹⁰⁷⁴, hence
   ``β_i ≠ 0``, ``|β_i| ≥ |U_i|``, ``|c'_i| ≤ 1`` and
   ``|β_i| ≤ (1+u)(|B_ii| + |L_{i-1}|)``.
2. One solve. Forward and back substitution of ``h`` return ``ĝ`` with
   ``(B + ΔB) ĝ = h - r``, ``|r_i| ≤ ρ = μ(1 + 4‖M‖∞) < 2uδ`` and
   ``Σ_j |ΔB_ij| + ρ ≤ η Σ_i``. The factors satisfy ``|L̂Û - B| ≤ γ_1|L̂||Û|``
   plus ``μ`` (diagonal) and ``μ|β_i|`` (upper) where a product or quotient
   underflows; the substitutions perturb ``L̂`` by ``γ_2`` on the diagonal and ``u``
   below it and ``Û`` by ``γ_1``, in all ``γ_4|L̂||Û|``, and their underflowing
   products and quotients make ``r``. By 1 a row of ``|L̂||Û|`` sums to at most
   ``(1+u)Σ_i + 2|L_{i-1}| + μ|β_i| ≤ 2(1+u)Σ_i - δ_i(B) + μ|β_i|``, so
   ``Σ_j |ΔB_ij| ≤ 2(1+u)γ_4 Σ_i - γ_4 δ_i(B) + μ + 2μ|β_i|``. The second ``(1+u)``
   of ``η`` covers ``2μ|β_i|``, and ``γ_4 δ_i(B) > 3.9uδ`` exceeds ``μ + ρ``. No
   factor N appears.
3. Varah. If ``G`` has row margins ``m_i > 0`` and ``|w_k| = ‖w‖∞``, then
   ``|(Gw)_k| ≥ m_k ‖w‖∞``. Hence ``‖M⁻¹‖∞ ≤ 1/δ`` and ``‖x‖∞ ≤ D/δ``.
4. Plain solve (no entry, or one inside the band). ``(M + ΔM) x̂ = d - r`` with
   rows of ``|ΔM| ≤ |B - M| + |ΔB|`` summing to ``≤ (η + u(1+η))‖M‖∞ ≤ 3η‖M‖∞``,
   so by 3 ``‖x̂ - x‖∞ ≤ 3ηκ‖x̂‖∞ + ρ/δ``.
5. Sherman–Morrison (entry off the band, ``B = A``). 2 gives ``ŷ`` for ``h = d`` and
   ``ẑ`` for ``h = value·e_row``. At the largest ``|ẑ_k|`` row ``k`` of
   ``A + ΔA₂`` keeps a margin ``> |value|·[k = row] + ρ`` (``δ_row(A) = δ_row(M) +
   |value|``), so by 3 ``‖ẑ‖∞ < 1`` and ``1 + ẑ_col > 0``. Let ``s* = ŷ_col / (1 +
   ẑ_col)`` and ``x̃ = ŷ - s*ẑ`` in exact arithmetic; then ``x̃_col = s*`` and
   ``(M + ΔA₁ - r₂e_colᵀ) x̃ = d - r₁ - s*(ΔA₁ - ΔA₂) ẑ``, where by 2 the rows of
   ``|ΔA₁| + |r₂e_colᵀ|`` sum to ``≤ η‖M‖∞``. With ``|s*| ≤ ‖x̃‖∞``,
   ``‖x̃ - x‖∞ ≤ 3ηκ‖x̃‖∞ + ρ/δ``. Rounding ``ŝ = fl(ŷ_col / fl(1 + ẑ_col))`` and
   ``x̂ = fl(ŷ - fl(ŝẑ))`` moves each component by ``≤ f‖x̃‖∞ + 3μ``.
6. Bound. In both cases ``‖x̂ - x‖∞ ≤ (3ηκ + f)‖x̃‖∞ + ρ/δ + 3μ`` (``x̃ = x̂`` for a
   plain solve) and ``‖x̃‖∞ ≤ (‖x‖∞ + ρ/δ) / (1 - 3ηκ)``; so
   ``‖x̂ - x‖∞ ≤ E‖x‖∞ + (1 + E)ρ/δ + 3μ``, and ``E < 1`` gives the stated bound.
7. Overflow. With ``m = 1 - (η + u(1+η))κ > 4/5``, every row of ``B + ΔB`` keeps a
   margin ``≥ mδ``. By induction over each pass, the values computed so far,
   completed in exact arithmetic, solve a system of the form 2 (its leading rows
   for a forward prefix, all rows for a back suffix), so by 3 they are
   ``≤ (5/4)(D/δ + 2u)`` for ``ŷ`` and ``≤ 1`` for ``ẑ`` (as in 5); forward values
   are at most twice that. Using ``2|L_{i-1}| ≤ Σ_i ≤ (1+u)‖M‖∞``, forward
   differences are ``≤ D + (5/4)(1+u)²(κD + 2u‖M‖∞) + μ`` (``y``) and
   ``≤ (1+u)‖M‖∞ + μ`` (``z``), pivot differences ``≤ (1+u)‖M‖∞``, and the
   Sherman–Morrison values ``≤ (1+γ_3)·2(D/δ + 2u) + 3μ``, with ``1 + ẑ_col ≤ 2``.
   Each is at most ``max(Γ, 2)``, so (c) rules out overflow.
"""

import math
import numbers
import sys
from fractions import Fraction

import numpy as np

__all__ = ["TDMA", "solve_tridiagonal_with_entry"]


def _round_down(q):
    """Return the largest float not above the positive fraction ``q``."""
    x = float(q)
    return x if Fraction(x) <= q else math.nextafter(x, 0.0)


# Constants of the module docstring, exact, then rounded in the safe direction.
_U = Fraction(1, 2**53)
_GAMMA_3, _GAMMA_4 = (k * _U / (1 - k * _U) for k in (3, 4))
_ETA = 2 * (1 + _U) ** 2 * _GAMMA_4
_FINAL = _U + (1 + _U) * _GAMMA_3
_KAPPA_LIMIT = (1 - _FINAL) / (6 * _ETA)  # κ*: E < 1 iff κ < κ*
_KAPPA_MAX = _round_down(_KAPPA_LIMIT / (1 + _U) ** 3)  # accept iff fl(N̂/δ̂) < this
_BOUND_MAX = _round_down(Fraction(sys.float_info.max) / (1 + _U) ** 5)  # each float term of Γ
_TINY = sys.float_info.min  # 2⁻¹⁰²², the smallest normal float


def _integer_value(value, name):
    """Return ``value`` as an int if it is an integer or an integer-valued real.

    Python and NumPy integers and integer-valued reals (``5.0``) are accepted;
    integrality is tested in the value's own type, so ``Fraction(3, 2)`` is
    refused. ``bool``, NumPy times and durations (``timedelta64`` is a NumPy
    integer), fractional, non-finite and non-numeric values raise ``ValueError``.
    """
    if not isinstance(value, bool | np.bool_ | np.timedelta64 | np.datetime64):
        if isinstance(value, numbers.Integral):
            return int(value)
        if isinstance(value, numbers.Real):
            try:
                number = int(value)
            except (OverflowError, ValueError):
                number = None
            if number is not None and value == number:
                return number
    raise ValueError(f"{name} must be an integer, got {_shown(value)}")


def _shown(value, render=repr):
    """``render(value)`` (``repr`` by default) for an error message, or a description when it fails.

    The message must name the argument even then, so the result is always an
    exact built-in ``str``: a ``str`` subclass returned by ``render`` or held in
    a class's ``__name__`` is copied with ``str.__str__``, never formatted
    through its own methods. The usual failure is an integer beyond Python's
    limit for int-to-str conversion (4300 digits by default), also inside a
    list, an array or a structured dtype's field title; for an ``int`` its
    size in bits is reported, and the limit is left as configured. Any other
    failure (an object's own ``__repr__`` raising, a container holding such an
    integer) gives the type and the exception's class. No method of ``value``
    other than ``render`` is called, and exceptions that are not ``Exception``
    subclasses, such as ``KeyboardInterrupt``, propagate.
    """
    try:
        return str.__str__(render(value))
    except Exception as exc:
        failure = _type_name(type(exc))
    if issubclass(type(value), int):
        try:
            int.__repr__(value)
        except ValueError:  # int's own repr fails only beyond the digit limit
            return f"an integer of {int.bit_length(value)} bits (too long to display)"
        except Exception:
            pass
    return f"a {_type_name(type(value))} value that cannot be displayed ({render.__name__} raised {failure})"


# The getter of ``type.__name__``: the name a class was given, whatever its metaclass defines.
_CLASS_NAME = type.__dict__["__name__"]


def _type_name(kind):
    """The name of the class ``kind`` as an exact ``str``, or ``'object'`` if it cannot be read."""
    try:
        return str.__str__(_CLASS_NAME.__get__(kind))
    except Exception:
        return "object"


def _exact_float(name, item):
    """Return the real number ``item`` as a float, or raise ValueError unless that is exact."""
    if isinstance(item, numbers.Complex) and not isinstance(item, numbers.Real):
        raise ValueError(f"{name} is complex; only real values are supported")
    if not isinstance(item, numbers.Real) or isinstance(item, bool | np.timedelta64):
        raise ValueError(f"{name} must hold real numbers, got {_shown(item)}")
    if isinstance(item, numbers.Integral):
        item = int(item)  # compare as a Python int: NumPy would compare in float64
    try:
        x = float(item)
    except OverflowError:
        x = math.inf
    if x != item and not math.isnan(x):
        raise ValueError(f"{name} holds {_shown(item)}, which float64 cannot represent exactly")
    return x


def _real_array(name, value):
    """Return ``value`` as a new float64 array, or raise ValueError unless it converts exactly.

    Complex input is refused in every form (complex dtypes, Python and NumPy
    complex scalars, also inside lists and object arrays), as are booleans in
    every such form, strings and other non-numbers. A value that float64 would round (an integer beyond 2⁵³
    without an exact float, a long double, a fraction such as 1/3) is refused
    before any NumPy dtype inference can drop its bits. A masked array with a
    masked entry is refused, before any cast or reduction would replace that
    entry by ``None`` or NaN. Finiteness and shape are left to the caller.
    """
    if isinstance(value, np.ma.MaskedArray):
        if value.dtype.names is not None:  # a structured mask cannot be reduced to one flag per entry
            raise ValueError(f"{name} must hold real numbers, got dtype {_shown(value.dtype, str)}")
        if np.ma.is_masked(value):
            raise ValueError(f"{name} is a masked array with masked entries; a masked entry has no value to use")
        value = np.ma.getdata(value)  # no entry is masked: the data are the values
    if not isinstance(value, np.ndarray):
        try:
            value = np.asarray(value, dtype=object)  # keeps Python ints and other objects as they are
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a real number or an array of real numbers, got {_shown(value)}") from None
    kind = value.dtype.kind
    if kind == "O":
        return np.array([_exact_float(name, item) for item in value.flat], dtype=float).reshape(value.shape)
    if kind not in "iuf":
        raise ValueError(f"{name} must hold real numbers, got dtype {_shown(value.dtype, str)}")
    arr = value.astype(float)
    if kind in "iu":  # integers beyond 2⁵³ may round; check those in Python ints
        for i in np.flatnonzero(np.abs(arr) >= 2.0**53):
            if int(value.flat[i]) != int(arr.flat[i]):
                raise ValueError(f"{name} holds {_shown(value.flat[i])}, which float64 cannot represent exactly")
    elif value.dtype.itemsize > 8 and not np.array_equal(arr.astype(value.dtype), value, equal_nan=True):
        raise ValueError(f"{name} holds long doubles that float64 cannot represent exactly")
    return arr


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
        If any argument is complex, non-numeric, not exactly representable in
        float64 or not one-dimensional, N < 1, ``d`` does not have length N,
        the off-diagonal lengths match neither convention, or any used
        coefficient is not finite.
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
    return lower, main, upper, rhs


def _check_system(lower, main, upper, rhs, entry):
    """Raise ValueError for each rejection (a)–(c) of the module docstring.

    ``entry`` is ``None`` or ``(row, col, value)`` with ``value != 0``, inside or
    outside the band; dominance is decided on the exact matrix including it.
    """
    n = len(main)
    norm, delta = 0.0, math.inf
    for i in range(n):
        plus = [abs(main[i])]
        minus = ([abs(lower[i - 1])] if i else []) + ([abs(upper[i])] if i < n - 1 else [])
        pair, side = [], 1.0
        try:
            if entry is not None and entry[0] == i:
                row, col, value = entry
                if abs(col - row) > 1:
                    minus.append(abs(value))
                else:  # |band + value| = pair[0] + pair[1] exactly; summed first, fsum cannot overflow early
                    band = main[i] if col == row else lower[col] if col < row else upper[row]
                    sign = -1.0 if math.fsum([band, value]) < 0.0 else 1.0
                    pair = [sign * band, sign * value]
                    if col == row:
                        plus = []
                    else:
                        minus, side = (minus[1:] if col < row else minus[:-1]), -1.0
            row_sum = math.fsum(pair + plus + minus)
            margin = math.fsum([side * p for p in pair] + plus + [-t for t in minus])
        except OverflowError:
            row_sum = math.inf
        if not row_sum <= _BOUND_MAX:
            raise ValueError(
                f"row {i} of the matrix: the coefficients are too large, their absolute sum "
                + ("overflows" if row_sum == math.inf else f"{row_sum!r} is above")
                + f" the conservative limit {_BOUND_MAX!r} (largest float / (1+u)^5, rounded down, "
                "which keeps the norm term (1+u)^2 ||M||inf of the a priori bound Gamma representable; "
                "the terms with the right-hand side are checked separately)"
            )
        if not margin > 0.0:
            raise ValueError(
                f"row {i} of the matrix is not strictly diagonally dominant: "
                f"|M[{i},{i}]| - sum of |off-diagonal| = {margin:.6g}"
            )
        if margin < _TINY:
            raise ValueError(
                f"row {i} of the matrix has margin {margin:.6g} below 2^-1022, the smallest normal "
                "float: subnormal arithmetic would void the error bound"
            )
        norm, delta = max(norm, row_sum), min(delta, margin)
    kappa = norm / delta
    if not kappa < _KAPPA_MAX:
        raise ValueError(
            f"the rounded ratio ||M||inf / min margin = {kappa!r} is not below the conservative cutoff "
            f"{_KAPPA_MAX!r} (kappa* = (1 - f) / (6 eta) = {float(_KAPPA_LIMIT)!r} divided by (1+u)^3 "
            "for the rounding of the ratio, rounded down), so the relative error bound E < 1 "
            "cannot be guaranteed"
        )
    big = max(abs(x) for x in rhs)
    for label, term in (("2(1+kappa)D", 2.0 * (1.0 + kappa) * big), ("3D/delta", 3.0 * (big / delta))):
        if not term <= _BOUND_MAX:
            raise ValueError(
                f"the right-hand side is too large for the smallest row margin: the a priori bound term "
                f"{label} = {term!r} with D = ||d||inf = {big!r}"
                f"{' (its floating evaluation overflows)' if term == math.inf else ''} "
                f"is above the conservative limit {_BOUND_MAX!r} (largest float / (1+u)^5, rounded down)"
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
    """Check and solve a compact system, with an optional ``(row, col, value)``, ``value != 0``."""
    lower, main, upper, rhs = (v.tolist() for v in (lower, main, upper, rhs))
    _check_system(lower, main, upper, rhs, entry)
    if entry is not None and abs(entry[0] - entry[1]) <= 1:  # inside the band: fold, one rounding
        row, col, value = entry
        if col == row:
            main[row] += value
        elif col < row:
            lower[col] += value
        else:
            upper[row] += value
        entry = None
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

    Thomas algorithm (Gaussian elimination without pivoting, O(N)). Only
    strictly row diagonally dominant matrices that pass the checks (a)–(c) of
    the module docstring are solved; for them every pivot is provably non-zero
    and the error bound there holds. Every other matrix, a nonsingular one
    included, raises ``ValueError``: a caller that needs such a system needs a
    solver of its own, not a wider contract here.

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
        Solution, shape (N,), with ``‖x̂ - x‖∞ ≤ E ‖x‖∞ + 2⁻¹⁰⁷⁴ (1/δ + 4κ + 2)``
        (module docstring). The inputs are not modified.

    Raises
    ------
    ValueError
        If an argument is complex (also inside an object array), non-numeric,
        not exactly representable in float64 or not one-dimensional, the
        lengths match neither convention or each other, a used coefficient is
        not finite, or a masked array has a masked entry; if a row is not
        strictly diagonally dominant, has a margin below 2⁻¹⁰²² or an absolute
        sum above the conservative limit ``max/(1+u)⁵`` (the message names the
        first such row); if ``‖A‖∞ / min margin`` does not pass the
        conservative cutoff below ``κ*``; or if a term of the a priori bound on
        the solution exceeds ``max/(1+u)⁵``. Each message names the check that
        failed and its cutoff.
    """
    return _solve(*_normalize_tridiagonal(a, b, c, d))


def solve_tridiagonal_with_entry(a, b, c, d, row, col, value):
    """Solve ``(A + value · e_row e_colᵀ) x = d`` for tri-diagonal ``A``.

    Dominance and the other checks are decided on the exact matrix with the
    entry. Inside the band the entry is then folded into its diagonal (one
    rounding) and the system is solved by Thomas. Outside it, two Thomas solves
    with one factorization give ``y = A⁻¹ d`` and ``z = A⁻¹ value·e_row`` and
    ``x = y - z · y[col] / (1 + z[col])`` (Sherman–Morrison, O(N)), with
    ``1 + z[col] > 0`` guaranteed. ``value == 0`` is the plain ``TDMA`` solve.
    The closed-loop matrices of ``StratifiedTankTDMA`` are strictly dominant
    when assembled in exact arithmetic; their rounded coefficients can still
    fail the checks at extreme inputs (see ``update_tank_temp``), and then the
    step raises instead of solving.

    Parameters
    ----------
    a, b, c, d : array_like
        Tri-diagonal system in either convention accepted by ``TDMA``.
    row, col : int
        0-based position of the extra coefficient, ``0 <= row, col < N``.
        Python and NumPy integers and integer-valued reals are accepted;
        fractional values, ``bool`` and NumPy durations are not.
    value : float
        Finite real value added to ``A[row, col]``, exactly representable in
        float64.

    Returns
    -------
    np.ndarray
        Solution vector, shape (N,), within the bound of the module docstring.
        The inputs are not modified.

    Raises
    ------
    ValueError
        As ``TDMA`` for the matrix with the entry, or if ``row``/``col`` are not
        integers in range or ``value`` is complex, not a scalar, not finite or
        not exactly representable in float64.
    """
    lower, main, upper, rhs = _normalize_tridiagonal(a, b, c, d)
    n = main.size
    row, col = _integer_value(row, "row"), _integer_value(col, "col")
    if not (0 <= row < n and 0 <= col < n):
        raise ValueError(
            f"extra coefficient position (row {_shown(row)}, col {_shown(col)}) lies outside a {n}x{n} matrix"
        )
    value = _real_array("extra coefficient value", value)
    if value.ndim != 0:
        raise ValueError(f"extra coefficient value must be a scalar, got shape {value.shape}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("extra coefficient value must be finite")
    return _solve(lower, main, upper, rhs, None if value == 0.0 else (row, col, value))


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
        raise ValueError(f"loop heat-capacity flow G_loop must be positive, got {_shown(G_loop)}")
    if in_idx == out_idx or not (0 <= in_idx < n and 0 <= out_idx < n):
        raise ValueError(
            f"loop nodes must be distinct indices in range({n}); got in={_shown(in_idx)}, out={_shown(out_idx)}"
        )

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
