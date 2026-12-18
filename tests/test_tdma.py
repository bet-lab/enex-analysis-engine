"""Tri-diagonal solver contracts: conventions, validation, strict dominance and the derived error bound."""

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest

from enex_analysis.tdma import TDMA, solve_tridiagonal_with_entry

# The constants of the module docstring, recomputed here from u = 2^-53 alone.
U = Fraction(1, 2**53)
MU2 = Fraction(1, 2**1074)  # 2^-1074, twice the subnormal rounding error


def gamma(k):
    return k * U / (1 - k * U)


ETA = 2 * (1 + U) ** 2 * gamma(4)
FINAL = U + (1 + U) * gamma(3)
KAPPA_LIMIT = (1 - FINAL) / (6 * ETA)  # E = (3ηκ + f) / (1 - 3ηκ) reaches 1 here


def dense(lower, main, upper, entry=None):
    """Exact dense matrix of a compact system (Fractions)."""
    n = len(main)
    m = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        m[i][i] = Fraction(main[i])
    for i in range(n - 1):
        m[i + 1][i] = Fraction(lower[i])
        m[i][i + 1] = Fraction(upper[i])
    if entry is not None:
        row, col, value = entry
        m[row][col] += Fraction(value)
    return m


def exact_solve(m, rhs):
    """Gaussian elimination in exact rational arithmetic."""
    n = len(m)
    a = [row[:] + [Fraction(r)] for row, r in zip(m, rhs, strict=True)]
    for k in range(n):
        p = next(i for i in range(k, n) if a[i][k] != 0)
        a[k], a[p] = a[p], a[k]
        for i in range(k + 1, n):
            f = a[i][k] / a[k][k]
            if f:
                a[i] = [x - f * y for x, y in zip(a[i], a[k], strict=True)]
    x = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        x[i] = (a[i][n] - sum(a[i][j] * x[j] for j in range(i + 1, n))) / a[i][i]
    return x


def norm_and_margin(m):
    """Exact ‖M‖∞ and smallest row margin δ."""
    sums = [sum(abs(v) for v in row) for row in m]
    margins = [2 * abs(row[i]) - s for i, (row, s) in enumerate(zip(m, sums, strict=True))]
    return max(sums), min(margins)


def bound_terms(m):
    norm, delta = norm_and_margin(m)
    kappa = norm / delta
    t = 3 * ETA * kappa
    return norm, delta, kappa, (t + FINAL) / (1 - t) if t < 1 else math.inf


def random_dominant(rng, n, decades, entry, margin_decades=(-12, 0)):
    """A strictly row-dominant compact system with mixed signs.

    Row scales differ by up to 1e4; inside a row the off-diagonals span ``decades``
    decades below the row scale, and the relative margin spans ``margin_decades``.
    """
    scale = 10.0 ** rng.uniform(-2, 2, n)

    def mag(rows):
        rows = np.asarray(rows, dtype=int)
        return rng.choice([-1.0, 1.0], rows.size) * scale[rows] * 10.0 ** rng.uniform(-decades, 0, rows.size)

    lower, upper = mag(np.arange(1, n)), mag(np.arange(n - 1))
    rhs = rng.choice([-1.0, 1.0], n) * 10.0 ** rng.uniform(-decades, decades, n)
    pos = None
    if entry and n >= 3:
        row = int(rng.choice([0, n - 1])) if n == 3 else int(rng.integers(n))
        col = int(rng.choice([j for j in range(n) if abs(j - row) > 1]))
        pos = (row, col, float(mag([row])[0]))
    off = np.zeros(n)
    off[1:] += np.abs(lower)
    off[:-1] += np.abs(upper)
    if pos is not None:
        off[pos[0]] += abs(pos[2])
    main = rng.choice([-1.0, 1.0], n) * (off + scale * 10.0 ** rng.uniform(*margin_decades, n))
    return lower, main, upper, rhs, pos


def solve(lower, main, upper, rhs, pos):
    if pos is None:
        return TDMA(lower, main, upper, rhs)
    return solve_tridiagonal_with_entry(lower, main, upper, rhs, *pos)


# ---------------------------------------------------------------------------
# Conventions and input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_padded_diagonals_match_compact_and_ignore_the_unused_slots(seed):
    """The sole production caller passes N entries, with unused boundary slots."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 9))
    lower, upper = rng.uniform(-2.0, 2.0, n - 1), rng.uniform(-2.0, 2.0, n - 1)
    main, rhs = np.full(n, 6.0), rng.uniform(-10.0, 10.0, n)
    padded = TDMA(np.r_[123.0, lower], main, np.r_[upper, -456.0], rhs)
    np.testing.assert_array_equal(padded, TDMA(lower, main, upper, rhs))
    np.testing.assert_allclose(padded, np.linalg.solve(np.diag(main) + np.diag(lower, -1) + np.diag(upper, 1), rhs))


def test_compact_diagonals_keep_every_coefficient():
    """The P20 example: N-1 off-diagonals keep every coefficient."""
    lower, main, upper, rhs = [-1.0, -2.0], [5.0, 6.0, 7.0], [-3.0, -4.0], [1.0, 2.0, 3.0]
    exact = exact_solve(dense(lower, main, upper), rhs)
    np.testing.assert_allclose(TDMA(lower, main, upper, rhs), [float(v) for v in exact], rtol=1e-15)


@pytest.mark.parametrize(
    ("n_lower", "n_upper"),
    [(3, 2), (2, 3), (1, 1), (4, 4), (2, 1)],
    ids=["padded-lower-compact-upper", "compact-lower-padded-upper", "too-short", "too-long", "mixed-short"],
)
def test_lengths_outside_both_conventions_raise(n_lower, n_upper):
    """Only both-compact (N-1) or both-padded (N) off-diagonals are accepted."""
    with pytest.raises(ValueError, match="off-diagonal"):
        TDMA(np.ones(n_lower), np.full(3, 5.0), np.ones(n_upper), np.ones(3))


def test_rhs_length_and_non_finite_inputs_raise():
    """d must match b, and NaN or inf coefficients are rejected."""
    with pytest.raises(ValueError, match="d"):
        TDMA(np.ones(2), np.full(3, 5.0), np.ones(2), np.ones(2))
    with pytest.raises(ValueError, match="finite"):
        TDMA(np.ones(2), np.array([5.0, np.nan, 5.0]), np.ones(2), np.ones(3))
    with pytest.raises(ValueError, match="finite"):
        solve_tridiagonal_with_entry(np.ones(2), np.full(3, 5.0), np.ones(2), np.ones(3), 0, 2, np.inf)


@pytest.mark.parametrize("lower", [np.array([]), np.array([9.0])], ids=["compact", "padded"])
def test_single_equation(lower):
    """N = 1 reduces to d / b in either convention, also with the entry on the diagonal."""
    upper = np.array([]) if lower.size == 0 else np.array([-7.0])
    np.testing.assert_array_equal(TDMA(lower, np.array([4.0]), upper, np.array([2.0])), [0.5])
    np.testing.assert_array_equal(solve_tridiagonal_with_entry(lower, [3.0], upper, [2.0], 0, 0, 1.0), [0.5])


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(([0.0, -1.0], [2.0, 2.0], [-1.0, 0.0], np.array([1 + 2j, 2 + 1j])), id="complex-rhs"),
        pytest.param(([0.0, -1.0], [2.0 + 0j, 2.0], [-1.0, 0.0], [1.0, 2.0]), id="complex-main"),
        pytest.param(([-1.0j], [2.0, 2.0], [-1.0], [1.0, 2.0]), id="complex-lower"),
    ],
)
def test_complex_coefficients_are_rejected(args):
    """Complex input used to lose its imaginary part with only a ComplexWarning."""
    with pytest.raises(ValueError, match="complex"):
        TDMA(*args)
    with pytest.raises(ValueError, match="complex"):
        solve_tridiagonal_with_entry(*args, 0, 0, 0.0)


@pytest.mark.parametrize("value", [1.0 + 1.0j, np.complex128(1.0), complex(1.0, 0.0), np.array(1.0 + 0j)])
def test_complex_extra_coefficient_is_rejected(value):
    """A complex value, even with zero imaginary part, is refused, not truncated."""
    with pytest.raises(ValueError, match="complex"):
        solve_tridiagonal_with_entry([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0], [1.0, 2.0, 3.0], 0, 2, value)


def test_column_vector_rhs_and_non_scalar_entry_are_rejected():
    """An (N, 1) right-hand side and an array-valued extra coefficient are refused."""
    with pytest.raises(ValueError, match="one-dimensional"):
        TDMA([-1.0], [2.0, 2.0], [-1.0], np.array([[1.0], [2.0]]))
    with pytest.raises(ValueError, match="scalar"):
        solve_tridiagonal_with_entry([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0], [1.0, 2.0, 3.0], 0, 2, [1.0])


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(np.array([np.complex128(2 + 3j)], dtype=object), id="numpy-complex-in-object-array"),
        pytest.param(np.array([2 + 3j], dtype=object), id="python-complex-in-object-array"),
        pytest.param([2 + 0j], id="python-complex-list"),
        pytest.param(np.array([np.complex64(2)]), id="complex64-zero-imaginary"),
    ],
)
def test_complex_values_in_any_container_are_rejected(value):
    """np.asarray(object array, dtype=float) used to keep 2.0 of 2+3j with only a ComplexWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="complex"):
            TDMA([], [1.0], [], value)
        with pytest.raises(ValueError, match="complex"):
            TDMA([], value, [], [1.0])


def test_non_numeric_coefficients_are_rejected():
    """Strings are not silently parsed as numbers."""
    with pytest.raises(ValueError, match="real numbers"):
        TDMA([], ["2"], [], [1.0])
    with pytest.raises(ValueError, match="real numbers"):
        TDMA([], np.array([2.0, "x"], dtype=object)[:1], [], np.array(["x"], dtype=object))


@pytest.mark.parametrize(("row", "col"), [(0.0, 2.0), (np.int64(0), np.int64(2))])
def test_integer_valued_positions_are_accepted(row, col):
    """Integral or integer-valued positions select the same coefficient."""
    args = ([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(
        solve_tridiagonal_with_entry(*args, row, col, 1.0), solve_tridiagonal_with_entry(*args, 0, 2, 1.0)
    )


@pytest.mark.parametrize(("row", "col"), [(0, 1.9), (True, 2), (0, 3), (-1, 1)])
def test_bad_positions_are_rejected(row, col):
    """Row 1.9 used to be truncated to row 1; bools and out-of-range positions are refused."""
    with pytest.raises(ValueError, match="integer|outside"):
        solve_tridiagonal_with_entry([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0], [1.0, 2.0, 3.0], row, col, 1.0)


def test_inputs_are_not_modified():
    lower, main, upper, rhs = np.array([1.0, 1.0]), np.full(3, 4.0), np.array([1.0, 1.0]), np.ones(3)
    copies = [v.copy() for v in (lower, main, upper, rhs)]
    solve_tridiagonal_with_entry(lower, main, upper, rhs, 1, 1, 2.0)
    solve_tridiagonal_with_entry(lower, main, upper, rhs, 0, 2, 1.0)
    for v, w in zip((lower, main, upper, rhs), copies, strict=True):
        np.testing.assert_array_equal(v, w)


# ---------------------------------------------------------------------------
# Exact oracle: the computed solution lies within the documented bound
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry", [False, True], ids=["band", "off-band-entry"])
@pytest.mark.parametrize("decades", [0, 6, 30])
@pytest.mark.parametrize("seed", range(20))
def test_solution_is_within_the_derived_forward_error_bound(seed, decades, entry):
    """‖x̂ - x‖∞ ≤ E ‖x‖∞ against the exact rational solution; accepted iff E < 1."""
    rng = np.random.default_rng(1000 * seed + decades + entry)
    n = int(rng.integers(1, 13))
    lower, main, upper, rhs, pos = random_dominant(rng, n, decades, entry)
    m = dense(lower, main, upper, pos)
    _, _, _, bound = bound_terms(m)
    if bound >= 1:
        with pytest.raises(ValueError, match="no digit"):
            solve(lower, main, upper, rhs, pos)
        return
    x = exact_solve(m, rhs)
    computed = solve(lower, main, upper, rhs, pos)
    error = max(abs(Fraction(float(c)) - e) for c, e in zip(computed, x, strict=True))
    assert error <= bound * max(abs(e) for e in x)


@pytest.mark.parametrize("seed", range(5))
def test_subnormal_intermediates_stay_within_the_documented_absolute_term(seed):
    """Coefficients near 1e-300 and d near 1e-315 put products in the subnormal range.

    The error then exceeds the normal-range bound E ‖x‖∞ and is covered by the
    absolute term 2^-1074 (1 + (1 + 3‖M‖∞)(1 + 4X)/δ) of the module docstring.
    """
    rng = np.random.default_rng(seed)
    n = 8
    lower, upper = rng.choice([-1e-300, 1e-300], n - 1), rng.choice([-1e-300, 1e-300], n - 1)
    main = rng.choice([-4e-300, 4e-300], n)
    pos = (0, n - 1, -1e-300)
    rhs = rng.uniform(-1.0, 1.0, n) * 1e-315
    m = dense(lower, main, upper, pos)
    norm, delta, kappa, relative = bound_terms(m)
    computed = solve_tridiagonal_with_entry(lower, main, upper, rhs, *pos)
    x = exact_solve(m, rhs)
    error = max(abs(Fraction(float(c)) - e) for c, e in zip(computed, x, strict=True))
    big_x = (max(abs(Fraction(float(c))) for c in computed) + MU2) / (1 - FINAL)
    bound = (3 * ETA * kappa + FINAL) * big_x + MU2 * (1 + (1 + 3 * norm) * (1 + 4 * big_x) / delta)
    assert error > relative * max(abs(e) for e in x)  # outside the normal-range bound
    assert error <= bound


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("main", "row"),
    [([4.0, 2.0, 4.0], 1), ([4.0, 1.0, 1.0], 1), ([1.0, 4.0, 4.0], 0), ([4.0, 4.0, -0.5], 2)],
    ids=["equal-margin", "negative-margins-first-named", "first-row", "last-row-negative-diagonal"],
)
def test_rows_that_are_not_strictly_dominant_are_rejected_by_name(main, row):
    with pytest.raises(ValueError, match=rf"row {row} of the matrix is not strictly diagonally dominant"):
        TDMA([1.0, 1.0], main, [1.0, 1.0], [1.0, 2.0, 3.0])


def test_entry_that_breaks_dominance_of_a_dominant_band_is_rejected():
    """The band is dominant; the entry at (0, 2) uses up row 0's margin exactly."""
    args = ([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0], [1.0, 2.0, 3.0])
    TDMA(*args)
    for value in (3.0, -3.0, 5.0):
        with pytest.raises(ValueError, match="row 0 of the matrix"):
            solve_tridiagonal_with_entry(*args, 0, 2, value)
    with pytest.raises(ValueError, match="row 2 of the matrix"):
        solve_tridiagonal_with_entry(*args, 2, 0, -3.0)
    with pytest.raises(ValueError, match="row 1 of the matrix"):
        solve_tridiagonal_with_entry(*args, 1, 1, -2.0)  # folded into the diagonal: 2 = 1 + 1


def test_overflowing_row_sum_is_rejected():
    with pytest.raises(ValueError, match="row 1 .*too large"):
        TDMA([1e308], [4.0, 1.7e308], [1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="row 0 .*too large"):
        solve_tridiagonal_with_entry([1.0], [1.7e308, 4.0], [1.0], [1.0, 1.0], 0, 0, 1.7e308)


@pytest.mark.parametrize("factor", [0.5, 0.9, 0.95, 1.05, 1.1, 2.0])
def test_relative_error_bound_rejects_exactly_when_it_reaches_one(factor):
    """[[1, 1 - t], [0, 1]] has κ = (2 - t)/t; it is accepted iff (3ηκ + f)/(1 - 3ηκ) < 1."""
    t = 2.0 / (factor * float(KAPPA_LIMIT) + 1.0)
    upper = 1.0 - t
    m = dense([0.0], [1.0, 1.0], [upper])
    _, _, kappa, bound = bound_terms(m)
    assert (kappa < KAPPA_LIMIT) == (factor < 1)
    if bound < 1:
        np.testing.assert_allclose(TDMA([0.0], [1.0, 1.0], [upper], [1.0, 1.0]), [1.0 - upper, 1.0])
    else:
        with pytest.raises(ValueError, match="no digit of the solution would be guaranteed"):
            TDMA([0.0], [1.0, 1.0], [upper], [1.0, 1.0])


def test_a_priori_solution_bound_rejects_exactly_where_it_overflows():
    """For b = 1, N = 1: bound = 2(1+u)^3 · max(2D, 2D) must stay finite."""
    limit = Fraction(np.finfo(float).max) / (4 * (1 + U) ** 3)
    below = math.nextafter(float(limit), 0.0)
    while Fraction(below) * 4 * (1 + U) ** 3 > Fraction(np.finfo(float).max):
        below = math.nextafter(below, 0.0)
    np.testing.assert_array_equal(TDMA([], [1.0], [], [below]), [below])
    above = 1.01 * below
    with pytest.raises(ValueError, match="overflows"):
        TDMA([], [1.0], [], [above])
    with pytest.raises(ValueError, match="overflows"):
        TDMA([], [0.5], [], [1e308])  # the solution itself would be 2e308
    with pytest.raises(ValueError, match="overflows"):
        TDMA([], [1e-310], [], [1e-1])  # subnormal margin: x = 1e309


def test_off_band_solve_includes_the_norm_in_the_overflow_bound():
    """The z solve's intermediates are bounded by ‖M‖∞ itself."""
    args = ([1e307, 1e307], [1.5e308, 1.5e308, 1.5e308], [1e307, 1e307], [1.0, 1.0, 1.0])
    TDMA(*args)
    with pytest.raises(ValueError, match="overflows"):
        solve_tridiagonal_with_entry(*args, 2, 0, 1e307)


# ---------------------------------------------------------------------------
# Edge cases of the extra coefficient
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("row", "col"), [(1, 1), (1, 0), (1, 2), (0, 0), (0, 1), (3, 2), (3, 3)])
def test_in_band_entry_is_folded_into_the_right_slot(row, col):
    lower, main, upper, rhs = [1.0, -2.0, 0.5], [6.0, 7.0, -8.0, 5.0], [-1.0, 2.0, 1.5], [1.0, -2.0, 3.0, 4.0]
    m = dense(lower, main, upper, (row, col, 0.75))
    x = exact_solve(m, rhs)
    computed = solve_tridiagonal_with_entry(lower, main, upper, rhs, row, col, 0.75)
    _, _, _, bound = bound_terms(m)
    assert max(abs(Fraction(float(c)) - e) for c, e in zip(computed, x, strict=True)) <= bound * max(map(abs, x))
    padded = solve_tridiagonal_with_entry([9.0, *lower], main, [*upper, 9.0], rhs, row, col, 0.75)
    np.testing.assert_array_equal(padded, computed)


@pytest.mark.parametrize(
    ("row", "col"), [(0, 3), (3, 0), (0, 2), (3, 1)], ids=["first-last", "last-first", "first", "last"]
)
def test_entry_in_the_first_or_last_row(row, col):
    lower, main, upper, rhs = [1.0, -2.0, 0.5], [6.0, 7.0, -8.0, 5.0], [-1.0, 2.0, 1.5], [1.0, -2.0, 3.0, 4.0]
    m = dense(lower, main, upper, (row, col, -2.5))
    x = exact_solve(m, rhs)
    computed = solve_tridiagonal_with_entry(lower, main, upper, rhs, row, col, -2.5)
    _, _, _, bound = bound_terms(m)
    assert max(abs(Fraction(float(c)) - e) for c, e in zip(computed, x, strict=True)) <= bound * max(map(abs, x))


def test_zero_entry_equals_the_plain_solve():
    args = ([1.0, -2.0, 0.5], [6.0, 7.0, -8.0, 5.0], [-1.0, 2.0, 1.5], [1.0, -2.0, 3.0, 4.0])
    for row, col in ((0, 3), (2, 0), (1, 1), (1, 2)):
        np.testing.assert_array_equal(solve_tridiagonal_with_entry(*args, row, col, 0.0), TDMA(*args))
