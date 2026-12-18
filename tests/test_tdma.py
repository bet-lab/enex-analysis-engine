"""Tri-diagonal solver contracts: conventions, validation, strict dominance and the derived error bound."""

import math
import sys
import warnings
from fractions import Fraction

import numpy as np
import pytest

from enex_analysis.tdma import TDMA, _add_loop_advection_terms, solve_tridiagonal_with_entry

# The constants of the module docstring, recomputed here from u = 2^-53 alone.
U = Fraction(1, 2**53)
MU2 = Fraction(1, 2**1074)  # 2^-1074, twice the subnormal rounding error
TINY = 2.0**-1022  # smallest normal float: the least accepted row margin
MAX = Fraction(sys.float_info.max)


def gamma(k):
    return k * U / (1 - k * U)


def round_down(q):
    x = float(q)
    return x if Fraction(x) <= q else math.nextafter(x, 0.0)


ETA = 2 * (1 + U) ** 2 * gamma(4)
FINAL = U + (1 + U) * gamma(3)
KAPPA_LIMIT = (1 - FINAL) / (6 * ETA)  # E = (3ηκ + f) / (1 - 3ηκ) reaches 1 here
# The solver compares rounded quantities with these limits (module docstring, "Checks").
KAPPA_MAX = round_down(KAPPA_LIMIT / (1 + U) ** 3)
BOUND_MAX = round_down(MAX / (1 + U) ** 5)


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


def check_guarantee(lower, main, upper, rhs, pos):
    """Call the solver and check the module docstring's statement against exact arithmetic.

    Accepted: conditions (a)–(c) hold for the exact matrix, the result is finite and
    ‖x̂ - x‖∞ ≤ E ‖x‖∞ + 2⁻¹⁰⁷⁴ (1/δ + 4κ + 2). Rejected: some condition fails, or the
    system lies within the rounding allowance of a limit. Returns True if accepted.
    """
    m = dense(lower, main, upper, pos)
    sums = [sum(abs(v) for v in row) for row in m]
    margins = [2 * abs(row[i]) - s for i, (row, s) in enumerate(zip(m, sums, strict=True))]
    norm, delta, big = max(sums), min(margins), max(abs(Fraction(v)) for v in rhs)
    kappa = norm / delta if delta > 0 else math.inf
    dominant = delta >= TINY
    terms = max(2 * (1 + kappa) * big, 3 * big / delta, norm) if dominant else math.inf
    try:
        computed = solve(lower, main, upper, rhs, pos)
    except ValueError:
        clearly_acceptable = dominant and kappa * (1 + U) ** 3 < KAPPA_MAX and terms * (1 + U) ** 5 <= BOUND_MAX
        assert not clearly_acceptable
        return False
    assert dominant and kappa < KAPPA_LIMIT
    assert max(2 * (1 + kappa) * big, 3 * big / delta, (1 + U) ** 2 * norm) <= MAX
    assert all(math.isfinite(v) for v in computed)
    t = 3 * ETA * kappa
    e = (t + FINAL) / (1 - t)
    x = exact_solve(m, rhs)
    error = max(abs(Fraction(float(c)) - v) for c, v in zip(computed, x, strict=True))
    assert error <= e * max(abs(v) for v in x) + MU2 * (1 / delta + 4 * kappa + 2)
    return True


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
    for pad in (np.nan, np.inf, -np.inf):  # unused slots are ignored, whatever they hold
        np.testing.assert_array_equal(TDMA(np.r_[pad, lower], main, np.r_[upper, pad], rhs), padded)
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


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(([0.0, -1.0], [2.0, 2.0], [-1.0, 0.0], np.array([True, False])), id="bool-dtype-rhs"),
        pytest.param(([0.0, -1.0], [2.0, 2.0], [-1.0, 0.0], [True, 2.0]), id="python-bool-in-list"),
        pytest.param(([0.0, -1.0], [2.0, 2.0], [-1.0, 0.0], [np.True_, 2.0]), id="numpy-bool-in-list"),
        pytest.param(([], np.array([True], dtype=object), [], [1.0]), id="bool-in-object-array"),
    ],
)
def test_boolean_coefficients_are_rejected(args):
    """A boolean is not a real number, whatever container holds it."""
    with pytest.raises(ValueError, match="real numbers"):
        TDMA(*args)
    with pytest.raises(ValueError, match="real numbers"):
        solve_tridiagonal_with_entry(*args, 0, 0, 0.0)


@pytest.mark.parametrize("value", [True, np.True_, np.array(True), np.array(False, dtype=object)])
def test_boolean_extra_coefficient_is_rejected(value):
    with pytest.raises(ValueError, match="real numbers"):
        solve_tridiagonal_with_entry([0.0], [2.0, 2.0], [0.0], [1.0, 1.0], 0, 1, value)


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


@pytest.mark.parametrize(
    ("row", "col"),
    [
        (0, 1.9),
        (True, 2),
        (0, 3),
        (-1, 1),
        (Fraction(3, 2), 2),
        (np.timedelta64(1, "ns"), 2),
        (np.timedelta64(1, "D"), 2),
        (0, np.datetime64(2, "D")),
        (0, np.inf),
        (0, "2"),
    ],
)
def test_bad_positions_are_rejected(row, col):
    """Row 1.9 used to be truncated to row 1; a NumPy duration counted as an integer.

    Integrality is tested in the value's own type, so Fraction(3, 2) is a ValueError
    rather than a TypeError from np.isfinite; bools and out-of-range positions are refused.
    """
    with pytest.raises(ValueError, match="integer|outside"):
        solve_tridiagonal_with_entry([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0], [1.0, 2.0, 3.0], row, col, 1.0)


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(([], [2**53 + 3], [], [3.0], 0, 0, -(2.0**53)), id="scalar-cancellation"),
        pytest.param(([0.0], [2**53 + 3, 4.0], [3.0], [3.0, 4.0], 0, 0, -(2.0**53)), id="non-dominant-after-rounding"),
        pytest.param(([], np.array([2**53 + 1], dtype=np.int64), [], [1.0], 0, 0, 0.0), id="int64"),
        pytest.param(([], np.array([2**64 - 1], dtype=np.uint64), [], [1.0], 0, 0, 0.0), id="uint64"),
        pytest.param(([], [1.0], [], [Fraction(1, 3)], 0, 0, 0.0), id="fraction-rhs"),
        pytest.param(([], [10**400], [], [1.0], 0, 0, 0.0), id="int-beyond-float"),
        pytest.param(([], [4.0], [], [1.0], 0, 0, 2**53 + 1), id="entry-value"),
        pytest.param(([], [4.0], [], [1.0], 0, 0, np.int64(2**53 + 1)), id="numpy-int-entry-value"),
    ],
)
def test_values_that_float64_would_round_are_rejected(args):
    """2**53 + 3 became 2**53 + 4 before the cancellation: x = 0.75 instead of 1 (κ = 1).

    Every input must convert to float64 exactly; the check runs on the original
    values, before NumPy picks a common dtype for a list.
    """
    with pytest.raises(ValueError, match="cannot represent exactly"):
        solve_tridiagonal_with_entry(*args)


def test_exact_conversions_are_accepted():
    """float16/32 upcasts, large exact integers and exact fractions solve unchanged."""
    expected = TDMA([1.0], [4.0, 4.0], [1.0], [5.0, 5.0])
    for b in (np.array([4, 4], dtype=np.float16), np.array([4, 4], dtype=np.float32), [4, np.int64(4)]):
        np.testing.assert_array_equal(TDMA([1.0], b, [1.0], [5.0, 5.0]), expected)
    np.testing.assert_array_equal(TDMA([], [2**60], [], [2**61]), [2.0])
    np.testing.assert_array_equal(TDMA([], [Fraction(1, 2)], [], [Fraction(3, 4)]), [1.5])
    if np.finfo(np.longdouble).nmant > 52:  # an extended long double that rounds to float64
        with pytest.raises(ValueError, match="cannot represent exactly"):
            TDMA([], [np.nextafter(np.longdouble(4), np.longdouble(5))], [], [1.0])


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
    _, _, kappa, bound = bound_terms(m)
    if bound >= 1:
        with pytest.raises(ValueError, match="conservative cutoff"):
            solve(lower, main, upper, rhs, pos)
        return
    x = exact_solve(m, rhs)
    computed = solve(lower, main, upper, rhs, pos)
    error = max(abs(Fraction(float(c)) - e) for c, e in zip(computed, x, strict=True))
    assert error <= bound * max(abs(e) for e in x)
    assert check_guarantee(lower, main, upper, rhs, pos) == (kappa * (1 + U) ** 3 < KAPPA_MAX)


@pytest.mark.parametrize(
    ("scale", "rhs_unit"),
    [
        (1.0, 1.0),
        (2.0**-1020, 2.0**-1074),  # subnormal results and intermediates, margins ≥ 2^-1020
        (2.0**-1022, 2.0**-1074),  # margins from exactly 2^-1022 upwards
        (2.0**-1023, 2.0**-1074),  # some margins below 2^-1022: rejected
        (2.0**-1000, 1e-300),
        (1e298, 2.0**-1074),
    ],
)
def test_statement_holds_for_small_integer_systems_down_to_the_subnormal_range(scale, rhs_unit):
    """Integer multiples of ``scale``, N = 1–7, entries on and off the band, every sign.

    Each call is checked against the module docstring with ``check_guarantee``,
    including the absolute term for subnormal results and the rejection of
    margins below 2^-1022.
    """
    rng = np.random.default_rng(int(abs(math.log2(scale))) + 7)
    accepted = 0
    for case in range(250):
        n = int(rng.integers(1, 8))
        lower = [float(k) * scale for k in rng.integers(-13, 14, n - 1)]
        upper = [float(k) * scale for k in rng.integers(-13, 14, n - 1)]
        rhs = [float(k) * rhs_unit for k in rng.integers(-32, 33, n)]
        pos = None
        if case % 3 and n > 1:
            row = int(rng.integers(n))
            far = [j for j in range(n) if abs(j - row) > 1]
            col = int(rng.choice(far)) if case % 3 == 2 and far else min(n - 1, max(0, row + int(rng.integers(-1, 2))))
            pos = (row, col, float(rng.integers(-6, 7)) * scale)
        m = dense(lower, [0.0] * n, upper, pos)
        main = [
            float(rng.choice([-1, 1]))
            * (sum(abs(m[i][j]) for j in range(n)) / Fraction(scale) + int(rng.integers(0, 4)))
            for i in range(n)
        ]
        main = [float(v) * scale for v in main]
        accepted += check_guarantee(lower, main, upper, rhs, pos)
    assert accepted > (0 if scale < TINY else 50)


@pytest.mark.parametrize("seed", range(5))
def test_subnormal_intermediates_stay_within_the_documented_absolute_term(seed):
    """Coefficients near 1e-300 and d near 1e-315 put products in the subnormal range.

    The error then exceeds the normal-range bound E ‖x‖∞ and is covered by the
    absolute term 2^-1074 (1/δ + 4κ + 2) of the module docstring.
    """
    rng = np.random.default_rng(seed)
    n = 8
    lower, upper = rng.choice([-1e-300, 1e-300], n - 1), rng.choice([-1e-300, 1e-300], n - 1)
    main = rng.choice([-4e-300, 4e-300], n)
    pos = (0, n - 1, -1e-300)
    rhs = rng.uniform(-1.0, 1.0, n) * 1e-315
    m = dense(lower, main, upper, pos)
    _, _, _, relative = bound_terms(m)
    computed = solve_tridiagonal_with_entry(lower, main, upper, rhs, *pos)
    x = exact_solve(m, rhs)
    error = max(abs(Fraction(float(c)) - e) for c, e in zip(computed, x, strict=True))
    assert error > relative * max(abs(e) for e in x)  # outside the normal-range bound
    assert check_guarantee(lower, main, upper, rhs, pos)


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


@pytest.mark.parametrize(
    ("args", "match"),
    [
        # Diagonal slot: exact margins [2^-54, 0]; folding 1 + 2^-54 = 1 first named row 0.
        pytest.param(([1.0], [1.0, 1.0], [1.0], [1.0, 1.0], 0, 0, 2.0**-54), "row 1 of the matrix is not", id="diag"),
        # Upper slot: |1 - 2^-55| leaves margin 2^-55 > 0; folded it read 0. κ is huge instead.
        pytest.param(([0.0], [1.0, 1.0], [1.0], [1.0, 1.0], 0, 1, -(2.0**-55)), "conservative cutoff", id="upper"),
        pytest.param(([1.0], [1.0, 1.0], [0.0], [1.0, 1.0], 1, 0, -(2.0**-55)), "conservative cutoff", id="lower"),
        # Diagonal slot: |1 - 2^-53 + 3·2^-55| = 1 - 2^-55 < |L| + |U| = 1 - 2^-56; folded it read 1.
        pytest.param(
            ([7 * 2.0**-56, 0.0], [1.0, 1.0 - 2.0**-53, 1.0], [0.0, 1.0 - 2.0**-53], [1.0] * 3, 1, 1, 3 * 2.0**-55),
            "row 1 of the matrix is not",
            id="diag-rounds-up",
        ),
        # Exact κ = 1.88139932213910e14 > κ*, E = 1.0052: was accepted after folding.
        pytest.param(
            ([0.0], [1.0, 1.0], [1.0 - 96 * 2.0**-53], [1.0, 1.0], 0, 0, -(2.0**-55)),
            "conservative cutoff",
            id="above-limit",
        ),
        # Exact margin 2^-54 with rows summed one coefficient at a time it rounded to 0.
        pytest.param(
            ([0.5, 0.0], [1.0, 1.0, 1.0], [0.0, math.nextafter(0.5, 0.0)], [1.0] * 3, 0, 0, 0.0),
            "conservative cutoff",
            id="fsum",
        ),
    ],
)
def test_dominance_is_decided_on_the_exact_matrix_with_the_entry(args, match):
    """The entry's cell enters as two exact signed pieces, so rounding cannot move the decision."""
    with pytest.raises(ValueError, match=match):
        solve_tridiagonal_with_entry(*args)


def test_exact_matrix_just_below_the_limit_is_accepted():
    """E = 0.9999999999999918 exactly: rejected when the entry was folded before the check."""
    args = ([0.0], [1.0, 1.0], [1.0 - 95 * 2.0**-53], [1.0, 1.0], 0, 0, 2.0**-53)
    assert bound_terms(dense(*args[:3], args[4:]))[-1] < 1
    assert check_guarantee(*args[:4], args[4:])


def test_signed_pieces_cannot_overflow_inside_fsum():
    """|(-1.5e308) + 1.4e308| = 1e307: summed in another order the pieces overflow."""
    args = ([0.0], [1e308, 1e308], [-1.5e308], [1.0, 1.0], 0, 1, 1.4e308)
    assert check_guarantee(*args[:4], args[4:])


def test_overflowing_row_sum_is_rejected():
    with pytest.raises(ValueError, match="row 1 .*too large"):
        TDMA([1e308], [4.0, 1.7e308], [1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="row 0 .*too large"):
        solve_tridiagonal_with_entry([1.0], [1.7e308, 4.0], [1.0], [1.0, 1.0], 0, 0, 1.7e308)


def test_row_sum_limit_neighbours():
    """A row sum up to max/(1+u)^5 is solved, the next float is too large ((1+u)²‖M‖∞ in Γ)."""
    assert check_guarantee([], [BOUND_MAX], [], [1.0], None)
    with pytest.raises(ValueError, match="row 0 .*too large"):
        TDMA([], [math.nextafter(BOUND_MAX, math.inf)], [], [1.0])
    assert (1 + U) ** 2 * Fraction(BOUND_MAX) <= MAX


def test_margin_limit_neighbours():
    """Margins from 2^-1022 (the smallest normal float) are solved; below, rejected by row."""
    np.testing.assert_array_equal(TDMA([], [TINY], [], [TINY]), [1.0])
    np.testing.assert_array_equal(TDMA([0.0], [3 * TINY, -TINY], [0.0], [3 * TINY, TINY]), [1.0, -1.0])
    with pytest.raises(ValueError, match="row 1 of the matrix has margin .* below 2\\^-1022"):
        TDMA([0.0], [3 * TINY, math.nextafter(TINY, 0.0)], [0.0], [1.0, TINY])
    with pytest.raises(ValueError, match="row 0 of the matrix has margin"):
        TDMA([0.0], [2.0**-1021, 2.0**-1021], [3 * 2.0**-1023], [1.0, 1.0])  # normal data, margin 2^-1023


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
        with pytest.raises(ValueError, match="conservative cutoff"):
            TDMA([0.0], [1.0, 1.0], [upper], [1.0, 1.0])


def test_condition_limit_neighbours():
    """diag(1, k) has κ = k exactly. Accepted iff k < κ*/(1+u)³, rounded down; never at or above κ*.

    The rounded comparison can reject the few floats in [κ*/(1+u)³, κ*); with u
    rounding 1 + u to 1 it used to accept κ* + 0.0104.
    """
    assert KAPPA_MAX < KAPPA_LIMIT < Fraction(math.nextafter(KAPPA_MAX, math.inf)) * (1 + U) ** 3
    below = math.nextafter(KAPPA_MAX, 0.0)
    assert check_guarantee([0.0], [1.0, below], [0.0], [1.0, 1.0], None)
    first_above = math.nextafter(float(KAPPA_LIMIT), math.inf)
    for k in (KAPPA_MAX, math.nextafter(KAPPA_MAX, math.inf), float(KAPPA_LIMIT), first_above):
        with pytest.raises(ValueError, match="conservative cutoff"):
            TDMA([0.0], [1.0, k], [0.0], [1.0, 1.0])


def test_solution_bound_limit_neighbours():
    """b = 1, N = 1: Γ = 4D, compared as fl(4D) ≤ max/(1+u)⁵; b = 2^-10 makes 3D/δ the term."""
    limit = BOUND_MAX / 4.0
    np.testing.assert_array_equal(TDMA([], [1.0], [], [limit]), [limit])
    for d in (math.nextafter(limit, math.inf), np.finfo(float).max / 4):
        with pytest.raises(ValueError, match="right-hand side is too large"):
            TDMA([], [1.0], [], [d])
    b = 2.0**-10
    d = round_down(Fraction(BOUND_MAX) / 3 * Fraction(b))
    while 3.0 * (d / b) > BOUND_MAX:
        d = math.nextafter(d, 0.0)
    assert check_guarantee([], [b], [], [d], None)
    with pytest.raises(ValueError, match="right-hand side is too large"):
        TDMA([], [b], [], [math.nextafter(d, math.inf)])
    with pytest.raises(ValueError, match="right-hand side is too large"):
        TDMA([], [0.5], [], [1e308])  # the solution itself would be 2e308


def test_large_coefficients_need_no_room_for_a_correction():
    """Row sums near max are fine for the pivots and for z: no norm multiple in Γ."""
    args = ([1e307, 1e307], [1.5e308, 1.5e308, 1.5e308], [1e307, 1e307], [1.0, 1.0, 1.0])
    assert check_guarantee(*args, None)
    assert check_guarantee(*args, (2, 0, 1e307))
    big = ([0.0, 0.0], [1e308] * 3, [0.0, 0.0], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(solve_tridiagonal_with_entry(*big, 0, 2, 0.0), TDMA(*big))
    assert check_guarantee(*big, (0, 2, 1e-300))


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


# ---------------------------------------------------------------------------
# Fourth review: masked arrays, conservative-guard diagnostics, pinned checks
# ---------------------------------------------------------------------------

MASK_ARGS = {"a": [0.0], "b": [1.0, 1.0], "c": [0.0], "d": [1.0, 2.0]}


@pytest.mark.parametrize("name", "abcd")
def test_masked_coefficients_are_rejected_by_name(name):
    """A masked entry used to become None and leak TypeError from abs(); it has no value to solve with."""
    args = dict(MASK_ARGS)
    args[name] = np.ma.array(args[name], mask=[i == len(args[name]) - 1 for i in range(len(args[name]))])
    with pytest.raises(ValueError, match=rf"TDMA argument {name} .*mask"):
        TDMA(*args.values())
    with pytest.raises(ValueError, match=rf"TDMA argument {name} .*mask"):
        solve_tridiagonal_with_entry(*args.values(), 0, 0, 0.0)


def test_masked_extra_coefficient_is_rejected_by_name():
    with pytest.raises(ValueError, match="extra coefficient value .*mask"):
        solve_tridiagonal_with_entry([0.0], [2.0, 2.0], [0.0], [1.0, 1.0], 0, 1, np.ma.masked)


@pytest.mark.parametrize("mask", [None, [(True, False), (False, False)]], ids=["unmasked", "masked"])
def test_structured_masked_array_is_not_real(mask):
    """A structured masked array used to leak TypeError from np.ma.is_masked; it is refused by name."""
    d = np.ma.array([(1.0, 2.0), (3.0, 4.0)], dtype=[("x", float), ("y", float)], mask=mask)
    with pytest.raises(ValueError, match="TDMA argument d must hold real numbers"):
        TDMA([0.0], [1.0, 1.0], [0.0], d)
    with pytest.raises(ValueError, match="extra coefficient value must hold real numbers"):
        solve_tridiagonal_with_entry([0.0], [1.0, 1.0], [0.0], [1.0, 1.0], 0, 1, d[0:1].reshape(()))


def test_masked_array_without_masked_entries_is_an_array():
    d = np.ma.array([1.0, 2.0], mask=[False, False])
    np.testing.assert_array_equal(TDMA([0.0], [1.0, 1.0], [0.0], d), [1.0, 2.0])


def test_padding_skips_value_checks_only_after_type_checks():
    """NaN and inf pads are never read; a string pad is still not a real number."""
    np.testing.assert_array_equal(TDMA([np.nan, 0.0], [1.0, 1.0], [0.0, np.inf], [1.0, 2.0]), [1.0, 2.0])
    with pytest.raises(ValueError, match="TDMA argument a must hold real numbers"):
        TDMA(["ignored", 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0])


def error_message(func, *args):
    with pytest.raises(ValueError) as info:
        func(*args)
    return str(info.value)


def test_row_sum_guard_names_its_conservative_limit():
    """b = max, d = 0: the row sum is max exactly, it does not overflow; only the guard max/(1+u)^5 fails."""
    message = error_message(TDMA, [], [sys.float_info.max], [], [0.0])
    assert "row 0" in message and repr(BOUND_MAX) in message and "conservative" in message
    assert "overflow" not in message
    # The row limit protects only the norm term of Γ; the right-hand-side terms have their own check.
    assert "which keeps the norm term (1+u)^2 ||M||inf of the a priori bound Gamma representable" in message
    assert "the terms with the right-hand side are checked separately" in message
    assert "every term" not in message


def test_row_sum_guard_reports_an_actual_overflow():
    message = error_message(TDMA, [1.7e308], [4.0, 1.7e308], [1.0], [1.0, 1.0])
    assert "row 1" in message and "overflows" in message and repr(BOUND_MAX) in message


def test_solution_guard_names_the_failing_term_and_its_limit():
    """b = 1, d = max/4: Γ = 2(1 + κ)D = max exactly; only the allowance (1+u)^5 fails."""
    message = error_message(TDMA, [], [1.0], [], [sys.float_info.max / 4])
    assert "2(1+kappa)D" in message and repr(sys.float_info.max) in message and repr(BOUND_MAX) in message
    assert "overflow" not in message
    message = error_message(TDMA, [], [2.0**-10], [], [1e306])
    assert "3D/delta = inf" in message and "(its floating evaluation overflows)" in message
    assert repr(BOUND_MAX) in message


def test_rhs_guard_is_conservative_and_says_only_the_floating_evaluation_overflows():
    """diag(1.1, 2), d = [3.1894555618524956e307, 0]: the exact 2(1 + κ)D is 0.42 ulp below the largest float.

    Its floating evaluation overflows and the system is refused (the guard is
    conservative); the message must not claim that the bound itself overflows.
    """
    d = 3.1894555618524956e307
    kappa = Fraction(2.0) / Fraction(1.1)  # ||M||inf / min margin, exactly
    exact = 2 * (1 + kappa) * Fraction(d)
    assert exact < Fraction(sys.float_info.max) and 2.0 * (1.0 + 2.0 / 1.1) * d == math.inf
    message = error_message(TDMA, [0.0], [1.1, 2.0], [0.0], [d, 0.0])
    assert f"2(1+kappa)D = inf with D = ||d||inf = {d!r} (its floating evaluation overflows)" in message
    assert "(it overflows)" not in message


def test_condition_guard_does_not_claim_the_bound_reaches_one():
    """diag(1, 187649984473770.44) has E = 0.9999999999999998 < 1; it fails the rounded cutoff only."""
    k = 187649984473770.44
    assert bound_terms(dense([0.0], [1.0, k], [0.0]))[-1] < 1
    message = error_message(TDMA, [0.0], [1.0, k], [0.0], [1.0, 1.0])
    assert "conservative cutoff" in message and repr(KAPPA_MAX) in message
    assert "reaches" not in message


def test_row_sum_guard_is_one_correctly_rounded_sum():
    """B + 2t, t = 0.375 ulp(B), rounds to B + ulp(B) > limit; added one term at a time it stays at B.

    ``(b + t) + t`` is the naive sequential sum; the built-in ``sum`` of floats is
    compensated from CPython 3.12 on and would agree with ``fsum`` there.
    """
    b = BOUND_MAX
    t = 0.375 * math.ulp(b)
    assert (b + t) + t == b and math.fsum([b, t, t]) > b
    with pytest.raises(ValueError, match="row 1 .*too large"):
        TDMA([t, 0.0], [b, b, b], [0.0, t], [1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    "value", [np.timedelta64(3, "ns"), np.timedelta64(3, "D"), np.timedelta64("NaT", "ns")], ids=["ns", "days", "NaT"]
)
def test_durations_are_not_coefficients(value):
    """np.timedelta64(3, 'ns') is a NumPy integer; inside an object list it used to be read as 3."""
    with pytest.raises(ValueError, match="TDMA argument b must hold real numbers"):
        TDMA([], [value], [], [3.0])


def test_two_dimensional_main_diagonal_is_rejected_by_name():
    with pytest.raises(ValueError, match="TDMA argument b must be one-dimensional"):
        TDMA([], [[2.0]], [], [1.0])


def test_non_finite_lower_diagonal_is_rejected_by_name():
    """A used NaN in a is a bad argument, not a row whose sum overflows."""
    with pytest.raises(ValueError, match="TDMA argument a contains non-finite coefficients"):
        TDMA([np.nan], [1.0, 1.0], [0.0], [1.0, 1.0])


def test_an_integer_too_long_to_display_is_refused_by_name():
    """10**5000 exceeds Python's int-to-str digit limit: the message names ``b`` and the size in bits."""
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)  # CPython's default, whatever the environment set
    try:
        with pytest.raises(ValueError, match=r"argument b holds an integer of 16610 bits \(too long to display\)"):
            TDMA([], [10**5000], [], [1.0])
    finally:
        sys.set_int_max_str_digits(limit)


@pytest.mark.parametrize(
    ("row", "col", "shown"),
    [
        (10**5000, 0, r"row an integer of 16610 bits \(too long to display\), col 0"),
        (0, -(10**5000), r"row 0, col an integer of 16610 bits \(too long to display\)"),
    ],
    ids=["row", "col"],
)
def test_a_position_too_long_to_display_is_refused_by_name(row, col, shown):
    """An out-of-range position beyond the digit limit is reported by coordinate and size, not by a conversion error."""
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        with pytest.raises(ValueError, match=rf"^extra coefficient position \({shown}\) lies outside a 1x1 matrix$"):
            solve_tridiagonal_with_entry([], [1.0], [], [1.0], row, col, 0.0)
    finally:
        sys.set_int_max_str_digits(limit)


class _ReprFails:
    """A non-number whose ``repr`` raises the given exception."""

    def __init__(self, exc):
        self.exc = exc

    def __repr__(self):
        raise self.exc


@pytest.mark.parametrize("exc", [ValueError("not initialized"), RuntimeError("repr unavailable")], ids=type)
def test_a_value_whose_repr_fails_is_refused_by_name(exc):
    """The message names ``b`` and the type; a ValueError from ``repr`` is not taken for a long integer."""
    kind = type(exc).__name__
    with pytest.raises(ValueError) as info:
        TDMA([], [_ReprFails(exc)], [], [1.0])
    message = str(info.value)
    assert (
        f"argument b must hold real numbers, got a _ReprFails value that cannot be displayed (repr raised {kind})"
        in message
    )
    assert "integer" not in message


class _Name(str):
    """A ``str`` whose own formatting methods raise."""

    def __format__(self, spec):
        raise RuntimeError("format failed")

    def __str__(self):
        raise RuntimeError("str failed")


class _NameRaises(type):
    """A metaclass whose ``__name__`` cannot be read."""

    @property
    def __name__(cls):
        raise RuntimeError("no name")


class _OddError(Exception):
    pass


_OddError.__name__ = _Name("OddError")


def _opaque(exc, name=None, metaclass=type):
    """An instance of a new class whose ``repr`` raises ``exc``, optionally renamed or with a metaclass."""

    def raise_exc(self):
        raise exc

    kind = metaclass("Opaque", (), {"__repr__": raise_exc})
    if name is not None:
        type.__dict__["__name__"].__set__(kind, name)
    return kind()


class _ShownAsName:
    """``repr`` succeeds but returns a ``str`` subclass that cannot be formatted."""

    def __repr__(self):
        return _Name("<shown>")


# Built inside the test: pytest's own report would format these objects and stop with an internal error.
_UNDISPLAYABLE = {
    "str-subclass-name": (
        lambda: _opaque(ValueError("x"), name=_Name("Opaque")),
        "a Opaque value that cannot be displayed (repr raised ValueError)",
    ),
    "str-subclass-exception-name": (
        lambda: _opaque(_OddError("x")),
        "a Opaque value that cannot be displayed (repr raised OddError)",
    ),
    "metaclass-name": (
        lambda: _opaque(ValueError("x"), metaclass=_NameRaises),
        "a Opaque value that cannot be displayed (repr raised ValueError)",
    ),
    "str-subclass-repr": (_ShownAsName, "<shown>"),
}


@pytest.mark.parametrize("case", _UNDISPLAYABLE)
def test_a_message_never_formats_a_value_through_its_own_methods(case):
    """Names and reprs are copied as exact strings: a ``str`` subclass or a metaclass cannot replace the error.

    A leaked exception is reported by its class name only, outside the
    ``except`` block, so that no report formats the objects.
    """
    make, shown = _UNDISPLAYABLE[case]
    message = leaked = None
    try:
        TDMA([], [make()], [], [1.0])
    except ValueError as exc:
        message = str.__str__(exc.args[0])
    except Exception as exc:
        leaked = str.__str__(type.__dict__["__name__"].__get__(type(exc)))
    if leaked is not None:
        pytest.fail(f"the ValueError naming b was replaced by {leaked}", pytrace=False)
    assert message is not None, "TDMA accepted a non-number"
    assert f"argument b must hold real numbers, got {shown}" in message


@pytest.mark.parametrize("masked", [False, True], ids=["plain", "masked"])
def test_a_structured_dtype_with_a_long_field_title_is_refused_by_name(masked):
    """NumPy shows a field title when printing the dtype: a title beyond the digit limit must not hide ``b``."""
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        b = np.zeros(1, dtype=[((10**5000, "x"), "f8")])
        if masked:
            b = np.ma.array(b, mask=True)
        with pytest.raises(ValueError) as info:
            TDMA([], b, [], [1.0])
    finally:
        sys.set_int_max_str_digits(limit)
    message = str(info.value)
    assert message.startswith("TDMA argument b must hold real numbers, got dtype a ")
    assert message.endswith(" value that cannot be displayed (str raised ValueError)")


def test_the_loop_helper_names_long_invalid_arguments():
    """The private loop helper reports an out-of-range index and a negative flow by size, not by a conversion error."""
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        with pytest.raises(ValueError, match=r"got in=an integer of 16610 bits \(too long to display\), out=0$"):
            _add_loop_advection_terms([], [1.0], [], [1.0], 10**5000, 0, 1.0, 0.0)
        with pytest.raises(ValueError, match=r"G_loop must be positive, got an integer of 16610 bits"):
            _add_loop_advection_terms([], [1.0], [], [1.0], 0, 0, -(10**5000), 0.0)
    finally:
        sys.set_int_max_str_digits(limit)


def test_an_interrupt_while_formatting_a_message_propagates():
    """Only ordinary exceptions from ``repr`` are absorbed; ``KeyboardInterrupt`` still stops the call."""
    with pytest.raises(KeyboardInterrupt):
        TDMA([], [_ReprFails(KeyboardInterrupt())], [], [1.0])
