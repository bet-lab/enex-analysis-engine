"""Tri-diagonal solver contracts: compact and padded conventions, pivoting, extra entry."""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from enex_analysis import tdma
from enex_analysis.tdma import TDMA, solve_tridiagonal_with_entry


@settings(max_examples=40, derandomize=True, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=8),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
)
def test_padded_diagonals_match_independent_linear_solve(n, seed):
    """Random diagonally dominant systems retain every interior coefficient."""
    rng = np.random.default_rng(seed)
    lower = rng.uniform(-2.0, 2.0, size=n - 1)
    upper = rng.uniform(-2.0, 2.0, size=n - 1)
    main = np.full(n, 6.0)
    rhs = rng.uniform(-10.0, 10.0, size=n)
    matrix = np.diag(main) + np.diag(lower, -1) + np.diag(upper, 1)
    expected = np.linalg.solve(matrix, rhs)
    # The sole production caller passes N entries, with unused boundary slots.
    actual = TDMA(np.r_[123.0, lower], main, np.r_[upper, -456.0], rhs)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(matrix @ actual, rhs, rtol=1e-12, atol=1e-12)


def test_compact_diagonals_match_independent_linear_solve():
    """The P20 example: N-1 off-diagonals keep every coefficient."""
    lower = np.array([-1.0, -2.0])
    main = np.array([5.0, 6.0, 7.0])
    upper = np.array([-3.0, -4.0])
    rhs = np.array([1.0, 2.0, 3.0])
    matrix = np.diag(main) + np.diag(lower, -1) + np.diag(upper, 1)
    actual = TDMA(lower, main, upper, rhs)
    np.testing.assert_allclose(matrix @ actual, rhs, rtol=0, atol=1e-14)
    np.testing.assert_allclose(actual, TDMA(np.r_[0.0, lower], main, np.r_[upper, 0.0], rhs), rtol=1e-15)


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


@pytest.mark.parametrize("lower", [np.array([]), np.array([9.0])], ids=["compact", "padded"])
def test_single_equation(lower):
    """N = 1 reduces to d / b in either convention."""
    upper = np.array([]) if lower.size == 0 else np.array([-7.0])
    np.testing.assert_allclose(TDMA(lower, np.array([4.0]), upper, np.array([2.0])), [0.5])


def test_zero_leading_pivot_is_solved_with_pivoting_and_singular_raises():
    """A nonsingular matrix with a zero diagonal still solves; a singular one raises."""
    actual = TDMA(np.array([1.0]), np.array([0.0, 0.0]), np.array([1.0]), np.array([2.0, 3.0]))
    np.testing.assert_allclose(actual, [3.0, 2.0])
    with pytest.raises(np.linalg.LinAlgError):
        TDMA(np.array([1.0]), np.array([1.0, 1.0]), np.array([1.0]), np.array([2.0, 3.0]))


@settings(max_examples=40, derandomize=True, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=9),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    data=st.data(),
)
def test_extra_entry_solve_matches_dense_solve(n, seed, data):
    """One off-band coefficient (closed loop return) is solved exactly."""
    row = data.draw(st.integers(min_value=0, max_value=n - 1))
    col = data.draw(st.integers(min_value=0, max_value=n - 1))
    rng = np.random.default_rng(seed)
    lower = rng.uniform(-2.0, 0.0, size=n - 1)
    upper = rng.uniform(-2.0, 0.0, size=n - 1)
    main = np.full(n, 8.0)
    rhs = rng.uniform(-10.0, 10.0, size=n)
    value = -rng.uniform(0.0, 3.0)
    matrix = np.diag(main) + np.diag(lower, -1) + np.diag(upper, 1)
    matrix[row, col] += value
    actual = solve_tridiagonal_with_entry(lower, main, upper, rhs, row, col, value)
    np.testing.assert_allclose(matrix @ actual, rhs, rtol=0, atol=1e-12)


@pytest.mark.parametrize("eps", [1e-10, 1e-17, 1e-20])
def test_small_nonzero_pivot_without_diagonal_dominance_stays_accurate(eps):
    """Unpivoted elimination would lose the first unknown; pivoting keeps it."""
    lower = np.array([1.0, 1.0])
    main = np.array([eps, 1.0, 3.0])
    upper = np.array([1.0, 1.0])
    rhs = np.array([1.0, 2.0, 3.0])
    matrix = np.diag(main) + np.diag(lower, -1) + np.diag(upper, 1)
    actual = TDMA(lower, main, upper, rhs)
    np.testing.assert_allclose(actual, np.linalg.solve(matrix, rhs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(matrix @ actual, rhs, rtol=0, atol=1e-12)


def _thomas_reference(lower, main, upper, rhs):
    """Textbook Thomas elimination (no pivoting), for diagonally dominant matrices only."""
    n = main.size
    c_star = np.zeros(n)
    d_star = np.zeros(n)
    c_star[0] = upper[0] / main[0] if n > 1 else 0.0
    d_star[0] = rhs[0] / main[0]
    for i in range(1, n):
        pivot = main[i] - lower[i - 1] * c_star[i - 1]
        c_star[i] = upper[i] / pivot if i < n - 1 else 0.0
        d_star[i] = (rhs[i] - lower[i - 1] * d_star[i - 1]) / pivot
    x = d_star.copy()
    for i in range(n - 2, -1, -1):
        x[i] -= c_star[i] * x[i + 1]
    return x


@settings(max_examples=40, derandomize=True, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=40),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
)
def test_pivoted_lu_agrees_with_thomas_on_diagonally_dominant_matrices(n, seed):
    """On the heat-balance class of matrices LAPACK gttrf/gttrs equals Thomas to rounding."""
    rng = np.random.default_rng(seed)
    lower = -rng.uniform(0.0, 5.0, size=n - 1)
    upper = -rng.uniform(0.0, 5.0, size=n - 1)
    main = np.r_[0.0, -lower] + np.r_[-upper, 0.0] + rng.uniform(1e-3, 10.0, size=n)
    rhs = rng.uniform(-1e3, 1e3, size=n)
    expected = _thomas_reference(lower, main, upper, rhs)
    np.testing.assert_allclose(TDMA(lower, main, upper, rhs), expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize(
    ("a", "b", "c"),
    [
        pytest.param([0.0, 3.0], [1.0, 3.0], [1.0, 0.0], id="2x2-padded-review"),
        pytest.param([3.0, 1.0], [1.0, 3.0, 2.0], [1.0, 0.0], id="3x3-dependent-rows"),
        pytest.param([1.0, 1.0, 1.0], [1.0, 2.0, 2.0, 1.0], [1.0, 1.0, 1.0], id="4x4-second-difference"),
    ],
)
def test_exactly_singular_matrices_raise_instead_of_returning_garbage(a, b, c):
    """[[1,1],[3,3]] used to return ±1.8e16; a singular matrix must raise LinAlgError."""
    with pytest.raises(np.linalg.LinAlgError):
        TDMA(a, b, c, np.r_[1.0, np.zeros(len(b) - 1)])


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


def test_complex_extra_coefficient_is_rejected():
    """The off-band value must be real as well."""
    with pytest.raises(ValueError, match="complex"):
        solve_tridiagonal_with_entry([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0], [1.0, 2.0, 3.0], 0, 2, 1.0 + 1.0j)


def test_column_vector_rhs_is_rejected():
    """An (N, 1) right-hand side is refused (documented compatibility change)."""
    with pytest.raises(ValueError, match="one-dimensional"):
        TDMA([-1.0], [2.0, 2.0], [-1.0], np.array([[1.0], [2.0]]))


@pytest.mark.parametrize("eps", [1e-10, 1e-17, 1e-20])
def test_off_band_entry_with_ill_conditioned_tridiagonal_part_is_accurate(eps):
    """Review case: Sherman–Morrison lost every digit although the updated matrix has cond ≈ 4."""
    matrix = np.array([[eps, 0.0, 1.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    rhs = np.array([1.0, 2.0, 3.0])
    actual = solve_tridiagonal_with_entry([1.0, 1.0], [eps, 1.0, 1.0], [0.0, 0.0], rhs, 0, 2, 1.0)
    np.testing.assert_allclose(actual, np.linalg.solve(matrix, rhs), rtol=1e-12, atol=1e-12)
    if eps < 1e-16:
        np.testing.assert_allclose(actual, [0.0, 2.0, 1.0], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("corner", "value"),
    [(1.0, -1.0), (1.0, -1.0 + 2.0**-48), (0.0, 0.0), (1e-17, -1e-17)],
    ids=["denominator-zero", "det-2^-48", "zero-row-dense-fallback", "tiny-row-dense-fallback"],
)
def test_singular_updated_matrix_raises(corner, value):
    """[[corner, 0, value], [1, 1, 0], [0, 1, 1]] singular to working precision raises."""
    with pytest.raises(np.linalg.LinAlgError):
        solve_tridiagonal_with_entry([1.0, 1.0], [corner, 1.0, 1.0], [0.0, 0.0], [1.0, 2.0, 3.0], 0, 2, value)


@pytest.mark.parametrize(
    ("main", "lower", "upper", "value"),
    [
        ([2.0, 3.0, 3.0], [1.0, 2.0], [1.0, 4.0], 0.5),
        ([2.0, 4.0, 3.0], [1.0, 2.0], [1.0, 5.0], -0.5),
        ([2.0, 5.0, 3.0], [3.0, 4.0], [1.0, 3.0], 0.25),
    ],
)
def test_exactly_singular_update_of_well_conditioned_band_raises(main, lower, upper, value):
    """Rounding leaves 1 + value·z[col] ≈ 1e-16 instead of 0; Sherman–Morrison returned ~1e15."""
    matrix = np.diag(main) + np.diag(lower, -1) + np.diag(upper, 1)
    matrix[0, 2] += value
    assert np.linalg.matrix_rank(matrix) == 2  # exactly singular in binary arithmetic
    with pytest.raises(np.linalg.LinAlgError):
        solve_tridiagonal_with_entry(lower, main, upper, [1.0, 0.0, 0.0], 0, 2, value)


@pytest.mark.parametrize(("row", "col"), [(0.0, 2.0), (np.int64(0), np.int64(2))])
def test_integer_valued_positions_are_accepted(row, col):
    """Integral or integer-valued positions select the same coefficient."""
    expected = solve_tridiagonal_with_entry([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0], [1.0, 2.0, 3.0], 0, 2, 1.0)
    actual = solve_tridiagonal_with_entry([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0], [1.0, 2.0, 3.0], row, col, 1.0)
    np.testing.assert_array_equal(actual, expected)


def test_fractional_position_is_rejected():
    """Row 1.9 used to be truncated to row 1."""
    with pytest.raises(ValueError, match="integer"):
        solve_tridiagonal_with_entry([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0], [1.0, 2.0, 3.0], 0, 1.9, 1.0)


# ---------------------------------------------------------------------------
# Singularity test that does not rest on the LAPACK condition estimate alone
# ---------------------------------------------------------------------------

# Exactly singular integer matrices from the second PR review. Each has an integer
# left null vector w (wᵀ M = 0) with wᵀ d ≠ 0 for d = e_0, so A x = d has no solution;
# the old estimate-only test returned x[0] of -1.93e15, 3.31e15 and 4.25e14.
REVIEW_SINGULAR = [
    pytest.param([45, 77, 0], [10, -67, -22, 1], [45, 77, 0], None, [-9, 2, 7, 0], id="tdma"),
    pytest.param([1, -12, 0], [1, 51, 14, 1], [2, -49, 0], (2, 0, 1), [-9, 2, 7, 0], id="dense-fallback"),
    pytest.param(
        [221, 285, 0, 0, 0, 0, 0],
        [26, -259, -38, 1, 1, 1, 1, 1],
        [221, 285, 0, 0, 0, 0, 0],
        (3, 7, 1),
        [-17, 2, 15, 0, 0, 0, 0, 0],
        id="sherman-morrison",
    ),
]


def _review_matrix(a, b, c, entry):
    matrix = np.diag(np.asarray(b, dtype=np.int64)) + np.diag(a, -1) + np.diag(c, 1)
    if entry is not None:
        matrix[entry[0], entry[1]] += entry[2]
    return matrix


def _review_solve(a, b, c, d, entry):
    if entry is None:
        return TDMA(a, b, c, d)
    return solve_tridiagonal_with_entry(a, b, c, d, *entry)


@pytest.mark.parametrize(("a", "b", "c", "entry", "null"), REVIEW_SINGULAR)
@pytest.mark.parametrize(
    "perturb",
    [None, (0, np.inf), (0, -np.inf), (1, np.inf), (1, -np.inf), (2, np.inf), (2, -np.inf)],
    ids=["exact", "b0+ulp", "b0-ulp", "b1+ulp", "b1-ulp", "b2+ulp", "b2-ulp"],
)
def test_review_singular_matrices_and_their_one_ulp_neighbours_raise(a, b, c, entry, null, perturb):
    """The review counterexamples and every 1-ULP change of their singular block raise LinAlgError."""
    matrix = _review_matrix(a, b, c, entry)
    d = np.r_[1.0, np.zeros(len(b) - 1)]
    assert not np.any(np.asarray(null) @ matrix) and np.asarray(null) @ d != 0  # exact integer arithmetic
    main = np.asarray(b, dtype=float)
    if perturb is not None:
        main[perturb[0]] = np.nextafter(main[perturb[0]], perturb[1])
    with pytest.raises(np.linalg.LinAlgError):
        _review_solve(a, main, c, d, entry)


@pytest.mark.parametrize(("a", "b", "c", "entry", "null"), REVIEW_SINGULAR)
def test_consistent_singular_system_raises(a, b, c, entry, null):
    """With d in the range of A (d = A·1) the solution bound cannot help; the pivot bound must."""
    d = _review_matrix(a, b, c, entry) @ np.ones(len(b))
    with pytest.raises(np.linalg.LinAlgError):
        _review_solve(a, b, c, d.astype(float), entry)


@pytest.mark.parametrize(("a", "b", "c", "entry", "null"), REVIEW_SINGULAR)
def test_pivot_and_solution_bounds_catch_singular_matrices_when_the_estimate_misses(monkeypatch, a, b, c, entry, null):
    """Simulate a Hager–Higham miss: LAPACK claims rcond = 1, yet every case still raises."""
    monkeypatch.setattr(tdma.lapack, "dgtcon", lambda *args, **kwargs: (1.0, 0))
    monkeypatch.setattr(tdma.lapack, "dgecon", lambda *args, **kwargs: (1.0, 0))
    matrix = _review_matrix(a, b, c, entry)
    with pytest.raises(np.linalg.LinAlgError):
        _review_solve(a, b, c, np.r_[1.0, np.zeros(len(b) - 1)], entry)
    with pytest.raises(np.linalg.LinAlgError):  # consistent: only the pivot bound is left
        _review_solve(a, b, c, (matrix @ np.ones(len(b))).astype(float), entry)


@pytest.mark.parametrize(("a", "b", "c", "entry", "null"), REVIEW_SINGULAR)
def test_solution_bound_alone_catches_inconsistent_singular_systems(monkeypatch, a, b, c, entry, null):
    """With the estimate and the pivot bound both disabled, ‖x‖/‖d‖ still rejects A x = e_0."""
    monkeypatch.setattr(tdma, "_inverse_norm_from", lambda rcond_estimate, anorm, pivots: 1.0)
    with pytest.raises(np.linalg.LinAlgError):
        _review_solve(a, b, c, np.r_[1.0, np.zeros(len(b) - 1)], entry)


def test_pivot_bound_is_a_lower_bound_on_the_inverse_norm():
    """‖A⁻¹‖∞ ≥ 1 / min |u_kk|; the estimate is combined with it by max()."""
    assert tdma._inverse_norm_from(1.0, 1.0, np.array([1.0, 1e-20])) == pytest.approx(1e20)
    assert tdma._inverse_norm_from(1e-3, 1.0, np.array([1.0, 0.5])) == pytest.approx(1e3)
    assert tdma._inverse_norm_from(1.0, 1.0, np.array([1.0, 0.0])) == np.inf


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_tiny_but_well_conditioned_system_is_solved(n):
    """1e-310 · I x = 1e-310 · 1 has x = 1; scale alone is no reason to call a matrix singular."""
    scale = 1e-310
    np.testing.assert_array_equal(TDMA(np.zeros(n - 1), np.full(n, scale), np.zeros(n - 1), np.full(n, scale)), 1.0)
    if n >= 3:
        actual = solve_tridiagonal_with_entry(
            np.zeros(n - 1), np.full(n, scale), np.zeros(n - 1), np.full(n, scale), 0, n - 1, scale
        )
        expected = np.ones(n)
        expected[0] = 0.0  # row 0: x0 + x_{n-1} = 1 with x_{n-1} = 1
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@settings(max_examples=40, derandomize=True, deadline=None)
@given(
    n=st.integers(min_value=3, max_value=20),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    data=st.data(),
)
def test_power_of_two_row_scaling_does_not_change_the_solution(n, seed, data):
    """Rows multiplied by 2^k (|k| up to 900) give bit-identical results, also with an extra entry."""
    rng = np.random.default_rng(seed)
    lower, main, upper, rhs = (
        rng.standard_normal(n - 1),
        rng.standard_normal(n),
        rng.standard_normal(n - 1),
        rng.standard_normal(n),
    )
    main += 4.0 * np.sign(main)
    shift = rng.integers(-900, 900, size=n)
    scaled = (np.ldexp(lower, shift[1:]), np.ldexp(main, shift), np.ldexp(upper, shift[:-1]), np.ldexp(rhs, shift))
    np.testing.assert_array_equal(TDMA(*scaled), TDMA(lower, main, upper, rhs))
    row, col = data.draw(st.sampled_from([(r, k) for r in range(n) for k in range(n) if abs(r - k) >= 2]))
    np.testing.assert_array_equal(
        solve_tridiagonal_with_entry(*scaled, row, col, float(np.ldexp(0.5, shift[row]))),
        solve_tridiagonal_with_entry(lower, main, upper, rhs, row, col, 0.5),
    )


@settings(max_examples=60, derandomize=True, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=30),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    padded=st.booleans(),
    data=st.data(),
)
def test_generic_well_conditioned_matrices_are_never_rejected(n, seed, padded, data):
    """Indefinite, non-dominant matrices with cond∞ < 1e10 solve to the accuracy of a dense solve."""
    rng = np.random.default_rng(seed)
    lower, main, upper, rhs = (
        rng.standard_normal(n - 1),
        rng.standard_normal(n),
        rng.standard_normal(n - 1),
        rng.standard_normal(n),
    )
    matrix = np.diag(main) + np.diag(lower, -1) + np.diag(upper, 1)
    entry = None
    if n >= 3 and data.draw(st.booleans()):
        row, col = data.draw(st.sampled_from([(r, k) for r in range(n) for k in range(n) if abs(r - k) >= 2]))
        entry = (row, col, float(rng.standard_normal() * 5.0))
        matrix[row, col] += entry[2]
    kappa = np.linalg.cond(matrix, np.inf)
    assume(kappa < 1e10)
    a, c = (np.r_[7.0, lower], np.r_[upper, -7.0]) if padded else (lower, upper)
    actual = TDMA(a, main, c, rhs) if entry is None else solve_tridiagonal_with_entry(a, main, c, rhs, *entry)
    expected = np.linalg.solve(matrix, rhs)
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=100 * n * kappa * np.finfo(float).eps * np.abs(expected).max()
    )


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


@pytest.mark.parametrize("value", [np.complex128(1.0), complex(1.0, 0.0), np.array(1.0 + 0j)])
def test_complex_extra_coefficient_scalar_is_rejected(value):
    """A complex value with zero imaginary part is still refused, not truncated."""
    with pytest.raises(ValueError, match="complex"):
        solve_tridiagonal_with_entry([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0], [1.0, 2.0, 3.0], 0, 2, value)


def test_non_numeric_coefficients_are_rejected():
    """Strings are not silently parsed as numbers."""
    with pytest.raises(ValueError, match="real numbers"):
        TDMA([], ["2"], [], [1.0])
    with pytest.raises(ValueError, match="real numbers"):
        TDMA([], np.array([2.0, "x"], dtype=object)[:1], [], np.array(["x"], dtype=object))


# Rows whose coefficients span more than the exponent range. Equilibration rounds the
# smallest entries at the subnormal level (a backward error far below eps) and the
# solve stays on the equilibrated rows; an earlier attempt that re-solved such systems
# unscaled let partial pivoting pick a 1e-300-scale row and returned x[0] = -9e-301
# for 9.7e-151 ("pivot-on-wrong-row", found by verify-C3/inexact_search.py).
_S = 0.75 * 2.0**-1000
EXTREME_ROWS = [
    pytest.param(([0.0], [1e300, 1.0], [1e-300], [2e8, 1e308]), None, id="underflow-tdma"),
    pytest.param(
        ([0.0, 0.0, 0.0], [1e300, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [2e8, 0.0, 0.0, 1e308]),
        (0, 3, 1e-300),
        id="underflow-sherman-morrison",
    ),
    pytest.param(
        ([1e300, 1.0], [0.0, 0.0, 1.0], [0.0, 1e-300], [1e308, 2e8, 1e308]), (0, 2, 1.0), id="underflow-dense"
    ),
    pytest.param(
        ([_S, 0.0], [_S, _S, _S], [0.0, _S], [0.75 * 2.0**23, 2.25 * 2.0**23, 0.75 * 2.0**23]),
        None,
        id="overflow-tdma",
    ),
    pytest.param(
        ([_S, 0.0, 0.0], [_S] * 4, [0.0, _S, 0.0], [0.75 * 2.0**23, 2.25 * 2.0**23, 0.75 * 2.0**23, 1.5 * 2.0**23]),
        (3, 0, _S),
        id="overflow-sherman-morrison",
    ),
    pytest.param(
        (
            [1.4521312681201426],
            [-1.0812072491698388, -1.539005720119812e300],
            [-1.880286995482809],
            [-1.0508407745881967e-150, -1.31871287485456e-300],
        ),
        None,
        id="pivot-on-wrong-row",
    ),
    pytest.param(
        (
            [1.4312865463302254e-20, -1.4330318076110995, 1.215566250443949e-20],
            [-1.9800452404983275, -1.2881282212609206e-150, -1.3554338703577712e20, -1.428586746648328e300],
            [-1.507621804645759e150, -1.3811122454145268e-150, -1.552633340668574e-300],
            [-1.1057479602716352e300, 0.0, -1.6055366977002188e300, 0.0],
        ),
        (1, 3, 1.5774340967941607e-20),
        id="search-sherman-morrison",
    ),
    pytest.param(
        (
            [-1.3729074100926197e300, -1.044583362285341e150],
            [1.5624231678754242e-20, -1.2183610095089197e20, 1.1460148042454257e-300],
            [1.618466610496542e-150, 1.558572014853417e300],
            [1.1684377687082394e-20, -1.4336658309979347e300, 1.6913450921865936e-20],
        ),
        (2, 0, -1.5261930421364953),
        id="search-dense",
    ),
    pytest.param(
        (
            [0.0, 0.0, -1.9398058514701075e-20, 1.4699251351695638e-150],
            [
                -1.9121858469650114e-20,
                -1.1155324648033923e-20,
                1.0049927051028487,
                -1.4460439354013367e-20,
                1.6974418216473658e-150,
            ],
            [0.0, 0.0, 1.4082355656356471, -1.157233878266093e300],
            [-1.622596458242422e-20, 0.0, 0.0, -1.5706927769016648, 0.0],
        ),
        None,
        id="search-tdma",
    ),
]


def _exact_solution(lower, main, upper, rhs, entry):
    """Solve in exact rational arithmetic (small N only) and round once to float."""
    n = len(main)
    rows = [[Fraction(0)] * n + [Fraction(float(rhs[i]))] for i in range(n)]
    for i in range(n):
        rows[i][i] = Fraction(float(main[i]))
        if i > 0:
            rows[i][i - 1] = Fraction(float(lower[i - 1]))
        if i < n - 1:
            rows[i][i + 1] = Fraction(float(upper[i]))
    if entry is not None:
        rows[entry[0]][entry[1]] += Fraction(entry[2])
    for k in range(n):
        p = next(i for i in range(k, n) if rows[i][k] != 0)
        rows[k], rows[p] = rows[p], rows[k]
        for i in range(n):
            if i != k and rows[i][k] != 0:
                f = rows[i][k] / rows[k][k]
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[k], strict=True)]
    return np.array([float(rows[i][n] / rows[i][i]) for i in range(n)])


@pytest.mark.parametrize(("system", "entry"), EXTREME_ROWS)
def test_rows_beyond_the_exponent_range_are_solved_to_normwise_accuracy(system, entry):
    """No overflow of a finite solution, and every component correct to eps · ‖x‖∞."""
    expected = _exact_solution(*system, entry)
    actual = TDMA(*system) if entry is None else solve_tridiagonal_with_entry(*system, *entry)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13 * np.abs(expected).max())


# Right-hand sides whose entries span the exponent range while the solution stays finite.
# cf184ac scaled every right-hand side so that its largest entry lay in [0.5, 1), which
# flushed 1e-30 and 1e-300 next to 1e300 to zero: TDMA(I, [1e300, 1e-30, 1e-300]) returned
# [1e300, 0, 0]. The right-hand side is now scaled only where it would otherwise overflow.
REPRESENTABLE_RHS = [
    [1e300, 1e-30, 1e-300],
    [1.7e308, 1e-300, 3.0],
    [1e-300, 1e-320, 5e-324],
    [-np.finfo(float).max, 5e-324, 1.0],
]


@pytest.mark.parametrize("path", ["tdma", "sherman-morrison", "dense"])
@pytest.mark.parametrize("rhs", REPRESENTABLE_RHS)
def test_representable_solution_components_are_not_lost_to_rhs_scaling(monkeypatch, rhs, path):
    """Powers of two on the diagonal make ``x = d / b`` exact; every path must return it bit for bit."""
    main = np.array([1.0, 0.5, 1.0])
    expected = np.array(rhs) / main
    zeros = [0.0, 0.0]
    if path == "tdma":
        actual = TDMA(zeros, main, zeros, rhs)
    else:
        if path == "dense":
            monkeypatch.setattr(tdma, "_sherman_morrison_solver", lambda *args: None)
        actual = solve_tridiagonal_with_entry(zeros, main, zeros, rhs, 0, 2, 0.0)
    np.testing.assert_array_equal(actual, expected)


_RETRY_A = ([-0.99], [0.99, 0.9], [0.9], [1.5e308, 1.5e308])
_RETRY_B = ([-0.99, 0.0, 0.0], [0.99, 0.9, 0.99, 0.99], [0.9, 0.0, 0.0], [1.5e308, 1.5e308, 1.0, -1e-300])


@pytest.mark.parametrize(
    ("system", "entry", "dense"),
    [
        pytest.param(_RETRY_A, None, False, id="tdma"),
        pytest.param(_RETRY_B, (0, 3, 1e-300), False, id="sherman-morrison"),
        pytest.param(_RETRY_B, (3, 0, 0.5), False, id="sherman-morrison-coupled"),
        pytest.param(_RETRY_B, (3, 0, 0.5), True, id="dense"),
    ],
)
def test_solve_that_overflows_with_the_rhs_as_given_is_repeated_normalized(monkeypatch, system, entry, dense):
    """Elimination adds the two equations (1.5e308 + 1.5e308 overflows) although ``x`` is finite."""
    calls = []
    real = tdma._normalized_rhs

    def spy(eq, rhs):
        calls.append(eq.rhs_exponent)
        return real(eq, rhs)

    monkeypatch.setattr(tdma, "_normalized_rhs", spy)
    dense_calls = []
    real_dense = tdma._dense_factor

    def dense_spy(matrix):
        dense_calls.append(matrix.shape)
        return real_dense(matrix)

    monkeypatch.setattr(tdma, "_dense_factor", dense_spy)
    if dense:
        monkeypatch.setattr(tdma, "_sherman_morrison_solver", lambda *args: None)
    expected = _exact_solution(*system, entry)
    actual = TDMA(*system) if entry is None else solve_tridiagonal_with_entry(*system, *entry)
    assert calls == [0]
    # The overflow is retried on the same path: Sherman–Morrison stays O(N) (no dense LU).
    if entry is not None:
        assert bool(dense_calls) == dense
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13 * np.abs(expected).max())


def test_overflowing_solution_still_raises():
    with pytest.raises(np.linalg.LinAlgError, match="exceeds the floating-point range"):
        TDMA([0.0], [0.5, 1.0], [0.0], [1.5e308, 1.0])


# A coefficient more than the exponent range below the largest one of its row becomes
# subnormal when the row is equilibrated and keeps only ~8 digits. 5367dac returned
# x3 = -5.744242334e-97 for -5.744242133e-97 here (found by verify-C3/sm_component_search.py);
# the solution is now refined once against the original coefficients.
_SUBNORMAL_MAIN = [-8.881784197001252e-16, 268435456.0, -2.384185791015625e-07, -2.8823037615171174e17]
_SUBNORMAL_RHS = [-4.065979099292917e204, -1.6602339896908152e-277, 7.683752947467581e-137, 8.99587773226122e-158]
_SUBNORMAL_VALUE = -3.616658989220301e-299


def _diagonal_plus_entry_exact(main, rhs, row, col, value):
    """``x = d / b`` except ``x[row] = (d[row] - value · x[col]) / b[row]``, rounded once."""
    exact = [Fraction(di) / Fraction(bi) for di, bi in zip(rhs, main, strict=True)]
    exact[row] = (Fraction(rhs[row]) - Fraction(value) * exact[col]) / Fraction(main[row])
    return np.array([float(e) for e in exact])


@pytest.mark.parametrize("path", ["sherman-morrison", "dense", "tdma"])
def test_coefficient_rounded_by_row_equilibration_does_not_cost_solution_digits(monkeypatch, path):
    main, rhs = list(_SUBNORMAL_MAIN), list(_SUBNORMAL_RHS)
    zeros = [0.0, 0.0, 0.0]
    if path == "tdma":  # the same coupling inside the band: row 3 reads x2 instead of x0
        main[2], rhs[2] = main[0], rhs[0]
        expected = _diagonal_plus_entry_exact(main, rhs, 3, 2, _SUBNORMAL_VALUE)
        actual = TDMA([0.0, 0.0, _SUBNORMAL_VALUE], main, zeros, rhs)
    else:
        if path == "dense":
            monkeypatch.setattr(tdma, "_sherman_morrison_solver", lambda *args: None)
        expected = _diagonal_plus_entry_exact(main, rhs, 3, 0, _SUBNORMAL_VALUE)
        actual = solve_tridiagonal_with_entry(zeros, main, zeros, rhs, 3, 0, _SUBNORMAL_VALUE)
    np.testing.assert_allclose(actual, expected, rtol=4 * np.finfo(float).eps, atol=0)


def test_refinement_is_used_only_when_row_equilibration_rounded_a_coefficient():
    main = np.array(_SUBNORMAL_MAIN)
    zeros = np.zeros(3)
    rounded = tdma._equilibrate_rows(zeros, main, zeros, np.array(_SUBNORMAL_RHS), (3, 0, _SUBNORMAL_VALUE))
    assert rounded.rounded
    ordinary = tdma._equilibrate_rows(np.full(3, -1.0), np.full(4, 4.0), np.full(3, -1.0), np.ones(4), (3, 0, 0.5))
    assert not ordinary.rounded


# Refinement must not trade a right component for another. In both systems the row
# scaling flushes a coefficient whose product is the largest term of its row, so the
# unrefined solve gets one component badly wrong; the correction then passes through a
# pivot row where it is the difference of large terms. 72b244a accepted it and returned
# x0 = 4.2e-250 for 2.16e-253 (TDMA) and x0 = -7.1e-81 for -1.26e-280 (Sherman–Morrison).
# Both solutions violate a row to order one; refinement is now kept only if it lowers the
# componentwise backward error. Found by verify-C3/refine_regression_search.py.
REFINEMENT_TRADES = [
    pytest.param(
        (
            [2.8918237072238043e97, -2.674088351082347e-196, 0.0, 1.0669605e-316],
            [
                -6.114705752709164e50,
                7.2838946901199974e87,
                -9.870138444490236e31,
                -1.1525978967393542e208,
                2.6825149421115777e156,
            ],
            [-4.189037882570147e-279, -3.5965925119210444e-247, 0.0, 7.218188817870458e-147],
            [
                -1.3221872780141293e-202,
                6.647890023806823e-181,
                6.666729914440733e142,
                1.2673931739809815e278,
                -2.244748207794822e-11,
            ],
        ),
        None,
        0,
        id="tdma",
    ),
    pytest.param(
        (
            [-3.7247153509806e-244, -2.7318572304798004e-18, -4.446961635586709e-27],
            [-7.886783863342214e55, 2.5141082453525627e215, -1.0518342114220329e-194, 4.4266653080982555e-105],
            [2.1386921931175064e-273, 5.842496437959794e-88, 1.8996740984087698e-31],
            [9.936376476544554e-225, 1.5640773924573332e121, 9.385844633730381e246, 2.1784949904738854e106],
        ),
        (3, 0, 1.0822035931588002e-270),
        0,
        id="sherman-morrison",
    ),
]


@pytest.mark.parametrize(("system", "entry", "component"), REFINEMENT_TRADES)
def test_refinement_that_would_spoil_a_correct_component_is_rejected(system, entry, component):
    expected = _exact_solution(*system, entry)
    actual = TDMA(*system) if entry is None else solve_tridiagonal_with_entry(*system, *entry)
    assert actual[component] == pytest.approx(expected[component], rel=1e-12, abs=0.0)
    # still normwise accurate
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13 * np.abs(expected).max())


@pytest.mark.parametrize("d0", [0.75 * 1.2e308, -0.75 * 1.79e308, 0.75 * 1.2e300])
@pytest.mark.parametrize("path", ["sherman-morrison", "dense", "tdma"])
def test_refinement_still_runs_when_the_solution_is_near_the_overflow_limit(monkeypatch, path, d0):
    """b766b90 summed ``|d| + |A||x|`` unscaled: with x0 = 1.2e308 it overflowed, the backward
    error became inf and the refinement was skipped (x3 off by 6e-8). Sherman–Morrison also
    overflowed its own residual check and fell back to the normalized retry, where x3 is
    subnormal. Rows are now normalized by their largest term before either is formed."""
    main, rhs = [0.75, 1.0, 1.0, -(2.0**58)], [d0, 1.0, 1.0, 1e-3]
    zeros = [0.0, 0.0, 0.0]
    if path == "tdma":
        main[2], rhs[2] = main[0], rhs[0]
        expected = _diagonal_plus_entry_exact(main, rhs, 3, 2, _SUBNORMAL_VALUE)
        actual = TDMA([0.0, 0.0, _SUBNORMAL_VALUE], main, zeros, rhs)
    else:
        if path == "dense":
            monkeypatch.setattr(tdma, "_sherman_morrison_solver", lambda *args: None)
        expected = _diagonal_plus_entry_exact(main, rhs, 3, 0, _SUBNORMAL_VALUE)
        actual = solve_tridiagonal_with_entry(zeros, main, zeros, rhs, 3, 0, _SUBNORMAL_VALUE)
    np.testing.assert_allclose(actual, expected, rtol=4 * np.finfo(float).eps, atol=0)


def test_backward_error_and_correction_do_not_overflow():
    big = np.finfo(float).max
    residual = tdma._Residual(np.array([0.75, -0.5]), np.array([1024, 0]), 0.0)
    # The residual 0.75 · 2**1024 is not representable; the correction 0.25 of it is.
    correction = tdma._correction(lambda r: 0.25 * r, residual)
    np.testing.assert_array_equal(correction, [0.75 * 2.0**1022, -0.125])
    eq = tdma._equilibrate_rows(np.zeros(1), np.array([1.0, 1.0]), np.zeros(1), np.array([big, -big]))
    assert tdma._scaled_residual(eq, np.array([big, -big])).backward_error == 0.0


def test_backward_error_of_a_row_whose_terms_sum_beyond_the_overflow_limit():
    """|d0| + |0.75 x0| ≈ 2e308 is not representable; the ratio must still be exact.

    ``0.75 x0`` is exact and ``d0`` lies 2**-40 above it, so the residual is exact too.
    """
    x0 = 1.5 * 2.0**1023
    product = 0.75 * x0
    d0 = product * (1.0 + 2.0**-40)
    eq = tdma._equilibrate_rows(np.zeros(1), np.array([0.75, 0.75]), np.zeros(1), np.array([d0, 0.75]))
    expected = float((Fraction(d0) - Fraction(product)) / (Fraction(d0) + Fraction(product)))
    assert expected > 0.0
    actual = tdma._scaled_residual(eq, np.array([x0, 1.0])).backward_error
    assert actual == pytest.approx(expected, rel=1e-12, abs=0.0)


# Refinements that must still be taken. In the first system rows 2 and 3 have exact
# solutions below the subnormal range, so every representable solution violates them to
# order one; a test on the largest row error never saw row 0 improve from 1e-7 to 1e-16.
# In the second the row scaling flushes d2 = 3.7e-174 to zero; measured against that zero,
# the correct refined solution seemed to violate row 2. Found by
# verify-C3/refine_regression_search.py (seeds 0 and 2).
REFINEMENTS_TO_TAKE = [
    pytest.param(
        (
            [1.5319520070464098e-294, -4.987509716846996e-290, -1.4105979320332915e41],
            [1.356111443171043e72, 8.01409712062333e-309, -5.236907930952143e63, -1.6318996420227412e35],
            [2.9016616153273834e48, 1.185475399377618e-300, 8.659275588280387e-289],
            [-5.515408082119011e-300, -5.611381821264734e-298, 3.62889976121145e-309, 1.0043583367709265e-297],
        ),
        None,
        0,
        id="unsatisfiable-rows",
    ),
    pytest.param(
        (
            [-3.971852605484479e92, 0.0, 0.0],
            [-2.1242841646721263e-109, 1.6442046385030942e299, 1.4788087415287153e175, 2.332377568589978e159],
            [1.875598608e-314, 1.8969991682224328e31, 1.8969164681108263e-201],
            [-3.3728836495472145e-82, -3.746964729498335e-279, 3.670970234588589e-174, 7.650594665431876e-225],
        ),
        (3, 0, -6.718912641202876e-176),
        3,
        id="flushed-right-hand-side",
    ),
]


@pytest.mark.parametrize(("system", "entry", "component"), REFINEMENTS_TO_TAKE)
def test_refinement_is_taken_when_no_row_gets_worse(system, entry, component):
    expected = _exact_solution(*system, entry)
    actual = TDMA(*system) if entry is None else solve_tridiagonal_with_entry(*system, *entry)
    assert actual[component] == pytest.approx(expected[component], rel=1e-12, abs=0.0)
