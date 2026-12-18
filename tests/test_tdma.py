"""Tri-diagonal solver contracts: compact and padded conventions, pivoting, extra entry."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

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
