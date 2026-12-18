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
