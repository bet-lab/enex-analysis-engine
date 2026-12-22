"""Tri-diagonal solver: storage conventions, the extra coefficient, the loop terms and input checks."""

import numpy as np
import pytest

from enex_analysis.tdma import TDMA, _add_loop_advection_terms, solve_tridiagonal_with_entry


def dense(lower, main, upper):
    """The matrix of compact diagonals."""
    return (
        np.diag(np.asarray(main, float)) + np.diag(np.asarray(lower, float), -1) + np.diag(np.asarray(upper, float), 1)
    )


def dominant_system(rng, n):
    """Compact diagonals and right-hand side of a diagonally dominant system with mixed signs."""
    lower, upper = rng.uniform(-2.0, 2.0, n - 1), rng.uniform(-2.0, 2.0, n - 1)
    return lower, rng.choice([-1.0, 1.0], n) * rng.uniform(7.0, 9.0, n), upper, rng.uniform(-10.0, 10.0, n)


@pytest.mark.parametrize("n", [1, 2, 3, 10, 50])
def test_solution_matches_a_dense_solve(n):
    lower, main, upper, rhs = dominant_system(np.random.default_rng(n), n)
    np.testing.assert_allclose(
        TDMA(lower, main, upper, rhs), np.linalg.solve(dense(lower, main, upper), rhs), rtol=1e-12
    )


@pytest.mark.parametrize("pad", [123.0, np.nan, np.inf])
def test_padded_diagonals_match_compact_and_ignore_the_unused_slots(pad):
    lower, main, upper, rhs = dominant_system(np.random.default_rng(0), 6)
    np.testing.assert_array_equal(TDMA(np.r_[pad, lower], main, np.r_[upper, pad], rhs), TDMA(lower, main, upper, rhs))


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_extra_coefficient_matches_a_dense_solve_at_every_position(n):
    """Off the band, on it and on the diagonal."""
    lower, main, upper, rhs = dominant_system(np.random.default_rng(n), n)
    for row in range(n):
        for col in range(n):
            matrix = dense(lower, main, upper)
            matrix[row, col] += 1.5
            np.testing.assert_allclose(
                solve_tridiagonal_with_entry(lower, main, upper, rhs, row, col, 1.5),
                np.linalg.solve(matrix, rhs),
                rtol=1e-12,
            )


def test_inputs_are_not_modified():
    system = dominant_system(np.random.default_rng(1), 4)
    copies = [x.copy() for x in system]
    TDMA(*system)
    solve_tridiagonal_with_entry(*system, 0, 3, 1.0)
    for x, copy in zip(system, copies, strict=True):
        np.testing.assert_array_equal(x, copy)


@pytest.mark.parametrize(("n_lower", "n_upper"), [(3, 2), (2, 3), (1, 1), (4, 4)])
def test_off_diagonals_of_other_lengths_are_rejected(n_lower, n_upper):
    """Only both compact (N-1) or both padded (N)."""
    with pytest.raises(ValueError, match="off-diagonals"):
        TDMA(np.ones(n_lower), np.full(3, 5.0), np.ones(n_upper), np.ones(3))


@pytest.mark.parametrize("rhs", [np.ones(2), np.ones((3, 1))], ids=["short", "column"])
def test_a_right_hand_side_of_another_shape_is_rejected(rhs):
    with pytest.raises(ValueError, match="one-dimensional b and d"):
        TDMA(np.ones(2), np.full(3, 5.0), np.ones(2), rhs)


def test_coefficients_that_are_not_finite_real_numbers_are_rejected():
    with pytest.raises(ValueError, match="TDMA argument b must hold finite numbers"):
        TDMA([1.0], [5.0, np.nan], [1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="extra coefficient must be finite"):
        solve_tridiagonal_with_entry([1.0], [5.0, 5.0], [1.0], [1.0, 1.0], 0, 1, np.inf)
    for bad in ([5.0, 5.0 + 1j], ["5", "5"], [True, True]):
        with pytest.raises(TypeError, match="TDMA argument b"):
            TDMA([1.0], bad, [1.0], [1.0, 1.0])


@pytest.mark.parametrize(
    ("lower", "main", "upper"),
    [
        pytest.param([1.0], [1.0, 1.0], [1.0], id="zero pivot"),
        pytest.param([49.0], [1.0, 49.0], [1.0], id="pivot of 1e-16 left by the elimination"),
        pytest.param([1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0], id="three nodes"),
        pytest.param([], [0.0], [], id="one node"),
    ],
)
def test_a_singular_matrix_is_a_value_error_for_any_right_hand_side(lower, main, upper):
    """Loads without a solution, one that leaves a moderate false solution, and one with infinitely many solutions."""
    n = len(main)
    for rhs in (np.arange(1.0, n + 1), np.r_[100.0, 4899.0, 7.0][:n], dense(lower, main, upper).sum(axis=1)):
        with pytest.raises(ValueError, match="singular"):
            TDMA(lower, main, upper, rhs)


@pytest.mark.parametrize("rhs", [[1.0, 2.0], [3.0, 1.0], [100.0, 33.0]])
def test_an_extra_coefficient_that_makes_the_matrix_singular_is_a_value_error(rhs):
    with pytest.raises(ValueError, match="singular"):
        solve_tridiagonal_with_entry([0.0], [2.0, 2.0], [0.0], rhs, 0, 0, -2.0)
    with pytest.raises(ValueError, match="singular"):  # [[3, 6], [1, 2]]
        solve_tridiagonal_with_entry([1.0], [3.0, 2.0], [1.0], rhs, 0, 1, 5.0)


def test_the_matrix_with_the_extra_coefficient_decides_not_the_band_alone():
    """x[i] - 4 x[i-1] = 1 grows like 4^i as a band; closed to a ring it is well conditioned with x = -1/3."""
    n = 24
    band = np.full(n - 1, -4.0), np.ones(n), np.zeros(n - 1), np.ones(n)
    np.testing.assert_allclose(solve_tridiagonal_with_entry(*band, 0, n - 1, -4.0), -1 / 3, rtol=1e-14)
    np.testing.assert_allclose(  # a singular band, [[1, 1], [1, 1]], made regular
        solve_tridiagonal_with_entry([1.0], [1.0, 1.0], [1.0], [3.0, 4.0], 0, 0, 1.0), [-1.0, 5.0], rtol=1e-14
    )
    lower = np.full(27, -4.0)  # too ill conditioned at 28 nodes, whichever argument holds the coefficient
    with pytest.raises(ValueError, match="singular"):
        TDMA(lower, np.ones(28), np.zeros(27), np.ones(28))
    lower[13] = 0.0
    with pytest.raises(ValueError, match="singular"):
        solve_tridiagonal_with_entry(lower, np.ones(28), np.zeros(27), np.ones(28), 14, 13, -4.0)


@pytest.mark.parametrize(("row", "col"), [(0, 3), (-1, 1), (3, 0)])
def test_a_position_outside_the_matrix_is_rejected(row, col):
    with pytest.raises(ValueError, match="outside a 3x3 matrix"):
        solve_tridiagonal_with_entry([1.0, 1.0], [4.0] * 3, [1.0, 1.0], [1.0] * 3, row, col, 1.0)


def test_a_position_that_is_not_an_integer_is_rejected():
    with pytest.raises(TypeError):
        solve_tridiagonal_with_entry([1.0, 1.0], [4.0] * 3, [1.0, 1.0], [1.0] * 3, 1.5, 0, 1.0)


@pytest.mark.parametrize(("in_idx", "out_idx"), [(4, 0), (0, 4), (3, 1), (2, 3), (3, 2)])
def test_loop_terms_add_exactly_the_loop_heat(in_idx, out_idx):
    """The added rows sum to Q_loop for any temperatures: each column of the matrix part sums to zero."""
    n, G_loop, Q_loop = 5, 700.0, 2500.0
    a, b, c, d = (np.zeros(n) for _ in range(4))
    extra = _add_loop_advection_terms(a, b, c, d, in_idx, out_idx, G_loop, Q_loop)
    matrix = dense(a[1:], b, c[:-1])
    matrix[in_idx, out_idx] += extra
    np.testing.assert_array_equal(matrix.sum(axis=0), 0.0)
    np.testing.assert_array_equal(matrix.sum(axis=1), 0.0)  # a uniform tank stays uniform without heat
    np.testing.assert_array_equal(d, np.where(np.arange(n) == in_idx, Q_loop, 0.0))


@pytest.mark.parametrize(("in_idx", "out_idx", "G_loop"), [(1, 1, 100.0), (0, 5, 100.0), (0, 1, 0.0), (0, 1, -1.0)])
def test_loop_terms_need_distinct_nodes_and_a_positive_flow(in_idx, out_idx, G_loop):
    with pytest.raises(ValueError):
        _add_loop_advection_terms(*(np.zeros(5) for _ in range(4)), in_idx, out_idx, G_loop, 0.0)
