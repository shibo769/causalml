"""Analytic and numerical checks for the standalone FARMA prototype."""

import unittest

import numpy as np

from farma import _project, estimate_farma
from rank_one_example import run
from simulate import sample


def fit(data, seed=0, k=1, r=1):
    X, y, a, M = data
    return estimate_farma(
        X, y, treatment=a, mediator=M, rank_x=k, rank_m=r, random_state=seed
    )


def balanced(seed=23, shift=2.0):
    # A full factorial design in each regression fold. All structural errors
    # have mean zero conditional on baseline and treatment in this fixture.
    n = 32
    idx = np.random.default_rng(seed).permutation(n)
    x, a, u = np.empty((3, n))
    x[idx] = np.tile([-1.0, -1, 1, 1], 8)
    a[idx] = np.tile([0.0] * 8 + [1.0] * 8, 2)
    u[idx] = np.tile([-1.0, 1], 16)
    m = 1.0 + 0.4 * x + shift * a + u
    y = x + 3 * a + (1 + a) * m
    X = np.outer(x, np.linspace(-2, 2, 64))
    M = np.outer(m, np.linspace(0.1, 2, 96))
    return X, y, a, M


class TestFarma(unittest.TestCase):
    def test_exact_interaction_with_nonzero_control_intercept(self):
        s = fit(balanced(), seed=23)
        np.testing.assert_allclose([s.theta00, s.theta10, s.theta11], [1, 5, 9])
        np.testing.assert_allclose([s.nde, s.nie, s.te], [4, 4, 8])

    def test_zero_indirect_path_despite_interaction(self):
        s = fit(balanced(shift=0.0), seed=23)
        np.testing.assert_allclose([s.nde, s.nie, s.te], [4, 0, 4], atol=1e-12)

    def test_noisy_replications_match_independent_rank_one_example(self):
        for seed in (0, 42, 99):
            s = fit(sample(seed), seed=10000 + seed)
            np.testing.assert_allclose([s.nde, s.nie, s.te], run(seed), atol=1e-12)

    def test_two_factors_per_panel_with_rotation_and_negative_direct_effect(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(120, 2))
        a = rng.integers(0, 2, 120)
        m = np.empty_like(x)
        for fold in np.array_split(np.random.default_rng(17).permutation(120), 2):
            for arm in (0, 1):
                rows = fold[a[fold] == arm]
                design = np.column_stack([np.ones(len(rows)), x[rows]])
                u = rng.normal(size=(len(rows), 2))
                u -= design @ np.linalg.lstsq(design, u, rcond=None)[0]
                m[rows] = x[rows] + [arm, 2 * arm] + u
        y = -2 * a + x[:, 0] + m[:, 0] + a * (m[:, 0] + m[:, 1])
        X = x @ rng.normal(size=(2, 140))
        M = m @ rng.normal(size=(2, 180))
        s = fit((X, y, a, M), seed=17, k=2, r=2)
        np.testing.assert_allclose([s.nde, s.nie, s.te], [-2, 4, 2], atol=1e-11)

    def test_projection_basis_excludes_regression_rows(self):
        panel = np.array([[-1., 0.], [1., 0.], [0., 0.], [3., 1e6], [5., -1e6]])
        scores = _project(panel, np.arange(3), np.arange(3, 5), 1, "X")
        np.testing.assert_allclose(abs(scores[:, 0]), np.array([3, 5]) / np.sqrt(2))

    def test_repeatable_without_modifying_inputs(self):
        data = sample(7)
        before = [z.copy() for z in data]
        s = fit(data)
        self.assertEqual(s, fit(data))
        self.assertAlmostEqual(s.te, s.nde + s.nie)
        for original, current in zip(before, data):
            np.testing.assert_array_equal(original, current)

    def test_reject_invalid_inputs(self):
        X, y, a, M = balanced()
        for data in (
            (X[:-1], y, a, M),
            (X, y[:, None], a, M),
            (X, y, a + 1, M),
            (X, y, a, M * np.nan),
            (X, y, np.zeros_like(a), M),
        ):
            with self.assertRaises(ValueError):
                fit(data)
        for invalid in (0, -2, 1.5, True, 33):
            with self.assertRaises(ValueError):
                fit((X, y, a, M), k=invalid)

    def test_reject_unavailable_training_rank(self):
        with self.assertRaisesRegex(ValueError, "training-fold rank"):
            fit(balanced(), seed=23, k=2)

    def test_reject_collinear_outcome_design(self):
        X, y, a, _ = balanced()
        with self.assertRaisesRegex(ValueError, "Rank-deficient"):
            fit((X, y, a, X), seed=23)

    def test_reject_tiny_arm(self):
        X, y, a, M = balanced()
        a[:] = 0
        a[0] = 1
        with self.assertRaisesRegex(ValueError, "Too few"):
            fit((X, y, a, M))


if __name__ == "__main__":
    unittest.main()
