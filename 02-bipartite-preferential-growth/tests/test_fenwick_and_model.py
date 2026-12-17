"""Unit tests for FenwickTree and the growing bipartite podcast network model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import bipartite_growth as bg  # noqa: E402


class TestBipartiteGrowth(unittest.TestCase):
    def test_fenwick_tree_sampling_proportions(self):
        weights = np.array([1.0, 3.0, 6.0, 10.0])
        ft = bg.FenwickTree(len(weights))
        for i, w in enumerate(weights):
            ft.add(i, w)
        self.assertAlmostEqual(ft.total, weights.sum(), places=12)

        rng = np.random.default_rng(123)
        draws = 40_000
        counts = np.zeros(len(weights), dtype=int)
        for _ in range(draws):
            counts[ft.sample(rng)] += 1
        emp = counts / draws
        expected = weights / weights.sum()
        np.testing.assert_allclose(emp, expected, atol=0.015)

    def test_fenwick_tree_zero_weight_excluded_on_removal(self):
        ft = bg.FenwickTree(4)
        for i in range(4):
            ft.add(i, 2.0)
        # Temporarily remove index 1 (as done during without-replacement sampling).
        ft.add(1, -2.0)
        rng = np.random.default_rng(7)
        for _ in range(500):
            self.assertNotEqual(ft.sample(rng), 1)
        ft.add(1, 3.0)
        self.assertAlmostEqual(ft.total, 9.0, places=12)

    def test_theoretical_exponents_exact_identities(self):
        # At a=0, (gamma_I - 2) * (gamma_alpha - 2) == 1 for any p in (0,1), n >= 1.
        for p, n in [(0.5, 2), (0.3, 4), (0.75, 3)]:
            gp, gl = bg.theoretical_exponents(p, n, a=0.0)
            self.assertAlmostEqual((gp - 2.0) * (gl - 2.0), 1.0, places=12)
        gp0, gl0 = bg.theoretical_exponents(0.5, 2, 0.0)
        gp1, gl1 = bg.theoretical_exponents(0.5, 2, 1.0)
        self.assertAlmostEqual(gp0, 4.0, places=12)
        self.assertAlmostEqual(gl0, 2.5, places=12)
        self.assertAlmostEqual(gp1, 5.0, places=12)
        self.assertAlmostEqual(gl1, 3.0, places=12)

    def test_simulation_structural_invariants_and_reproducibility(self):
        p_deg1, l_deg1, _ = bg.simulate_network_with_history(
            T=2000, p=0.5, n=2, a=1.0, seed=99, n_samples=3, n_checkpoints=50
        )
        p_deg2, l_deg2, _ = bg.simulate_network_with_history(
            T=2000, p=0.5, n=2, a=1.0, seed=99, n_samples=3, n_checkpoints=50
        )
        np.testing.assert_array_equal(p_deg1, p_deg2)
        np.testing.assert_array_equal(l_deg1, l_deg2)
        self.assertEqual(int(p_deg1.sum()), int(l_deg1.sum()))
        self.assertEqual(len(p_deg1) + len(l_deg1), 2 * 2 + 2000)
        self.assertGreaterEqual(int(p_deg1.min()), 2)
        self.assertGreaterEqual(int(l_deg1.min()), 1)


if __name__ == "__main__":
    unittest.main()
