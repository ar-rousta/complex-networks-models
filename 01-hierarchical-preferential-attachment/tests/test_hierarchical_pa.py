"""Unit tests for the Hierarchical Preferential Attachment (HPA) model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import hierarchical_pa as hpa  # noqa: E402


class TestHierarchicalPA(unittest.TestCase):
    def test_incremental_neighbor_quality_matches_exact_recomputation(self):
        cfg = hpa.Config(n_nodes=80, seed=101)
        _, state = hpa.simulate(cfg, return_state=True)
        expected = hpa.recompute_neighbor_q_sum(state["adj"], state["q"])
        np.testing.assert_allclose(
            state["neighbor_q_sum"], expected, rtol=1e-12, atol=1e-12
        )

    def test_simple_undirected_graph_invariants(self):
        cfg = hpa.Config(n_nodes=60, seed=102)
        metrics, state = hpa.simulate(cfg, return_state=True)
        adj = state["adj"]
        degree = state["degree"]
        for u, nbrs in enumerate(adj):
            self.assertNotIn(u, nbrs)
            self.assertEqual(len(nbrs), int(degree[u]))
            for v in nbrs:
                self.assertIn(u, adj[v])
        self.assertEqual(int(metrics["edges"]), int(degree.sum()) // 2)
        self.assertTrue(np.all((state["hierarchy"] >= 0.0) & (state["hierarchy"] < 1.0)))

    def test_deterministic_reproducibility(self):
        cfg = hpa.Config(n_nodes=50, seed=71)
        m1 = hpa.simulate(cfg)
        m2 = hpa.simulate(cfg)
        for key in m1:
            self.assertAlmostEqual(m1[key], m2[key], places=12)

    def test_ba_limit_edge_count_exact(self):
        cfg = hpa.Config(
            n_nodes=60,
            initial_nodes=5,
            new_node_links=2,
            internal_links_per_step=0,
            alpha=1.0,
            fitness_sigma=0.0,
            luck_sigma=0.0,
            hierarchy_enabled=False,
            seed=7,
        )
        metrics = hpa.simulate(cfg)
        expected_edges = 5 * 4 // 2 + (60 - 5) * 2
        self.assertEqual(int(metrics["edges"]), expected_edges)

    def test_gini_bounds(self):
        self.assertAlmostEqual(hpa.gini(np.ones(10)), 0.0, places=12)
        self.assertAlmostEqual(hpa.gini(np.zeros(10)), 0.0, places=12)
        self.assertGreater(hpa.gini(np.array([1, 1, 1, 1, 100])), 0.6)


if __name__ == "__main__":
    unittest.main()
