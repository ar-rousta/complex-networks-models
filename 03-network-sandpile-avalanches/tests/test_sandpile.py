"""Unit tests for the Numba CSR network sandpile avalanche simulator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import sandpile_networks as sp  # noqa: E402


class TestSandpileNetworks(unittest.TestCase):
    def test_mass_conservation_on_er_and_sf(self):
        n, steps, eps = 120, 600, 1e-2
        G_er, _, _ = sp.generate_er_network(n=n, mean_degree=2, seed_start=100)
        er_deg = np.array([d for _, d in G_er.degree()], dtype=np.int64)
        er_off, er_nbr = sp.graph_to_csr(G_er, n)
        res_er = sp.simulate_sandpile(er_off, er_nbr, er_deg, steps, eps, 42)
        final_grains, lost, absorbed = int(res_er[4].sum()), int(res_er[6]), int(res_er[7])
        self.assertEqual(steps - lost - absorbed - final_grains, 0)

        sf_deg = sp.generate_powerlaw_degree_sequence(n=n, target_sum=2 * n, seed=55)
        _, sf_off, sf_nbr = sp.configuration_model_csr(sf_deg, seed=55)
        res_sf = sp.simulate_sandpile(sf_off, sf_nbr, sf_deg, steps, eps, 43)
        final_grains_sf, lost_sf, absorbed_sf = int(res_sf[4].sum()), int(res_sf[6]), int(res_sf[7])
        self.assertEqual(steps - lost_sf - absorbed_sf - final_grains_sf, 0)
        self.assertEqual(absorbed_sf, 0)

    def test_csr_degrees_and_symmetry(self):
        deg = np.array([2, 2, 2, 2], dtype=np.int64)
        edges, offsets, neighbors = sp.configuration_model_csr(deg, seed=11)
        self.assertEqual(len(edges), 4)
        np.testing.assert_array_equal(np.diff(offsets), deg)
        self.assertEqual(len(neighbors), int(deg.sum()))

    def test_isolated_node_convention(self):
        # Graph with 3 completely isolated nodes (degree 0).
        G = nx.empty_graph(3)
        deg = np.zeros(3, dtype=np.int64)
        off, nbr = sp.graph_to_csr(G, 3)
        sizes, topplings, loads, _, final_grains, transfers, lost, absorbed, _ = (
            sp.simulate_sandpile(off, nbr, deg, 25, 1e-4, 99)
        )
        np.testing.assert_array_equal(sizes, np.ones(25, dtype=np.int64))
        self.assertEqual(int(topplings.sum()), 0)
        self.assertEqual(int(transfers), 0)
        self.assertEqual(int(lost), 0)
        self.assertEqual(int(absorbed), 25)
        self.assertEqual(int(final_grains.sum()), 0)
        np.testing.assert_array_equal(loads, np.zeros(25, dtype=np.int64))

    def test_deterministic_seed_reproducibility(self):
        deg = sp.generate_powerlaw_degree_sequence(n=60, target_sum=120, seed=7)
        _, off, nbr = sp.configuration_model_csr(deg, seed=7)
        r1 = sp.simulate_sandpile(off, nbr, deg, 200, 1e-2, 1234)
        r2 = sp.simulate_sandpile(off, nbr, deg, 200, 1e-2, 1234)
        np.testing.assert_array_equal(r1[0], r2[0])
        np.testing.assert_array_equal(r1[1], r2[1])
        np.testing.assert_array_equal(r1[4], r2[4])


if __name__ == "__main__":
    unittest.main()
