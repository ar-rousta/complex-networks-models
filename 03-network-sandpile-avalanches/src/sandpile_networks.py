"""Network Sandpile Avalanche Dynamics (Erdos-Renyi vs. Scale-Free Configuration Model).

Numba-accelerated CSR circular-queue implementation of grain-redistribution
sandpile avalanches with explicit mass-conservation auditing and transient
loading diagnostics.

Modeling convention:
  - Each node i has bucket capacity C_i = k_i (its degree).
  - At each perturbation, one grain is added to a uniformly random node.
  - When grains[u] >= k_u, all grains currently in node u are emptied and each
    grain independently chooses a uniformly random adjacent stub; with
    probability epsilon the grain is dissipated during transfer.
  - Avalanche size s is the count of DISTINCT nodes that topple at least once.

Usage:
  python src/sandpile_networks.py
  python src/sandpile_networks.py --steps 10000 --epsilon 1e-4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from numba import njit


DEFAULT_N = 1000
DEFAULT_STEPS = 10_000
DEFAULT_MEAN_DEGREE = 2
DEFAULT_EPSILON = 1e-4
DEFAULT_GAMMA = 2.5
DEFAULT_K_MIN = 1
DEFAULT_K_MAX = 999
SEED_ER_START = 10000
SEED_SF = 54321
SEED_DYNAMICS_ER = 20261216
SEED_DYNAMICS_SF = 20261217


@njit
def simulate_sandpile(offsets, neighbors, degrees, n_steps, epsilon, seed):
    """Run grain addition and avalanche relaxation on a fixed CSR graph."""
    np.random.seed(seed)
    n = len(degrees)
    grains = np.zeros(n, dtype=np.int64)
    in_queue = np.zeros(n, dtype=np.uint8)
    seen = np.zeros(n, dtype=np.uint8)
    queue = np.empty(n + 1, dtype=np.int64)

    avalanche_sizes = np.zeros(n_steps, dtype=np.int64)
    topplings_by_step = np.zeros(n_steps, dtype=np.int64)
    load_by_step = np.zeros(n_steps, dtype=np.int64)
    lost_by_step = np.zeros(n_steps, dtype=np.int64)

    total_transfers = 0
    total_lost = 0
    isolated_absorptions = 0
    max_queue_length = 0

    for t in range(n_steps):
        i = np.random.randint(0, n)
        grains[i] += 1

        head = 0
        tail = 0
        qcount = 0
        avalanche_size = 0
        topplings = 0
        lost_this_step = 0

        if degrees[i] == 0:
            if seen[i] == 0:
                seen[i] = 1
                avalanche_size += 1
            isolated_absorptions += grains[i]
            grains[i] = 0
        elif grains[i] >= degrees[i] and in_queue[i] == 0:
            queue[tail] = i
            tail = (tail + 1) % (n + 1)
            qcount += 1
            in_queue[i] = 1

        while qcount > 0:
            u = queue[head]
            head = (head + 1) % (n + 1)
            qcount -= 1
            in_queue[u] = 0

            if degrees[u] == 0:
                isolated_absorptions += grains[u]
                grains[u] = 0
                continue

            if grains[u] < degrees[u]:
                continue

            if seen[u] == 0:
                seen[u] = 1
                avalanche_size += 1

            amount = grains[u]
            grains[u] = 0
            topplings += 1

            for _ in range(amount):
                if np.random.random() < epsilon:
                    total_lost += 1
                    lost_this_step += 1
                else:
                    total_transfers += 1
                    pos = offsets[u] + np.random.randint(0, degrees[u])
                    v = neighbors[pos]
                    grains[v] += 1

                    if degrees[v] == 0:
                        isolated_absorptions += grains[v]
                        grains[v] = 0
                    elif grains[v] >= degrees[v] and in_queue[v] == 0:
                        queue[tail] = v
                        tail = (tail + 1) % (n + 1)
                        qcount += 1
                        in_queue[v] = 1

            if qcount > max_queue_length:
                max_queue_length = qcount

        avalanche_sizes[t] = avalanche_size
        topplings_by_step[t] = topplings
        lost_by_step[t] = lost_this_step

        total_load = 0
        for j in range(n):
            seen[j] = 0
            total_load += grains[j]
        load_by_step[t] = total_load

    return (
        avalanche_sizes,
        topplings_by_step,
        load_by_step,
        lost_by_step,
        grains,
        total_transfers,
        total_lost,
        isolated_absorptions,
        max_queue_length,
    )


def generate_er_network(
    n: int = DEFAULT_N,
    mean_degree: int = DEFAULT_MEAN_DEGREE,
    seed_start: int = SEED_ER_START,
):
    """Generate G(N, p) selecting the first reproducible seed with exact target edge count."""
    if n < 2:
        raise ValueError("n must be at least 2")
    if mean_degree < 0 or mean_degree > n - 1:
        raise ValueError("mean_degree must be between 0 and n - 1")
    if (n * mean_degree) % 2 != 0:
        raise ValueError("n * mean_degree must be even")
    p = mean_degree / (n - 1)
    target_edges = n * mean_degree // 2
    for seed in range(seed_start, seed_start + 100_000):
        graph = nx.gnp_random_graph(n, p, seed=seed)
        if graph.number_of_edges() == target_edges:
            return graph, p, seed
    raise RuntimeError("Could not find an ER realization with the target edge count.")


def generate_powerlaw_degree_sequence(
    n: int = DEFAULT_N,
    gamma: float = DEFAULT_GAMMA,
    k_min: int = DEFAULT_K_MIN,
    k_max: int = DEFAULT_K_MAX,
    target_sum: int | None = None,
    seed: int = SEED_SF,
) -> np.ndarray:
    """Sample a truncated discrete power law and adjust finite-sample sum to target_sum."""
    if n < 2:
        raise ValueError("n must be at least 2")
    if target_sum is None:
        target_sum = 2 * n
    if target_sum % 2 != 0:
        raise ValueError("target_sum must be even for configuration-model stub pairing")
    if target_sum < n * k_min:
        raise ValueError("target_sum must be at least n * k_min")
    rng = np.random.default_rng(seed)
    k_values = np.arange(k_min, min(k_max, n - 1) + 1)
    weights = k_values.astype(float) ** (-gamma)
    probabilities = weights / weights.sum()
    degrees = rng.choice(k_values, size=n, p=probabilities).astype(np.int64)

    difference = int(target_sum - degrees.sum())
    if difference > 0:
        adjustment_probabilities = degrees.astype(float) ** 0.35
        adjustment_probabilities /= adjustment_probabilities.sum()
        degrees += rng.multinomial(difference, adjustment_probabilities)
    elif difference < 0:
        reductions = -difference
        while reductions > 0:
            eligible = np.flatnonzero(degrees > k_min)
            reduction_probabilities = degrees[eligible].astype(float) ** 0.5
            reduction_probabilities /= reduction_probabilities.sum()
            chosen = rng.choice(eligible, p=reduction_probabilities)
            degrees[chosen] -= 1
            reductions -= 1

    assert int(degrees.sum()) == target_sum
    assert np.all(degrees >= k_min)
    return degrees


def graph_to_csr(graph: nx.Graph, n: int) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(n + 1, dtype=np.int64)
    adjacent = []
    for node in range(n):
        adjacent.extend(list(graph.neighbors(node)))
        offsets[node + 1] = len(adjacent)
    return offsets, np.asarray(adjacent, dtype=np.int64)


def configuration_model_csr(
    degrees: np.ndarray, seed: int = SEED_SF
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair stubs uniformly; retain self-loops and parallel edges per standard CM."""
    if np.any(degrees < 0) or int(degrees.sum()) % 2 != 0:
        raise ValueError("degrees must be non-negative with an even sum")
    rng = np.random.default_rng(seed)
    stubs = np.repeat(np.arange(len(degrees), dtype=np.int64), degrees)
    rng.shuffle(stubs)
    edges = stubs.reshape(-1, 2)

    n = len(degrees)
    adjacency_counts = (
        np.bincount(edges[:, 0], minlength=n) + np.bincount(edges[:, 1], minlength=n)
    )
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(adjacency_counts, out=offsets[1:])

    neighbors = np.empty(int(offsets[-1]), dtype=np.int64)
    cursor = offsets[:-1].copy()
    for u, v in edges:
        neighbors[cursor[u]] = v
        cursor[u] += 1
        neighbors[cursor[v]] = u
        cursor[v] += 1
    return edges, offsets, neighbors


def empirical_distribution(values: np.ndarray) -> np.ndarray:
    support, counts = np.unique(values, return_counts=True)
    return np.column_stack((support, counts, counts / len(values)))


def summarize_avalanche_sizes(values: np.ndarray) -> dict:
    positive = values[values > 0]
    return {
        "number_of_trials": int(values.size),
        "zero_size_count": int(np.sum(values == 0)),
        "nonzero_count": int(positive.size),
        "mean_all_trials": float(np.mean(values)),
        "mean_nonzero": float(np.mean(positive)) if positive.size else None,
        "median_nonzero": float(np.median(positive)) if positive.size else None,
        "p90_nonzero": float(np.percentile(positive, 90)) if positive.size else None,
        "p95_nonzero": float(np.percentile(positive, 95)) if positive.size else None,
        "p99_nonzero": float(np.percentile(positive, 99)) if positive.size else None,
        "maximum": int(np.max(values)),
        "count_at_maximum": int(np.sum(values == np.max(values))),
    }


def save_network_outputs(results_dir: Path, er_graph, er_degrees, sf_edges, sf_degrees) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        results_dir / "ER_edges.csv",
        np.asarray(list(er_graph.edges()), dtype=np.int64),
        fmt="%d", delimiter=",", header="source,target", comments="",
    )
    np.savetxt(
        results_dir / "SF_configuration_edges.csv",
        sf_edges, fmt="%d", delimiter=",", header="source,target", comments="",
    )
    np.savetxt(
        results_dir / "ER_degree_sequence.csv",
        er_degrees, fmt="%d", delimiter=",", header="degree", comments="",
    )
    np.savetxt(
        results_dir / "SF_degree_sequence.csv",
        sf_degrees, fmt="%d", delimiter=",", header="degree", comments="",
    )


def save_simulation_outputs(results_dir: Path, name: str, result, n_steps: int) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    (
        sizes, topplings, loads, lost_steps, final_grains,
        transfers, lost, absorbed, max_queue,
    ) = result
    np.savetxt(
        results_dir / f"{name}_avalanche_sizes.csv",
        sizes, fmt="%d", delimiter=",", header="avalanche_size", comments="",
    )
    np.savetxt(
        results_dir / f"{name}_topplings_per_step.csv",
        topplings, fmt="%d", delimiter=",", header="topplings", comments="",
    )
    np.savetxt(
        results_dir / f"{name}_load_per_step.csv",
        loads, fmt="%d", delimiter=",", header="total_grains_after_avalanche", comments="",
    )
    np.savetxt(
        results_dir / f"{name}_lost_per_step.csv",
        lost_steps, fmt="%d", delimiter=",", header="lost_grains", comments="",
    )
    np.savetxt(
        results_dir / f"{name}_avalanche_distribution_all.csv",
        empirical_distribution(sizes),
        fmt=["%d", "%d", "%.12g"],
        delimiter=",",
        header="avalanche_size,count,probability",
        comments="",
    )
    after_slice = sizes[1000:] if len(sizes) > 1000 else sizes
    np.savetxt(
        results_dir / f"{name}_avalanche_distribution_after_1000.csv",
        empirical_distribution(after_slice),
        fmt=["%d", "%d", "%.12g"],
        delimiter=",",
        header="avalanche_size,count,probability",
        comments="",
    )

    return {
        "all_trials": summarize_avalanche_sizes(sizes),
        "first_1000": summarize_avalanche_sizes(sizes[: min(1000, len(sizes))]),
        "last_1000": summarize_avalanche_sizes(sizes[-min(1000, len(sizes)):]),
        "after_first_1000": summarize_avalanche_sizes(after_slice),
        "total_toppling_events": int(topplings.sum()),
        "successful_grain_transfers": int(transfers),
        "lost_grains": int(lost),
        "isolated_node_absorptions": int(absorbed),
        "final_grains_in_network": int(final_grains.sum()),
        "mass_balance_error": int(n_steps - lost - absorbed - final_grains.sum()),
        "maximum_queue_length": int(max_queue),
    }


def save_figures(
    figures_dir: Path,
    er_degrees,
    sf_degrees,
    er_sizes,
    sf_sizes,
    er_load,
    sf_load,
    n_nodes: int,
    n_steps: int,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7.5, 5.2))
    for label, degrees in [("Erdos-Renyi", er_degrees), ("Scale-free", sf_degrees)]:
        k, counts = np.unique(degrees[degrees > 0], return_counts=True)
        plt.loglog(k, counts / n_nodes, marker="o", linestyle="none", label=label)
    plt.xlabel("Degree k")
    plt.ylabel("P(k)")
    plt.title("Degree distributions")
    plt.legend()
    plt.grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "01_degree_distributions.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7.5, 5.2))
    for label, sizes in [("Erdos-Renyi", er_sizes), ("Scale-free", sf_sizes)]:
        s, counts = np.unique(sizes[sizes > 0], return_counts=True)
        plt.loglog(s, counts / n_steps, marker="o", linestyle="none", label=label)
    plt.xlabel("Avalanche size s")
    plt.ylabel("P(s)")
    plt.title(f"Avalanche-size distribution (all {n_steps:,} perturbations)")
    plt.legend()
    plt.grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "02_avalanche_distribution.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7.5, 5.2))
    for label, sizes in [("Erdos-Renyi", er_sizes), ("Scale-free", sf_sizes)]:
        positive = sizes[sizes > 0]
        support = np.unique(positive)
        ccdf = np.array([(positive >= value).mean() for value in support])
        plt.loglog(support, ccdf, marker="o", linestyle="none", label=label)
    plt.xlabel("Avalanche size s")
    plt.ylabel("P(S >= s | S > 0)")
    plt.title("Complementary cumulative avalanche distribution")
    plt.legend()
    plt.grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "03_avalanche_ccdf.png", dpi=180)
    plt.close()

    window = min(100, n_steps)
    plt.figure(figsize=(8, 5.2))
    for label, sizes in [("Erdos-Renyi", er_sizes), ("Scale-free", sf_sizes)]:
        rolling = np.convolve(sizes, np.ones(window) / window, mode="valid")
        plt.plot(np.arange(window, len(sizes) + 1), rolling, label=label)
    plt.xlabel("Perturbation number")
    plt.ylabel(f"Rolling mean avalanche size ({window}-step window)")
    plt.title("Transient build-up of avalanche sizes")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "04_rolling_avalanche_size.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5.2))
    plt.plot(np.arange(1, n_steps + 1), er_load, label="Erdos-Renyi")
    plt.plot(np.arange(1, n_steps + 1), sf_load, label="Scale-free")
    plt.xlabel("Perturbation number")
    plt.ylabel("Total grains remaining in network")
    plt.title("Accumulation of grains in the network")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "05_total_grain_load.png", dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run sandpile avalanche dynamics on ER and scale-free configuration-model networks."
    )
    parser.add_argument("--n-nodes", type=int, default=DEFAULT_N)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--mean-degree", type=int, default=DEFAULT_MEAN_DEGREE)
    parser.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--out-dir", type=Path, default=default_root)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be at least 1")
    if not 0.0 <= args.epsilon <= 1.0:
        raise ValueError("--epsilon must be between 0 and 1")
    results_dir = args.out_dir / "results"
    figures_dir = args.out_dir / "figures"

    G_er, p_er, er_seed = generate_er_network(args.n_nodes, args.mean_degree)
    er_degrees = np.array([degree for _, degree in G_er.degree()], dtype=np.int64)
    er_offsets, er_neighbors = graph_to_csr(G_er, args.n_nodes)

    sf_degrees = generate_powerlaw_degree_sequence(
        n=args.n_nodes,
        gamma=args.gamma,
        k_min=DEFAULT_K_MIN,
        k_max=args.n_nodes - 1,
        target_sum=args.n_nodes * args.mean_degree,
    )
    sf_edges, sf_offsets, sf_neighbors = configuration_model_csr(sf_degrees)
    G_sf = nx.MultiGraph()
    G_sf.add_nodes_from(range(args.n_nodes))
    G_sf.add_edges_from(map(tuple, sf_edges))

    er_result = simulate_sandpile(
        er_offsets, er_neighbors, er_degrees, args.steps, args.epsilon, SEED_DYNAMICS_ER
    )
    sf_result = simulate_sandpile(
        sf_offsets, sf_neighbors, sf_degrees, args.steps, args.epsilon, SEED_DYNAMICS_SF
    )

    save_network_outputs(results_dir, G_er, er_degrees, sf_edges, sf_degrees)
    er_stats = save_simulation_outputs(results_dir, "ER", er_result, args.steps)
    sf_stats = save_simulation_outputs(results_dir, "SF", sf_result, args.steps)

    er_components = list(nx.connected_components(G_er))
    sf_components = list(nx.connected_components(G_sf))
    summary = {
        "parameters": {
            "N": args.n_nodes,
            "mean_degree_target": args.mean_degree,
            "perturbations_per_network": args.steps,
            "dissipation_probability_per_grain": args.epsilon,
            "scale_free_input_exponent": args.gamma,
            "scale_free_k_min": DEFAULT_K_MIN,
            "scale_free_k_max_sampling": args.n_nodes - 1,
            "grain_routing_convention": "Each grain independently chooses a uniformly random adjacent stub.",
            "isolated_ER_node_convention": "A selected isolate contributes one unstable node (s=1); its grain is absorbed.",
        },
        "ER_network": {
            "N": args.n_nodes,
            "E": G_er.number_of_edges(),
            "p": p_er,
            "seed": er_seed,
            "mean_degree": float(er_degrees.mean()),
            "degree_std": float(er_degrees.std()),
            "min_degree": int(er_degrees.min()),
            "max_degree": int(er_degrees.max()),
            "isolates": int(np.sum(er_degrees == 0)),
            "components": len(er_components),
            "giant_component": max(map(len, er_components)),
        },
        "SF_network": {
            "N": args.n_nodes,
            "E": int(len(sf_edges)),
            "seed": SEED_SF,
            "gamma_input": args.gamma,
            "mean_degree": float(sf_degrees.mean()),
            "degree_std": float(sf_degrees.std()),
            "min_degree": int(sf_degrees.min()),
            "max_degree": int(sf_degrees.max()),
            "isolates": int(np.sum(sf_degrees == 0)),
            "components": len(sf_components),
            "giant_component": max(map(len, sf_components)),
            "self_loops": int(np.sum(sf_edges[:, 0] == sf_edges[:, 1])),
            "parallel_edges_allowed": True,
        },
        "simulation": {"ER": er_stats, "SF": sf_stats},
    }

    if not args.no_plots:
        save_figures(
            figures_dir, er_degrees, sf_degrees,
            er_result[0], sf_result[0], er_result[2], sf_result[2],
            args.n_nodes, args.steps,
        )

    summary_path = results_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for label in ("ER", "SF"):
        res = summary["simulation"][label]
        print(f"\n{label}")
        print("  mean avalanche size:", res["all_trials"]["mean_all_trials"])
        print("  zero-size avalanches:", res["all_trials"]["zero_size_count"])
        print("  maximum avalanche:", res["all_trials"]["maximum"])
        print("  mass-balance error:", res["mass_balance_error"])
    print(f"\nSaved results to: {results_dir.resolve()}")


if __name__ == "__main__":
    main()
