"""Hierarchical Preferential Attachment (HPA) evolving network model.

Consolidated, reproducible implementation of the status-constrained
preferential-attachment model with endogenous node hierarchy, latent talent
and fitness, stochastic luck, and internal link formation.

Runs:
  - 5-scenario controlled ablation study across 8 seeds (71..78)
  - Preferential-attachment exponent sweep (alpha in {0.6, 0.8, 1.0})
  - CSV summary export and 6 matplotlib figures

Usage:
  python src/hierarchical_pa.py
  python src/hierarchical_pa.py --mode ablation
  python src/hierarchical_pa.py --mode alpha --no-plots
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.stats import rankdata, spearmanr


DEFAULT_SEEDS = tuple(range(71, 79))
DEFAULT_ALPHAS = (0.6, 0.8, 1.0)


def logistic(x: np.ndarray | float) -> np.ndarray | float:
    x_clipped = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def gini(values: np.ndarray) -> float:
    x = np.sort(np.asarray(values, dtype=float))
    if x.size == 0 or np.all(x == 0):
        return 0.0
    n = x.size
    return float((2.0 * np.sum(np.arange(1, n + 1) * x) / (n * np.sum(x))) - (n + 1) / n)


@dataclass(frozen=True)
class Config:
    n_nodes: int = 1000
    initial_nodes: int = 5
    new_node_links: int = 2
    internal_links_per_step: int = 3
    alpha: float = 0.6
    neighbor_quality_weight: float = 0.8
    quality_scale: float = 5.0
    hierarchy_scale: float = 8.0
    talent_in_hierarchy: float = 3.0
    access_offset: float = 0.25
    access_temperature: float = 0.22
    acceptance_offset: float = 0.35
    acceptance_temperature: float = 0.30
    access_talent_weight: float = 0.35
    acceptance_talent_weight: float = 0.20
    fitness_sigma: float = 0.8
    luck_sigma: float = 0.6
    hierarchy_enabled: bool = True
    seed: int = 1


def recompute_neighbor_q_sum(adj: List[set[int]], q: np.ndarray) -> np.ndarray:
    """Reference O(N + E) recomputation of neighbor quality sums for testing."""
    out = np.zeros(len(adj), dtype=float)
    for i, nbrs in enumerate(adj):
        out[i] = sum(q[j] for j in nbrs)
    return out


def simulate(
    cfg: Config, return_state: bool = False
) -> Dict[str, float] | Tuple[Dict[str, float], Dict[str, object]]:
    """Run one realization of the hierarchical preferential-attachment model."""
    if cfg.initial_nodes < 2:
        raise ValueError("initial_nodes must be at least 2")
    if cfg.n_nodes < 2 * cfg.initial_nodes:
        raise ValueError("n_nodes must be at least 2 * initial_nodes")
    if cfg.new_node_links < 0 or cfg.internal_links_per_step < 0:
        raise ValueError("new_node_links and internal_links_per_step must be non-negative")

    rng = np.random.default_rng(cfg.seed)
    m0, N = cfg.initial_nodes, cfg.n_nodes

    # Preallocate state arrays to avoid per-step array reallocations.
    adj: List[set[int]] = [set() for _ in range(N)]
    degree = np.zeros(N, dtype=float)
    q = np.zeros(N, dtype=float)
    neighbor_q_sum = np.zeros(N, dtype=float)
    talent = np.zeros(N, dtype=float)
    fitness = np.zeros(N, dtype=float)
    birth = np.zeros(N, dtype=int)

    # Initial complete graph K_{m0}.
    for i in range(m0):
        adj[i] = set(range(m0)) - {i}
    degree[:m0] = float(m0 - 1)

    z_init = rng.normal(size=m0)
    talent[:m0] = logistic(z_init)
    fitness[:m0] = np.exp(cfg.fitness_sigma * z_init - 0.5 * cfg.fitness_sigma**2)
    q[:m0] = degree[:m0] / (degree[:m0] + cfg.quality_scale)
    for i in range(m0):
        neighbor_q_sum[i] = sum(q[j] for j in adj[i])

    def hierarchy_active(active_n: int) -> np.ndarray:
        deg = degree[:active_n]
        qbar = np.divide(
            neighbor_q_sum[:active_n],
            deg,
            out=np.zeros(active_n, dtype=float),
            where=deg > 0,
        )
        score = deg * (1.0 + cfg.neighbor_quality_weight * qbar)
        score = score + cfg.talent_in_hierarchy * talent[:active_n]
        return score / (score + cfg.hierarchy_scale)

    def add_edge(u: int, v: int) -> bool:
        if u == v or v in adj[u]:
            return False
        old_qu, old_qv = q[u], q[v]
        adj[u].add(v)
        adj[v].add(u)
        degree[u] += 1.0
        degree[v] += 1.0
        q[u] = degree[u] / (degree[u] + cfg.quality_scale)
        q[v] = degree[v] / (degree[v] + cfg.quality_scale)

        neighbor_q_sum[u] += old_qv
        neighbor_q_sum[v] += old_qu
        delta_u, delta_v = q[u] - old_qu, q[v] - old_qv
        for w in adj[u]:
            neighbor_q_sum[w] += delta_u
        for w in adj[v]:
            neighbor_q_sum[w] += delta_v
        return True

    def choose_target(source: int, candidates: np.ndarray, active_n: int) -> int:
        h = hierarchy_active(active_n)
        source_luck = rng.normal(0.0, cfg.luck_sigma)
        target_luck = rng.lognormal(
            mean=-0.5 * cfg.luck_sigma**2,
            sigma=cfg.luck_sigma,
            size=len(candidates),
        )

        if cfg.hierarchy_enabled:
            access = logistic(
                (
                    h[source]
                    + cfg.access_talent_weight * talent[source]
                    + source_luck
                    + cfg.access_offset
                    - h[candidates]
                )
                / cfg.access_temperature
            )
            acceptance = logistic(
                (
                    h[source]
                    + cfg.acceptance_talent_weight * talent[source]
                    + source_luck
                    + cfg.acceptance_offset
                    - h[candidates]
                )
                / cfg.acceptance_temperature
            )
        else:
            access = 1.0
            acceptance = 1.0

        weights = (
            (degree[candidates] + 1.0) ** cfg.alpha
            * fitness[candidates]
            * target_luck
            * access
            * acceptance
        )
        total = float(np.sum(weights))
        if not np.isfinite(total) or total <= 0.0:
            return int(rng.choice(candidates))
        return int(rng.choice(candidates, p=weights / total))

    mid_snapshot = None
    for t in range(m0, N):
        active_n = t + 1
        z_new = float(rng.normal())
        talent[t] = float(logistic(z_new))
        fitness[t] = float(np.exp(cfg.fitness_sigma * z_new - 0.5 * cfg.fitness_sigma**2))
        birth[t] = t

        # Newcomer creates m links to existing nodes.
        for _ in range(cfg.new_node_links):
            candidates = np.array(
                [i for i in range(t) if i not in adj[t]], dtype=int
            )
            if candidates.size:
                target = choose_target(t, candidates, active_n)
                add_edge(t, target)

        # Internal link formation among currently present nodes.
        for _ in range(cfg.internal_links_per_step):
            source = int(rng.integers(0, active_n))
            candidates = np.array(
                [i for i in range(active_n) if i != source and i not in adj[source]],
                dtype=int,
            )
            if candidates.size:
                target = choose_target(source, candidates, active_n)
                add_edge(source, target)

        if t == N // 2:
            mid_snapshot = hierarchy_active(active_n).copy()

    G = nx.Graph()
    G.add_nodes_from(range(N))
    edges = [(i, j) for i in range(N) for j in adj[i] if j > i]
    G.add_edges_from(edges)
    h_final = hierarchy_active(N)
    d = degree.astype(int)

    # Tie-aware cohort rank mobility for nodes already present at midpoint.
    assert mid_snapshot is not None
    cohort_n = len(mid_snapshot)
    mid_rank = (rankdata(mid_snapshot, method="average") - 1.0) / (cohort_n - 1)
    final_cohort_h = h_final[:cohort_n]
    final_rank = (rankdata(final_cohort_h, method="average") - 1.0) / (cohort_n - 1)
    bottom_half = mid_rank <= 0.5
    bottom_to_top_quartile = float(np.mean(final_rank[bottom_half] >= 0.75))
    bottom_to_top_decile = float(np.mean(final_rank[bottom_half] >= 0.90))
    rank_corr = float(spearmanr(mid_snapshot, final_cohort_h).statistic)

    top_n = max(1, int(0.10 * N))
    top_indices = np.argsort(h_final)[-top_n:]
    edge_h_gaps = np.array([abs(h_final[u] - h_final[v]) for u, v in edges])

    metrics = {
        "edges": float(len(edges)),
        "mean_degree": float(np.mean(d)),
        "max_degree": float(np.max(d)),
        "degree_gini": gini(d),
        "top_1pct_degree_share": float(
            np.sum(np.sort(d)[-max(1, int(0.01 * N)):]) / np.sum(d)
        ),
        "degree_assortativity": float(nx.degree_assortativity_coefficient(G)),
        "mean_edge_hierarchy_gap": float(np.mean(edge_h_gaps)),
        "rank_spearman": rank_corr,
        "mean_abs_rank_percentile_move": float(np.mean(np.abs(final_rank - mid_rank))),
        "bottom50_to_top25": bottom_to_top_quartile,
        "bottom50_to_top10": bottom_to_top_decile,
        "young_share_final_top10pct": float(np.mean(birth[top_indices] >= N / 2)),
        "mean_talent_final_top10pct": float(np.mean(talent[top_indices])),
    }

    if return_state:
        state = {
            "adj": adj,
            "degree": degree,
            "q": q,
            "neighbor_q_sum": neighbor_q_sum,
            "hierarchy": h_final,
            "graph": G,
        }
        return metrics, state
    return metrics


def ablation_scenarios(base: Config = Config()) -> Dict[str, Config]:
    return {
        "Hierarchy only": replace(
            base,
            talent_in_hierarchy=0.0,
            access_talent_weight=0.0,
            acceptance_talent_weight=0.0,
            fitness_sigma=0.0,
            luck_sigma=0.0,
        ),
        "Talent only": replace(base, luck_sigma=0.0),
        "Luck only": replace(
            base,
            talent_in_hierarchy=0.0,
            access_talent_weight=0.0,
            acceptance_talent_weight=0.0,
            fitness_sigma=0.0,
        ),
        "Talent + luck": base,
        "No hierarchy": replace(base, hierarchy_enabled=False),
    }


def run_ablation_study(
    seeds: Tuple[int, ...] = DEFAULT_SEEDS, base: Config = Config()
) -> List[Dict[str, float | str]]:
    metric_map = [
        ("degree_gini", "gini_degree"),
        ("top_1pct_degree_share", "top_1pct_degree_share"),
        ("degree_assortativity", "degree_assortativity"),
        ("mean_edge_hierarchy_gap", "mean_edge_hierarchy_gap"),
        ("rank_spearman", "rank_spearman"),
        ("mean_abs_rank_percentile_move", "mean_abs_rank_percentile_move"),
        ("bottom50_to_top25", "bottom50_to_top25"),
        ("young_share_final_top10pct", "young_share_final_top10pct"),
        ("mean_talent_final_top10pct", "mean_talent_final_top10pct"),
        ("max_degree", "max_degree"),
    ]
    rows: List[Dict[str, float | str]] = []
    for name, template in ablation_scenarios(base).items():
        runs = [simulate(replace(template, seed=s)) for s in seeds]
        row: Dict[str, float | str] = {"scenario": name}
        for src_key, out_key in metric_map:
            vals = np.array([r[src_key] for r in runs], dtype=float)
            row[f"{out_key}_mean"] = float(vals.mean())
            row[f"{out_key}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return rows


def run_alpha_sweep(
    alphas: Tuple[float, ...] = DEFAULT_ALPHAS,
    seeds: Tuple[int, ...] = DEFAULT_SEEDS,
    base: Config = Config(),
) -> List[Dict[str, float]]:
    metrics = [
        "degree_gini",
        "top_1pct_degree_share",
        "degree_assortativity",
        "max_degree",
        "bottom50_to_top25",
        "young_share_final_top10pct",
        "rank_spearman",
        "mean_edge_hierarchy_gap",
    ]
    rows: List[Dict[str, float]] = []
    for alpha in alphas:
        runs = [simulate(replace(base, alpha=alpha, seed=s)) for s in seeds]
        row: Dict[str, float] = {"alpha": float(alpha)}
        for m in metrics:
            vals = np.array([r[m] for r in runs], dtype=float)
            row[f"{m}_mean"] = float(vals.mean())
            row[f"{m}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return rows


def write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_ablation_figures(rows: List[Dict[str, float | str]], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    labels = [str(r["scenario"]) for r in rows]
    x = np.arange(len(labels))

    specs = [
        (
            "gini_degree_mean",
            "gini_degree_sd",
            1.0,
            "Degree Gini coefficient",
            "Degree inequality across model ablations",
            "gini_ablation.png",
            "#2B5B84",
        ),
        (
            "degree_assortativity_mean",
            "degree_assortativity_sd",
            1.0,
            "Degree assortativity (Pearson r)",
            "Degree assortativity across model ablations",
            "assortativity_ablation.png",
            "#3B7A57",
        ),
        (
            "bottom50_to_top25_mean",
            "bottom50_to_top25_sd",
            100.0,
            "Bottom-50% to top-25% mobility (%)",
            "Fixed-cohort upward rank mobility across ablations",
            "mobility_ablation.png",
            "#9B4D6A",
        ),
    ]

    for mean_key, sd_key, scale, ylabel, title, filename, color in specs:
        means = np.array([float(r[mean_key]) * scale for r in rows])
        sds = np.array([float(r[sd_key]) * scale for r in rows])
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        ax.bar(x, means, yerr=sds, capsize=4, color=color, alpha=0.88, edgecolor="black", linewidth=0.6)
        if np.any(means < 0):
            ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / filename, dpi=200)
        plt.close(fig)


def plot_alpha_figures(rows: List[Dict[str, float]], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    alphas = np.array([r["alpha"] for r in rows], dtype=float)

    specs = [
        (
            "degree_gini_mean",
            "degree_gini_sd",
            1.0,
            "Degree Gini coefficient",
            r"Sensitivity of degree inequality to $\alpha$",
            "alpha_gini_sensitivity.png",
            "#2B5B84",
        ),
        (
            "bottom50_to_top25_mean",
            "bottom50_to_top25_sd",
            100.0,
            "Bottom-50% to top-25% mobility (%)",
            r"Sensitivity of upward rank mobility to $\alpha$",
            "alpha_mobility_sensitivity.png",
            "#9B4D6A",
        ),
        (
            "max_degree_mean",
            "max_degree_sd",
            1.0,
            "Maximum degree",
            r"Sensitivity of maximum degree to $\alpha$",
            "alpha_max_degree_sensitivity.png",
            "#C27D38",
        ),
    ]

    for mean_key, sd_key, scale, ylabel, title, filename, color in specs:
        means = np.array([r[mean_key] * scale for r in rows], dtype=float)
        sds = np.array([r[sd_key] * scale for r in rows], dtype=float)
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        ax.errorbar(
            alphas,
            means,
            yerr=sds,
            fmt="o-",
            capsize=4,
            linewidth=2.0,
            markersize=6,
            color=color,
        )
        ax.set_xticks(alphas)
        ax.set_xlabel(r"Preferential-attachment exponent $\alpha$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / filename, dpi=200)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run hierarchical preferential-attachment ablation and alpha-sensitivity studies."
    )
    parser.add_argument(
        "--mode",
        choices=("all", "ablation", "alpha"),
        default="all",
        help="Which experiment suite to run (default: all).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_root,
        help="Module root directory where results/ and figures/ are written.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.out_dir / "results"
    figures_dir = args.out_dir / "figures"

    if args.mode in ("all", "ablation"):
        print("Running 5-scenario ablation study (8 seeds: 71..78)...")
        ablation_rows = run_ablation_study()
        ablation_csv = results_dir / "ablation_summary.csv"
        write_csv(ablation_rows, ablation_csv)
        print(f"Saved: {ablation_csv}")
        for row in ablation_rows:
            print(
                f"  {row['scenario']:16s} | Gini={row['gini_degree_mean']:.4f}+/-{row['gini_degree_sd']:.4f} "
                f"| r={row['degree_assortativity_mean']:.4f} "
                f"| mobility={100*row['bottom50_to_top25_mean']:.2f}%"
            )
        if not args.no_plots:
            plot_ablation_figures(ablation_rows, figures_dir)
            print(f"Saved ablation figures in: {figures_dir}")

    if args.mode in ("all", "alpha"):
        print("\nRunning alpha-sensitivity sweep (alpha in {0.6, 0.8, 1.0}, 8 seeds: 71..78)...")
        alpha_rows = run_alpha_sweep()
        alpha_csv = results_dir / "alpha_sensitivity.csv"
        write_csv(alpha_rows, alpha_csv)
        print(f"Saved: {alpha_csv}")
        for row in alpha_rows:
            print(
                f"  alpha={row['alpha']:.1f} | Gini={row['degree_gini_mean']:.4f}+/-{row['degree_gini_sd']:.4f} "
                f"| max_k={row['max_degree_mean']:.1f} "
                f"| mobility={100*row['bottom50_to_top25_mean']:.2f}%"
            )
        if not args.no_plots:
            plot_alpha_figures(alpha_rows, figures_dir)
            print(f"Saved alpha-sensitivity figures in: {figures_dir}")


if __name__ == "__main__":
    main()
