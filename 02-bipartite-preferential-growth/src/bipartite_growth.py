"""Growing bipartite podcast network (producers & listeners) with Fenwick-tree sampling.

Analytical mean-field exponents for preferential attachment weights (k + a):
  C = p + n * q,   q = 1 - p
  gamma_producer = 1 + (C + a * q) / p   = 2 + (n + a) * q / p
  gamma_listener = 1 + (C + a * p) / (n * q) = 2 + (1 + a) * p / (n * q)

Usage:
  python src/bipartite_growth.py
  python src/bipartite_growth.py --steps 300000 --p 0.5 --n 2 --a-values 0 1
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np


# ============================================================
# 1. Fenwick Tree: O(log N) weighted sampling
# ============================================================

class FenwickTree:
    """Binary Indexed Tree supporting O(log N) updates and proportional sampling."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.n = int(capacity)
        self.tree = np.zeros(self.n + 1, dtype=float)
        self.total = 0.0

    def add(self, index: int, delta: float) -> None:
        """Add delta to the weight at zero-based index."""
        if not 0 <= index < self.n:
            raise IndexError("FenwickTree index is out of range")

        i = index + 1
        while i <= self.n:
            self.tree[i] += delta
            i += i & -i

        self.total += delta
        if abs(self.total) < 1e-12:
            self.total = 0.0
        if self.total < -1e-9:
            raise RuntimeError("FenwickTree total weight became negative")

    def sample(self, rng: np.random.Generator) -> int:
        """Return an index sampled with probability proportional to weight."""
        if self.total <= 0:
            raise RuntimeError("Cannot sample: total weight is not positive")

        x = rng.random() * self.total
        idx = 0
        bit = 1 << (self.n.bit_length() - 1)

        while bit:
            nxt = idx + bit
            if nxt <= self.n and self.tree[nxt] <= x:
                x -= self.tree[nxt]
                idx = nxt
            bit >>= 1

        if idx >= self.n:
            idx = self.n - 1
        return idx


# ============================================================
# 2. Bipartite network simulation
# ============================================================

def simulate_network_with_history(
    T: int,
    p: float,
    n: int,
    a: float = 0.0,
    seed: int = 42,
    n_samples: int = 5,
    n_checkpoints: int = 500,
):
    """Simulate the growing bipartite podcast network from initial seed K(n, n)."""
    if int(T) != T or T < 1:
        raise ValueError("T must be a positive integer")
    if not 0 < p < 1:
        raise ValueError("p must be strictly between 0 and 1")
    if int(n) != n or n < 1:
        raise ValueError("n must be a positive integer")
    if a < 0:
        raise ValueError("a must be non-negative")
    if int(n_samples) != n_samples or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    if int(n_checkpoints) != n_checkpoints or n_checkpoints < 1:
        raise ValueError("n_checkpoints must be a positive integer")

    T = int(T)
    n = int(n)
    n_samples = int(n_samples)
    n_checkpoints = int(n_checkpoints)
    q = 1.0 - p

    rng = np.random.default_rng(seed)

    capacity = n + T + 1
    producer_tree = FenwickTree(capacity)
    listener_tree = FenwickTree(capacity)

    producer_degree = [n] * n
    listener_degree = [n] * n
    for i in range(n):
        producer_tree.add(i, a + n)
        listener_tree.add(i, a + n)

    fractions = np.array([0.5]) if n_samples == 1 else np.linspace(0.1, 0.9, n_samples)
    targets = {
        "producer": {n + int(round(f * q * T)) for f in fractions},
        "listener": {n + int(round(f * p * T)) for f in fractions},
    }
    histories = {"producer": {}, "listener": {}}

    def register_vertex(group: str, index: int, birth_time: int, initial_degree: int) -> None:
        if index in targets[group]:
            histories[group][index] = {
                "birth": birth_time,
                "time": [birth_time],
                "degree": [initial_degree],
            }

    record_every = max(1, T // n_checkpoints)

    for step in range(T):
        t = step + 1
        if rng.random() < p:
            producer_index = producer_tree.sample(rng)
            producer_degree[producer_index] += 1
            producer_tree.add(producer_index, 1.0)

            listener_index = len(listener_degree)
            listener_degree.append(1)
            listener_tree.add(listener_index, a + 1)
            register_vertex("listener", listener_index, t, 1)
        else:
            selected_listeners = []
            for _ in range(n):
                listener_index = listener_tree.sample(rng)
                old_weight = a + listener_degree[listener_index]
                listener_tree.add(listener_index, -old_weight)
                listener_degree[listener_index] += 1
                selected_listeners.append(listener_index)

            for listener_index in selected_listeners:
                new_weight = a + listener_degree[listener_index]
                listener_tree.add(listener_index, new_weight)

            producer_index = len(producer_degree)
            producer_degree.append(n)
            producer_tree.add(producer_index, a + n)
            register_vertex("producer", producer_index, t, n)

        if t % record_every == 0 or t == T:
            for group, degree_list in (
                ("producer", producer_degree),
                ("listener", listener_degree),
            ):
                for index, history in histories[group].items():
                    if history["time"][-1] != t:
                        history["time"].append(t)
                        history["degree"].append(degree_list[index])

    for group in histories:
        for history in histories[group].values():
            history["time"] = np.asarray(history["time"], dtype=int)
            history["degree"] = np.asarray(history["degree"], dtype=int)

    for group in ("producer", "listener"):
        missing = targets[group] - set(histories[group])
        if missing:
            warnings.warn(
                f"Could not record all requested {group} samples. "
                f"Missing vertex indices: {sorted(missing)}. Try increasing T.",
                RuntimeWarning,
            )

    return (
        np.asarray(producer_degree, dtype=int),
        np.asarray(listener_degree, dtype=int),
        histories,
    )


# ============================================================
# 3. Theoretical exponents and CCDF utilities
# ============================================================

def theoretical_exponents(p: float, n: int, a: float) -> tuple[float, float]:
    q = 1.0 - p
    C = p + n * q
    gamma_producer = 1.0 + (C + a * q) / p
    gamma_listener = 1.0 + (C + a * p) / (n * q)
    return gamma_producer, gamma_listener


def empirical_ccdf(degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unique degree values and empirical P(K >= k)."""
    values, counts = np.unique(degrees, return_counts=True)
    ccdf = np.cumsum(counts[::-1])[::-1] / len(degrees)
    return values, ccdf


def fit_ccdf_powerlaw(
    degrees: np.ndarray,
    a: float,
    fit_kmin: int,
    max_quantile: float = 0.999,
    min_tail_count: int = 10,
) -> dict:
    """Descriptive log-log linear regression on empirical CCDF over a tail range."""
    values, ccdf = empirical_ccdf(degrees)
    N = len(degrees)
    kmax = float(np.quantile(degrees, max_quantile))
    mask = (values >= fit_kmin) & (values <= kmax) & (ccdf * N >= min_tail_count)

    if np.count_nonzero(mask) < 3:
        return {
            "gamma_fit": float("nan"),
            "slope": float("nan"),
            "intercept": float("nan"),
            "k_range": None,
            "n_points": int(np.count_nonzero(mask)),
        }

    x_fit = np.log(values[mask] + a)
    y_fit = np.log(ccdf[mask])
    slope, intercept = np.polyfit(x_fit, y_fit, 1)
    return {
        "gamma_fit": float(1.0 - slope),
        "slope": float(slope),
        "intercept": float(intercept),
        "k_range": [int(values[mask].min()), int(values[mask].max())],
        "n_points": int(np.count_nonzero(mask)),
    }


def plot_degree_distribution(
    degrees: np.ndarray,
    group_name: str,
    a: float,
    k0: int,
    gamma_theory: float,
    fit_kmin: int,
    max_quantile: float = 0.999,
    min_tail_count: int = 10,
    save_dir: Path | None = None,
    close_fig: bool = True,
) -> dict:
    import matplotlib.pyplot as plt

    values, ccdf = empirical_ccdf(degrees)
    fit = fit_ccdf_powerlaw(
        degrees, a=a, fit_kmin=fit_kmin,
        max_quantile=max_quantile, min_tail_count=min_tail_count,
    )

    fig, (ax_log, ax_linear) = plt.subplots(
        1, 2, figsize=(13, 5.2), constrained_layout=True
    )

    ax_log.loglog(values + a, ccdf, "o", markersize=3, label="Simulation")
    ax_linear.plot(values + a, ccdf, "o-", markersize=3, linewidth=0.8, label="Simulation")

    if np.isfinite(fit["gamma_fit"]):
        k_lo, k_hi = fit["k_range"]
        k_fit = np.geomspace(float(k_lo), float(k_hi), 150)
        ccdf_fit = np.exp(fit["intercept"]) * (k_fit + a) ** fit["slope"]
        fit_label = f"Fit: gamma = {fit['gamma_fit']:.3f}"
        ax_log.loglog(k_fit + a, ccdf_fit, "--", linewidth=2, label=fit_label)
        ax_linear.plot(k_fit + a, ccdf_fit, "--", linewidth=2, label=fit_label)
        print(
            f"{group_name}, a={a}: gamma_fit={fit['gamma_fit']:.4f}; "
            f"fit range k={fit['k_range']}; fitted values={fit['n_points']}"
        )
    else:
        print(f"{group_name}, a={a}: not enough points for a reliable fit.")

    k_theory_max = max(float(k0) * 2.0, float(np.quantile(degrees, max_quantile)))
    k_theory = np.geomspace(float(k0), k_theory_max, 250)
    ccdf_theory = ((k0 + a) / (k_theory + a)) ** (gamma_theory - 1.0)
    theory_label = f"Theory: gamma = {gamma_theory:.3f}"
    ax_log.loglog(k_theory + a, ccdf_theory, ":", linewidth=2.2, label=theory_label)
    ax_linear.plot(k_theory + a, ccdf_theory, ":", linewidth=2.2, label=theory_label)

    fig.suptitle(f"{group_name} degree distribution (CCDF), a={a}", fontsize=14)
    ax_log.set_title("Log-log scale")
    ax_log.set_xlabel(r"$k+a$")
    ax_log.set_ylabel(r"$P(K\geq k)$")
    ax_log.grid(True, which="both", alpha=0.25)
    ax_log.legend()

    ax_linear.set_title("Linear-linear scale")
    ax_linear.set_xlabel(r"$k+a$")
    ax_linear.set_ylabel(r"$P(K\geq k)$")
    ax_linear.set_ylim(bottom=0)
    ax_linear.grid(True, which="both", alpha=0.25)
    ax_linear.legend()

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        group_tag = group_name.lower().replace(" ", "_")
        a_tag = str(int(a)) if float(a).is_integer() else str(a).replace(".", "p")
        output_path = save_dir / f"ccdf_{group_tag}_a_{a_tag}.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure: {output_path}")

    if close_fig:
        plt.close(fig)
    return fit


def plot_degree_trajectories(
    histories_by_a: dict,
    T: int,
    p: float,
    n: int,
    a_values: list[float],
    save_path: Path | None = None,
    close_fig: bool = True,
):
    import matplotlib.pyplot as plt

    q = 1.0 - p
    C = p + n * q

    fig, axes = plt.subplots(
        2, len(a_values), figsize=(7 * len(a_values), 9),
        squeeze=False, constrained_layout=True,
    )

    for col, a in enumerate(a_values):
        beta_producer = p / (C + a * q)
        beta_listener = n * q / (C + a * p)
        t0_producer = (n**2 + a * n) / (C + a * q)
        t0_listener = (n**2 + a * n) / (C + a * p)

        for row, group in enumerate(("producer", "listener")):
            ax = axes[row, col]
            if group == "producer":
                beta, k0, t0, group_title = beta_producer, n, t0_producer, "Producers"
            else:
                beta, k0, t0, group_title = beta_listener, 1, t0_listener, "Listeners"

            for vertex_index, history in histories_by_a[a][group].items():
                times = history["time"]
                degrees = history["degree"]
                birth = int(history["birth"])

                line, = ax.loglog(
                    times + t0, degrees + a, marker=".", markersize=3,
                    linewidth=0.9, label=f"Node {vertex_index}",
                )
                theoretical_times = np.geomspace(birth, T, 180)
                theoretical_degrees = (k0 + a) * (
                    (theoretical_times + t0) / (birth + t0)
                ) ** beta
                ax.loglog(
                    theoretical_times + t0, theoretical_degrees, "--",
                    color=line.get_color(), linewidth=1.5, alpha=0.85,
                )

            ax.plot([], [], "k--", linewidth=1.5, label="Mean-field theory")
            ax.set_title(f"{group_title}, a={a}; theoretical beta={beta:.3f}")
            ax.set_xlabel(r"Effective time, $t+t_0$")
            ax.set_ylabel(r"$k(t)+a$")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=8)

    fig.suptitle("Degree growth of selected vertices", fontsize=15)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure: {save_path}")

    if close_fig:
        plt.close(fig)
    return fig


def parse_args() -> argparse.Namespace:
    default_figs = Path(__file__).resolve().parent.parent / "figures"
    parser = argparse.ArgumentParser(
        description="Simulate the growing bipartite podcast network using Fenwick trees."
    )
    parser.add_argument("--steps", type=int, default=300_000, help="Number of growth steps T.")
    parser.add_argument("--p", type=float, default=0.5, help="Probability of adding a listener.")
    parser.add_argument("--n", type=int, default=2, help="Number of listeners linked by each new producer.")
    parser.add_argument(
        "--a-values", type=float, nargs="+", default=[0, 1],
        help="Intrinsic attractiveness values a to simulate (default: 0 1).",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Base RNG seed (incremented per a value).")
    parser.add_argument("--out-dir", type=Path, default=default_figs, help="Output directory for figures.")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional JSON path for run summary.")
    parser.add_argument("--show", action="store_true", help="Display plots interactively.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T, p, n = args.steps, args.p, args.n
    a_values = [int(a) if float(a).is_integer() else float(a) for a in args.a_values]
    fit_kmin_producer = max(n + 1, 4 * n)
    fit_kmin_listener = 2

    q = 1.0 - p
    C = p + n * q
    histories_by_a = {}
    summary_records = []

    print(f"Parameters: T={T}, p={p}, q={q}, n={n}, a_values={a_values}")

    for run_index, a in enumerate(a_values):
        print("\n" + "=" * 55)
        print(f"Attractiveness a = {a}")
        print("=" * 55)

        producer_degree, listener_degree, histories = simulate_network_with_history(
            T=T, p=p, n=n, a=a, seed=args.seed + run_index, n_samples=5, n_checkpoints=500
        )
        histories_by_a[a] = histories

        if int(producer_degree.sum()) != int(listener_degree.sum()):
            raise RuntimeError("Bipartite degree sums do not match")

        gp_theory, gl_theory = theoretical_exponents(p, n, a)
        print(f"Producers: {len(producer_degree):,} | Listeners: {len(listener_degree):,}")
        print(f"Total edges: {int(producer_degree.sum()):,}")
        print(f"Mean producer degree: {producer_degree.mean():.6f} (asymptotic {C/q:.6f})")
        print(f"Mean listener degree: {listener_degree.mean():.6f} (asymptotic {C/p:.6f})")

        fit_p = plot_degree_distribution(
            producer_degree, "Producers", a=a, k0=n, gamma_theory=gp_theory,
            fit_kmin=fit_kmin_producer, save_dir=args.out_dir, close_fig=not args.show,
        )
        fit_l = plot_degree_distribution(
            listener_degree, "Listeners", a=a, k0=1, gamma_theory=gl_theory,
            fit_kmin=fit_kmin_listener, save_dir=args.out_dir, close_fig=not args.show,
        )

        summary_records.append({
            "a": a,
            "seed": args.seed + run_index,
            "n_producers": int(len(producer_degree)),
            "n_listeners": int(len(listener_degree)),
            "total_edges": int(producer_degree.sum()),
            "mean_producer_degree": float(producer_degree.mean()),
            "mean_listener_degree": float(listener_degree.mean()),
            "gamma_producer_theory": gp_theory,
            "gamma_producer_fit": fit_p["gamma_fit"],
            "gamma_listener_theory": gl_theory,
            "gamma_listener_fit": fit_l["gamma_fit"],
        })

    plot_degree_trajectories(
        histories_by_a=histories_by_a, T=T, p=p, n=n, a_values=a_values,
        save_path=args.out_dir / "degree_growth_trajectories.png",
        close_fig=not args.show,
    )

    print("\n" + "=" * 70)
    print("SUMMARY: theoretical and simulated degree exponents")
    print("=" * 70)
    print(f"{'Group':12s} {'a':>3s} {'Theory gamma':>16s} {'Fitted gamma':>16s} {'Rel. error':>13s}")
    for rec in summary_records:
        for grp, th, ft in (
            ("Producer", rec["gamma_producer_theory"], rec["gamma_producer_fit"]),
            ("Listener", rec["gamma_listener_theory"], rec["gamma_listener_fit"]),
        ):
            rel = abs(ft - th) / th * 100.0 if np.isfinite(ft) else float("nan")
            print(f"{grp:12s} {str(rec['a']):>3s} {th:16.4f} {ft:16.4f} {rel:12.2f}%")

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary_records, indent=2), encoding="utf-8")
        print(f"Saved summary JSON: {args.summary_json}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
