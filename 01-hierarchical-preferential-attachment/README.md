# Hierarchical Preferential Attachment & Upward Mobility

**Author:** Alireza Roustaei (Sharif University of Technology)  
**Domain:** Evolving Complex Networks, Preferential Attachment Extensions, Social/Collaboration Mobility

## Overview

In the standard Barabási–Albert (BA) model, every arriving node can link to any existing node purely in proportion to degree. In many real-world collaboration systems (e.g., film co-acting, sports leagues, research teams), newcomers face **status and access constraints**: low-status nodes rarely gain immediate access to elite hubs, while high-status nodes selectively accept collaborators near their own standing—unless offset by exceptional talent or stochastic opportunity.

This study formulates an original **Hierarchical Preferential Attachment (HPA)** model combining:
1. Endogenous node hierarchy $h_i(t) \in (0, 1)$ built from degree, mean neighbor prominence, and latent talent.
2. Two-sided logistic access $A_{i \leftarrow j}(t)$ and acceptance $R_{i \leftarrow j}(t)$ filters.
3. Nonlinear preferential attachment $(k_i + 1)^\alpha$ with intrinsic fitness $\eta_i$, transient luck $\xi_i(t)$, and internal link formation ($n$ edges/step).

## Mathematical Formulation

Starting from a complete graph $K_{m_0}$ ($m_0 = 5$), each node $i$ draws a latent variable $z_i \sim \mathcal{N}(0, 1)$ defining bounded talent $\tau_i = \sigma(z_i)$ and log-normal fitness $\eta_i = \exp(\sigma_\eta z_i - \sigma_\eta^2 / 2)$.

Node prominence, mean neighbor prominence, and hierarchical status are updated dynamically after every edge:
$$
q_i(t) = \frac{k_i(t)}{k_i(t) + k_0}, \qquad
\bar{q}_i(t) = \frac{1}{k_i(t)} \sum_{r \in \mathcal{N}_i(t)} q_r(t),
$$
$$
S_i(t) = k_i(t)\bigl[1 + \lambda \bar{q}_i(t)\bigr] + \mu \tau_i, \qquad
h_i(t) = \frac{S_i(t)}{S_i(t) + H_0}.
$$

When initiator $j$ selects a non-neighbor target $i \in \mathcal{C}_j(t)$, the unnormalized weight is:
$$
W_{i \leftarrow j}(t) = (k_i(t) + 1)^\alpha \, \eta_i \, \xi_i(t) \, A_{i \leftarrow j}(t) \, R_{i \leftarrow j}(t),
$$
with logistic filters $A_{i \leftarrow j}(t) = \sigma\!\left(\frac{h_j + \chi_A \tau_j + \epsilon_j + \Delta_A - h_i}{T_A}\right)$ and $R_{i \leftarrow j}(t) = \sigma\!\left(\frac{h_j + \chi_R \tau_j + \epsilon_j + \Delta_R - h_i}{T_R}\right)$.

At each step $t = m_0, \dots, N-1$ ($N = 1000$):
- One newcomer arrives and adds $m = 2$ edges.
- $n = 3$ internal edges are proposed from uniformly chosen existing initiators.

In the general theoretical formulation, preferential attachment uses $(k_i + a)^\alpha$ with initial attractiveness $a \ge 0$, where the analytical limit $a=0$, $\alpha=1$, $\eta_i=\xi_i=1$, $A=R=1$, and $n=0$ corresponds to standard BA attachment. The current implementation fixes $a = 1$ (i.e., $(k_i + 1)^\alpha$); disabling hierarchy, fitness heterogeneity, luck, and internal links at $\alpha = 1$ therefore produces shifted preferential attachment $(k_i + 1)$ with the same exact edge count as BA.

## Baseline Experiment & Key Findings

Five ablation scenarios and three attachment exponents ($\alpha \in \{0.6, 0.8, 1.0\}$) are evaluated across **8 independent seeds (`71..78`)** at $N = 1000$. Cohort mobility is tracked strictly within the fixed set of 501 nodes already present at the midpoint ($t = N/2$).

| Scenario | Degree Gini | Top-1% Share (%) | Assortativity $r$ | Mean Edge $\lvert \Delta h \rvert$ | Max Degree | Bottom-50% $\to$ Top-25% (%) |
|---|---:|---:|---:|---:|---:|---:|
| Hierarchy only | $0.3939 \pm 0.0029$ | $3.95 \pm 0.10$ | $+0.5038 \pm 0.0152$ | $0.1059 \pm 0.0024$ | $46.1 \pm 3.7$ | $0.05 \pm 0.14$ |
| Talent only | $0.4676 \pm 0.0078$ | $7.39 \pm 0.81$ | $+0.0794 \pm 0.0575$ | $0.1462 \pm 0.0046$ | $137.9 \pm 36.4$ | $1.29 \pm 0.79$ |
| Luck only | $0.3916 \pm 0.0034$ | $4.07 \pm 0.11$ | $+0.4558 \pm 0.0103$ | $0.1114 \pm 0.0013$ | $46.4 \pm 3.1$ | $0.05 \pm 0.14$ |
| Talent + luck (base) | $0.4579 \pm 0.0042$ | $7.13 \pm 0.48$ | $+0.0846 \pm 0.0275$ | $0.1440 \pm 0.0027$ | $119.1 \pm 21.9$ | $1.00 \pm 0.71$ |
| No hierarchy (control) | $0.5336 \pm 0.0085$ | $12.03 \pm 1.70$ | $-0.1211 \pm 0.0247$ | $0.1981 \pm 0.0075$ | $241.3 \pm 67.0$ | $0.85 \pm 0.58$ |

- **Hierarchy caps extreme concentration and induces assortativity:** Enabling hierarchical filters lowers the degree Gini from $0.534$ to $0.458$ and shifts assortativity from negative ($-0.121$) to positive ($+0.085$, or $+0.504$ without talent/fitness heterogeneity).
- **Talent opens upward mobility; transient luck alone does not:** Pure hierarchy nearly freezes upward cohort mobility ($0.05\%$), whereas heterogeneous talent/fitness raises bottom-half-to-top-quartile mobility to $\sim 1.0\text{–}1.3\%$.
- **$\alpha$ sensitivity:** Increasing $\alpha$ from $0.6$ to $1.0$ raises Gini ($0.458 \to 0.506$) and maximum degree ($119 \to 275$) while pushing assortativity negative ($+0.085 \to -0.079$), with non-monotonic mobility.

*Note on regenerated outputs:* All CSVs in `results/` and PNGs in `figures/` are regenerated directly by `src/hierarchical_pa.py` using preallocated arrays and tie-aware `scipy.stats.rankdata` / `spearmanr`.

## Files

- `src/hierarchical_pa.py` — Consolidated simulation, 5-scenario ablation, $\alpha$-sensitivity sweep, CSV export, and plotting CLI.
- `tests/test_hierarchical_pa.py` — Unit tests for incremental neighbor-quality parity, undirected simple-graph invariants, determinism, and BA-limit edge counts.
- `results/` — `ablation_summary.csv`, `alpha_sensitivity.csv`.
- `figures/` — 6 regenerated PNG figures (`gini_ablation.png`, `assortativity_ablation.png`, `mobility_ablation.png`, `alpha_*_sensitivity.png`).
- `report/` — Cleaned Persian XeLaTeX report (`report.tex`, `report.pdf`).

## Reproduction

Run from the repository root:

```bash
# Run unit tests
python -m unittest discover -s 01-hierarchical-preferential-attachment/tests -v

# Regenerate all CSVs and figures
python 01-hierarchical-preferential-attachment/src/hierarchical_pa.py
```

## Limitations & Future Directions

- **Prototype status (not empirically calibrated):** Parameters are chosen for mechanistic exploration, not fitted to real collaboration datasets.
- **Coupled latent variables:** $\tau_i$ and $\eta_i$ are generated from a single latent Gaussian $z_i$, and $A, R$ share the same source shock $\epsilon_j(t)$.
- **Small ensemble & size:** $N = 1000$ and 8 seeds yield large relative SD on rare mobility events (`bottom50_to_top25`), so differences between `Talent only` and `Talent + luck` are not statistically resolved.
- **Deferred future work:** Scaling to 20–30 seeds and larger $N$, decoupling talent from fitness, analyzing the resulting degree distribution $P(k)$, and running multi-parameter sensitivity sweeps over $(T_A, T_R, \lambda, \mu)$.
