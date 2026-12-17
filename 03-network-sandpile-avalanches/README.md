# Network Sandpile Avalanche Dynamics (ER vs. Scale-Free)

**Author:** Alireza Roustaei (Sharif University of Technology)  
**Domain:** Cascading Failures, Sandpile Dynamics on Networks, Numba CSR Simulation

## Overview

This project implements and audits a **sandpile avalanche model** comparing an Erdős–Rényi random graph $G(N,p)$ against a configuration-model scale-free network ($\gamma = 2.5$) matched at $N = 1000$ nodes and exact mean degree $\langle k \rangle = 2$ (adapted from Barabási, *Network Science*, 2016, Ch. 8).

## Model & Explicit Conventions

Because brief textbook descriptions under-specify discrete routing rules and isolated-node behavior, all conventions are stated explicitly in code and verified numerically:
- **Capacity:** Node $i$ has bucket capacity $C_i = k_i$.
- **Driving:** At each of $T = 10{,}000$ perturbations, $1$ grain is added to a uniformly random node; residual grain loads persist across steps.
- **Toppling & Routing:** When $h_u \ge k_u$, all $h_u$ grains in node $u$ are emptied; each grain independently selects a uniformly random adjacent stub and is dissipated with probability $\epsilon = 10^{-4}$ during transfer.
- **Avalanche Size:** $s$ counts the number of **distinct** nodes that become unstable at least once during a perturbation (distinct from total toppling events).
- **Isolated ER Nodes ($k_i = 0$):** Receiving a grain triggers $s = 1$ and absorbs the grain cleanly into an explicit `isolated_absorptions` counter.
- **Exact Conservation Audit:** At termination, every input grain is accounted for:
  $$
  N_{\text{in}} = N_{\text{lost}} + N_{\text{absorbed}} + N_{\text{final}} \qquad (\text{verified balance error} = 0).
  $$

## Key Numerical Results ($N = 1000,\; \langle k \rangle = 2,\; T = 10{,}000,\; \epsilon = 10^{-4}$)

| Metric | Erdős–Rényi ($G(N,p)$) | Scale-Free (Configuration Model, $\gamma = 2.5$) |
|---|---:|---:|
| Nodes / Edges / Mean Degree | $1000$ / $1000$ / $2.000$ | $1000$ / $1000$ / $2.000$ |
| Max Degree / Isolates / Giant Component | $9$ / $139$ / $781$ | $70$ / $0$ / $644$ (7 self-loops) |
| Nonzero Avalanches ($s > 0$) | $7{,}705$ / $10{,}000$ | $8{,}749$ / $10{,}000$ |
| Mean Avalanche Size (all / nonzero) | $89.885$ / $116.658$ | $62.292$ / $71.199$ |
| Median / 90th / 95th Percentile ($s > 0$) | $3$ / $776$ / $781$ | $2$ / $563$ / $644$ |
| Giant-Component-Spanning Events ($s = s_{\max}$) | $653$ ($8.5\%$ of nonzero) | $616$ ($7.0\%$ of nonzero) |
| Total Toppling Events | $28{,}646{,}618$ | $44{,}481{,}302$ |
| First-1000 vs. Last-1000 Mean Size | $1.431 \to 96.767$ | $1.524 \to 68.267$ |
| Mass-Balance Error ($N_{\text{in}} - N_{\text{lost}} - N_{\text{abs}} - N_{\text{final}}$) | **$0$** | **$0$** |

### Physical Interpretation & Finite-Size Caveat
1. **Pronounced loading transient:** Starting from empty buckets, the first $\sim 1000$ steps build up a steady load of $\sim 830\text{–}870$ grains before large cascades emerge.
2. **Under-dissipated finite-size pileup (why no power-law exponent is claimed):** At $\epsilon = 10^{-4}$, a grain's mean random-walk lifetime is $1/\epsilon = 10{,}000$ hops—approximately **$12.8\times$ the ER giant component ($781$)** and **$15.5\times$ the SF giant component ($644$)**. Consequently, $7\text{–}8.5\%$ of nonzero avalanches saturate the entire giant component (`p95 = p99 = max`). The report explicitly avoids fitting a spurious power-law exponent to this saturated finite-size tail.
3. **Topplings vs. distinct-node size:** Although ER exhibits larger mean distinct-node avalanches (consistent with its larger giant component, $781$ vs. $644$), the scale-free network records $55\%$ more total toppling events ($44.5\text{M}$ vs. $28.6\text{M}$). Based on the measured summary statistics, two effects contribute directly: SF has $17.4\%$ more total grain transfers ($90.2\text{M}$ vs. $76.9\text{M}$, in part because ER immediately absorbs $1{,}435$ grains at degree-$0$ isolates while SF has $0$ isolates) and fewer grains redistributed per toppling ($2.03$ vs. $2.68$), reflecting more frequent single-grain topplings at low-degree nodes.

## Files

- `src/sandpile_networks.py` — Numba CSR circular-queue sandpile simulator, network generators, CSV/JSON exporter (with explicit headers on all CSVs), and plotter CLI.
- `tests/test_sandpile.py` — Unit tests for exact grain conservation, CSR degree symmetry, isolated-node handling, and seed determinism.
- `results/` — Regenerated `summary.json` and distribution/time-series CSVs.
- `figures/` — 5 regenerated PNG figures (`01_degree_distributions.png` through `05_total_grain_load.png`).
- `report/` — Cleaned Persian XeLaTeX report (`report.tex`, `report.pdf`).
- `README_FA.md` — Persian companion README.

## Reproduction

Run from the repository root:

```bash
# Run unit tests
python -m unittest discover -s 03-network-sandpile-avalanches/tests -v

# Regenerate all CSVs, summary.json, and 5 figures
python 03-network-sandpile-avalanches/src/sandpile_networks.py
```

**Fixed random seeds:** `SEED_ER_START = 10000` (first seed yielding exact $E = 1000$ is `10086`), `SEED_SF = 54321`, `SEED_DYNAMICS_ER = 20261216`, and `SEED_DYNAMICS_SF = 20261217`. Note that exact bitwise reproduction depends on Numba's internal `@njit` PRNG and NetworkX's `gnp_random_graph` implementation.

## Limitations & Future Directions

- **Single realization & small $N$:** Results reflect one ER and one SF realization at $N = 1000$, where $\epsilon = 10^{-4}$ sits deep in the giant-component-saturation regime.
- **Degree-sequence finite-sample adjustment:** Enforcing exact $\sum k_i = 2000$ slightly modifies the raw sampled power-law sequence.
- **Deferred future work:** Multi-seed ensembles, finite-size and dissipation sweeps ($N \in \{1000, 5000\}$, $\epsilon \in \{10^{-4}, 10^{-3}, 10^{-2}\}$), and direct comparison between random-stub routing and classic BTW ($1$ grain per neighbor) toppling.
