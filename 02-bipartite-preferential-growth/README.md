# Bipartite Preferential Growth Model (Producers & Listeners)

**Author:** Alireza Roustaei (Sharif University of Technology)  
**Domain:** Growing Bipartite Networks, Mean-Field Rate Equations, $O(\log N)$ Weighted Sampling

## Overview

This project analyzes and simulates a growing **bipartite preferential-attachment network** of content producers ($\mathrm{I}, \mathrm{II}, \dots$) and listeners ($\alpha, \beta, \dots$), generalized with uniform intrinsic attractiveness $a \ge 0$.

At each discrete step $t = 1, \dots, T$ starting from a complete bipartite seed $K_{n,n}$:
1. With probability $p$, a new **listener** joins and links to $1$ existing producer chosen with weight $k_{\mathrm{I}} + a$.
2. With probability $q = 1 - p$, a new **producer** joins and links to $n$ **distinct** existing listeners chosen without replacement with weights $k_\alpha + a$.

## Mean-Field Analytical Solution

With mean edge arrival rate $C = p + nq$, asymptotic vertex counts $N_{\mathrm{I}}(t) \simeq qt$, $N_\alpha(t) \simeq pt$, and total edge count $E(t) \simeq Ct$, the continuum rate equations are:
$$
\frac{dk_{\mathrm{I}}}{dt} = \frac{p\,(k_{\mathrm{I}} + a)}{n^2 + an + (C + aq)\,t}, \qquad
\frac{dk_\alpha}{dt} = \frac{nq\,(k_\alpha + a)}{n^2 + an + (C + ap)\,t},
$$
yielding temporal growth exponents and degree-distribution power-law exponents $P(k) \sim (k + a)^{-\gamma}$:
$$
\beta_{\mathrm{I}} = \frac{p}{C + aq}, \qquad
\beta_\alpha = \frac{nq}{C + ap},
$$
$$
\gamma_{\mathrm{I}} = 1 + \frac{1}{\beta_{\mathrm{I}}} = 2 + \frac{(n + a)\,q}{p}, \qquad
\gamma_\alpha = 1 + \frac{1}{\beta_\alpha} = 2 + \frac{(1 + a)\,p}{nq}.
$$
In the baseline case $a = 0$, the two exponents obey the exact duality relation $(\gamma_{\mathrm{I}} - 2)(\gamma_\alpha - 2) = 1$.

## Algorithmic Design

To scale cleanly to $T = 300{,}000$ growth steps in pure Python/NumPy without $O(T^2)$ scans, `src/bipartite_growth.py` implements an **$O(\log N)$ Fenwick Tree (Binary Indexed Tree)** (`FenwickTree`) for each partition. Without-replacement selection of $n$ distinct listeners is handled by temporarily subtracting each chosen listener's weight from the tree, incrementing its degree, and restoring all $n$ updated weights after the step.

## Numerical Results ($T = 300{,}000,\; p = q = 0.5,\; n = 2$)

| Group | $a$ | $\beta_{\text{theory}}$ | $\gamma_{\text{theory}}$ | $\gamma_{\text{fit}}$ (CCDF OLS) | Rel. Difference | Mean Degree (Sim / Theory) |
|---|---:|---:|---:|---:|---:|---:|
| Producers | $0$ | $1/3 \approx 0.333$ | $4.000$ | $3.738$ | $6.56\%$ | $3.009 / 3.000$ |
| Listeners | $0$ | $2/3 \approx 0.667$ | $2.500$ | $2.442$ | $2.31\%$ | $2.982 / 3.000$ |
| Producers | $1$ | $1/4 = 0.250$ | $5.000$ | $4.707$ | $5.86\%$ | $2.995 / 3.000$ |
| Listeners | $1$ | $1/2 = 0.500$ | $3.000$ | $2.883$ | $3.90\%$ | $3.009 / 3.000$ |

- Increasing intrinsic attractiveness $a$ steepens both degree tails (larger $\gamma$) and slows vertex degree growth (smaller $\beta$).
- Individual degree trajectories exhibit discrete step-like plateaus; an inhomogeneous Poisson estimate gives $P(\text{no link in } [0.1T, T]) \approx (0.1)^{1/3 \cdot 2} \approx 0.215$ for a producer born at $0.1T$ ($a=0$), consistent with flat individual paths.

## Files

- `src/bipartite_growth.py` — Fenwick-tree simulator, theoretical exponent formulas, CCDF plotter, trajectory plotter, and headless CLI.
- `tests/test_fenwick_and_model.py` — Unit tests for `FenwickTree` proportional sampling, temporary weight removal, exact exponent identities, bipartite edge-sum parity, and determinism.
- `figures/` — 5 regenerated PNG figures (`ccdf_producers_a_{0,1}.png`, `ccdf_listeners_a_{0,1}.png`, `degree_growth_trajectories.png`).
- `report/` — Cleaned Persian XeLaTeX technical report (`main.tex`, `report.pdf`).

## Reproduction

Run from the repository root:

```bash
# Run unit tests
python -m unittest discover -s 02-bipartite-preferential-growth/tests -v

# Regenerate all 5 figures headlessly (T = 300,000)
python 02-bipartite-preferential-growth/src/bipartite_growth.py
```

## Limitations & Future Directions

- **Descriptive OLS estimator:** Log-log linear regression on empirical CCDFs treats correlated cumulative points as independent and shows a systematic downward bias ($2.3\text{–}6.6\%$) relative to continuum mean-field exponents, especially for steep discrete tails ($\gamma = 4, 5$).
- **Single-seed baseline:** Results reflect one seed per $a$ value (`2026`, `2027`) and 5 individual trajectories per group.
- **Deferred future work:** Implementing discrete Maximum Likelihood Estimation (MLE) and exact master-equation comparison, multi-seed confidence intervals, and ensemble-averaged degree trajectories over large same-age cohorts.
