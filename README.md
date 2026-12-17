# Complex Networks Models: Numerical Simulations & Statistical Physics Studies

**Author:** Alireza Roustaei (Department of Physics, Sharif University of Technology)

A curated portfolio of three self-contained computational studies in network science and statistical physics—focusing on **original model formulation**, **$O(\log N)$ and Numba-accelerated algorithms**, **explicit conservation and invariant testing**, and **reproducible numerical analysis**.

## Included Projects

| # | Project | Core Physics / Math | Computational Highlights | Key Outputs |
|---|---|---|---|---|
| **01** | [Hierarchical Preferential Attachment](01-hierarchical-preferential-attachment/) | Original status-constrained evolving network model with endogenous hierarchy, talent, luck, and internal links | Incremental neighbor-quality propagation; 5-scenario controlled ablation & $\alpha$-sensitivity sweep (`8` seeds) | Ablation & $\alpha$ CSVs, 6 figures, Persian XeLaTeX report |
| **02** | [Bipartite Preferential Growth](02-bipartite-preferential-growth/) | Mean-field continuum ODEs for growing producer–listener bipartite networks with intrinsic attractiveness $a$ | From-scratch $O(\log N)$ Fenwick Tree supporting preferential sampling without replacement ($T = 300{,}000$) | CCDF & trajectory plots (5 PNGs), Persian XeLaTeX report |
| **03** | [Network Sandpile Avalanches](03-network-sandpile-avalanches/) | Cascading failure / sandpile dynamics on matched ER vs. configuration-model scale-free networks | Numba-compiled CSR circular-queue solver ($28\text{M}\text{–}44\text{M}$ topplings) with exact zero-error grain conservation | `summary.json`, distribution CSVs, 5 figures, Persian XeLaTeX report |

## Repository Structure

```text
complex-networks-models/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── 01-hierarchical-preferential-attachment/
├── 02-bipartite-preferential-growth/
└── 03-network-sandpile-avalanches/
```

Each project directory is self-contained with `README.md`, `src/`, `tests/`, `figures/`, `report/` (cleaned Persian `.tex` + `.pdf`), and lightweight `results/` where applicable.

## Quick Start

### 1. Install Dependencies
Python 3.10+ is recommended:
```bash
pip install -r requirements.txt
```

### 2. Run All Unit Tests
```bash
python -m unittest discover -s 01-hierarchical-preferential-attachment/tests -v
python -m unittest discover -s 02-bipartite-preferential-growth/tests -v
python -m unittest discover -s 03-network-sandpile-avalanches/tests -v
```

### 3. Reproduce Numerical Results & Figures
```bash
python 01-hierarchical-preferential-attachment/src/hierarchical_pa.py
python 02-bipartite-preferential-growth/src/bipartite_growth.py
python 03-network-sandpile-avalanches/src/sandpile_networks.py
```

### 4. Recompile Persian Reports (Optional)
Reports use **XeLaTeX** (`xepersian`) with the **Amiri**, **DejaVu Serif**, **DejaVu Sans Mono**, and **Tinos** (or **Times New Roman**) fonts. Compile twice from inside each module's `report/` folder:
```bash
# Modules 01 and 03
xelatex report.tex && xelatex report.tex

# Module 02 (source file is main.tex)
xelatex -jobname=report main.tex && xelatex -jobname=report main.tex
```

## Scientific Scope & Reproducibility Notes

- All CSVs, JSON summaries, and PNG figures committed in this repository are **regenerated directly** by the scripts in `src/` using fixed random seeds.
- Each module's `README.md` explicitly documents methodological assumptions, finite-size caveats, and deferred research extensions (e.g., discrete MLE, larger ensembles, finite-size/dissipation scaling).

## License

This repository is licensed under the MIT License (see [LICENSE](LICENSE)).
