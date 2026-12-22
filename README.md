# CRCG-Net: Regime-Conditioned Causal Graphs for Cross-Asset Momentum

**Authors of the code:** Yatendra Sahu and Punya Modi, Indian Institute of Information Technology (IIIT) Bhopal, India

Code, configuration and results for the study **"Do Regime-Conditioned Causal Graphs Improve Cross-Asset Momentum Trading? Evidence from Synthetic Ground Truth and Real Markets"** (manuscript submitted to *Computational Economics*, Springer, 2026).

**DOI of this software release:** `10.5281/zenodo.XXXXXXX` *(added after the first Zenodo release)*

## What the paper does

Graph neural networks can let one asset's momentum inform positions in another, but their graphs are usually built from correlations. CRCG-Net replaces them with regime-specific causal lead–lag graphs:

1. a causally **filtered hidden Markov model** infers market regimes (no look-ahead);
2. for each regime, a **regime-weighted structural VAR** with the DAGMA acyclicity constraint and block-bootstrap stability selection gives a signed lagged graph;
3. a **regime-gated graph attention network** passes momentum signals along these graphs and is trained on a net-of-cost Sharpe objective.

The design is tested twice with one shared, pre-specified evaluation pipeline:

* **Experiment A:** a synthetic regime-switching SVAR benchmark with known graphs;
* **Experiment B:** real markets, on D1 (48 equity-index, Treasury, currency and commodity series) and D2 (32 ETFs, independent confirmation).

**Main result:** regime weighting doubles graph recovery on synthetic data, but in real markets the causal graph does not improve trading. The primary model's out-of-sample Sharpe ratio is 0.03 (D1) and 0.09 (D2), against 0.32 and 0.45 for an unrestricted attention graph, and no confirmatory hypothesis survives the Holm correction.

## Repository contents

| Path | Contents |
| --- | --- |
| `CRCG_Net_v3.ipynb` | The complete pipeline: data download and cleaning, features, leakage tests, HMM regimes, SVAR-DAGMA graphs, all 25 network configurations and 8 baselines, walk-forward evaluation, statistics, synthetic benchmark (RQ2), spurious-edge analysis (RQ1), tables and figures. |
| `run_crcg_v3.py` | Command-line runner for the notebook (recommended for long runs). |
| `crcg_core.py` | Pure functions (HMM, SVAR-DAGMA, CI tests, synthetic generator). The notebook writes this file itself when it runs; it is included here so it can be read without opening the notebook. |
| `requirements.txt` | Python packages. |
| `config/preregistered_constants.yaml` | All pre-specified constants (penalty, thresholds, regimes, costs, seeds, statistics), documented. |
| `data/universe_D1.csv`, `data/universe_D2.csv` | Instrument lists: codes, Yahoo tickers / FRED series, asset class, return construction. |
| `data/controls.csv` | Control variables and risk-free rate (FRED series). |
| `data/manifest_D1.json`, `data/manifest_D2.json` | Sample period, number of assets and weeks, **SHA-256 hash of the cleaned return panel**, package versions of the paper runs. |
| `results/paper_D1/` | Complete outputs of the paper run on D1: `summary.json`, `tables/*.csv` and `*.json`, `figures/`, fitted graphs and regime probabilities (`graphs/`), `universe_actual.csv`, `logs/run.log`. |
| `results/confirm_D2/` | The same for the D2 confirmation run. |

### Where each paper result comes from

| Paper item | Source file |
| --- | --- |
| Main results D1 / D2, ablation grid | `results/*/tables/all_models.csv` |
| Hypothesis tests | `results/*/tables/hypothesis_tests.csv` |
| Synthetic benchmark | `results/paper_D1/tables/synthetic_benchmark.csv`, `synthetic_summary.csv` |
| Spurious-edge analysis (RQ1) | `results/paper_D1/tables/spurious_by_classpair.csv`, `spurious_by_window.csv`, `spurious_pairs.csv` |
| Stable edges over time, graph sensitivity | `results/paper_D1/tables/edges_per_fold.csv`, `graph_sensitivity.csv` |
| Transaction-cost sensitivity | `results/*/tables/cost_sensitivity.csv` |
| Factor regressions, subperiods, regime returns | `results/*/tables/factor_alpha.csv`, `subperiods.csv`, `regime_returns.csv` |
| Regime probabilities | `results/paper_D1/graphs/gamma_*.npy` |
| Every number quoted in the text | `results/*/tables/macros.json` |

## Installation (about 15 minutes)

Tested on Windows and Linux with Python 3.11. With [Miniconda](https://docs.conda.io/en/latest/miniconda.html):

```bash
conda create -n crcg python=3.11 -y
conda activate crcg
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m ipykernel install --user --name python3
python -c "import torch, hmmlearn, yfinance, joblib, nbclient; print('OK', torch.__version__)"
```

No GPU is needed. An internet connection is needed for the real-data runs (Yahoo Finance and FRED).

## Running

From the repository folder, in this order:

| Step | Command | Data | Run time* | Purpose |
| --- | --- | --- | --- | --- |
| 1 | `python run_crcg_v3.py --profile smoke` | synthetic, offline | ≈ 15 min | Checks the installation |
| 2 | `python run_crcg_v3.py --profile quick --universe D1 --end-date 2026-12-04` | real D1 | ≈ 2.8 h | Fewer seeds and bootstraps; a fast check |
| 3 | `python run_crcg_v3.py --profile paper --universe D1 --end-date 2026-12-04` | real D1 | ≈ 19.4 h | **Paper results, D1** (Experiments A and B, RQ1–RQ5) |
| 4 | `python run_crcg_v3.py --profile confirm --universe D2 --end-date 2026-12-04` | real D2 | ≈ 8.7 h | **Paper results, D2** (confirmation) |

\* Measured for the paper runs on an Intel Core i5-13420H laptop with 16 GB RAM and 10 parallel worker processes. Peak memory in testing was about 2.6 GB.

* `--end-date 2026-12-04` reproduces the sample of the paper (weekly data to Friday 4 December 2026). Without it, the run uses data up to today.
* Each run writes `crcg_v3_<profile>_<universe>/` (tables, figures, logs) and `executed_<profile>_<universe>.ipynb`.
* Progress is logged live to `crcg_v3_<profile>_<universe>/logs/run.log`.
* If a run stops (sleep, power cut, network failure), run the same command again; downloaded data, fitted graphs and finished models are cached and the run resumes.
* Interactive alternative: open `CRCG_Net_v3.ipynb` in Jupyter, set `PROFILE` and `UNIVERSE` in the first code cell, and run all cells.

## Data and reproducibility

All data are public: equity indices and futures, commodity futures and ETFs from **Yahoo Finance**; Treasury yields (H.15), exchange rates (H.10), VIX, the Baa–Treasury spread and the 3-month T-bill from **FRED** (Federal Reserve Bank of St. Louis). The instrument lists are in `data/`.

The raw market data are **not** included, because Yahoo Finance's terms do not allow redistribution. The notebook downloads and cleans them, then records a SHA-256 hash of the cleaned weekly return panel. To check that your data match the paper's, compare the hash in your new `crcg_v3_paper_D1/data/manifest.json` with `data/manifest_D1.json`:

| Universe | Sample | Weeks × assets | SHA-256 (cleaned return panel) |
| --- | --- | --- | --- |
| D1 | 1999-06-11 to 2026-12-04 | 1,435 × 48 | `00f3dcd5177551e7b4b9989525d4d9a6a736b509e517545935f76b0cf861c2d0` |
| D2 | 2002-08-09 to 2026-12-04 | 1,270 × 32 | `5a77f0f9ff9c412b47eda069b2b5bfc2412e40e82db7281a3fb8c021fbb543f7` |

Data vendors occasionally revise historical prices. If your hash differs, your data differ from ours, and numbers can differ slightly from the paper; the full published outputs are in `results/` for comparison. The authors can share the exact data snapshot privately for verification, subject to the data providers' terms.

Other reproducibility safeguards built into the pipeline:

* **Leakage tests:** before any model is trained, the notebook replaces all data after a random week with noise and checks that features, HMM emissions, filtered regime probabilities and volatility-targeting multipliers up to that week are unchanged. The run stops if any test fails.
* **Pre-specified constants:** fixed before the real-data runs; see `config/preregistered_constants.yaml`.
* **Fixed seeds:** every configuration is trained with fixed seeds (10 for the key configurations, 5 otherwise); results are seed ensembles, and seed dispersions are reported.
* **No synthetic substitution:** if a download fails, the notebook stops with an error; it never fills in synthetic data.

## Citation

If you refer to this code or these results, please cite this software release (see `CITATION.cff`; the citation with its DOI is also shown on the Zenodo page):

> Y. Sahu and P. Modi, *CRCG-Net: code and results for "Do Regime-Conditioned Causal Graphs Improve Cross-Asset Momentum Trading?"*, version 1.0.0, 2026. Zenodo. doi:10.5281/zenodo.XXXXXXX

## Licence

Copyright (c) 2026 The Authors. **All rights reserved.**

This repository contains original research software and implementation of the CRCG-Net framework. No permission is granted to reproduce, redistribute, modify, or commercially exploit this software without prior written permission from the copyright holders. For academic citation or licensing inquiries, please contact the authors. See `LICENSE`.

Market data remain subject to the terms of their providers.

## Contact

Yatendra Sahu (corresponding author), Indian Institute of Information Technology Bhopal, India: yatendra.manit@gmail.com
