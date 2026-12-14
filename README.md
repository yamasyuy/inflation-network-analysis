# From Network Information to Predictive Value

**Graph learning for disaggregated inflation on Japan's production network**

Yuya Yamashita — Stanford CS224W course project, 2026.

## Overview

Does an economically structured production network provide predictive information beyond an industry's own price history? This project investigates how network topology, propagation direction, message-passing depth, regularization, industry heterogeneity, and temporal variation affect the predictive value of network information.

## Dataset and economic graph

The dataset combines Japan's 2020 input-output tables with monthly prices from January 2020 through December 2025. It contains 104 industry nodes (90 with observed prices and 14 graph-only nodes), four price channels (domestic producer D, contract-currency export E, yen-denominated import M, and consumer C), and 185 observed industry-channel combinations. Missing prices are masked rather than imputed.

The fixed, directed, weighted economic graph contains five relations (FD, FM, RD, RE, RC), representing forward and reverse economic information flows, with 19,383 relation-specific edges. The adjacency convention is source by destination. The model uses nine allowed channel transitions.

## Forecasting and evaluation

Monthly log price changes are summarized in four historical lag bins (0, 1–2, 3–5, and 6–11 months). Models predict cumulative log price changes in percentage points for D, E, and C at horizons of 1, 3, 6, and 12 months. Import prices are inputs, not prediction targets.

Each rolling fit uses 24 mature training snapshots. Evaluation uses horizon-specific forecast origins and a common period (December 2023–December 2024). Comparisons include own-history and global baselines, graph linear models, and one- and two-hop relational GNNs implemented using PyTorch Geometric. Nonlinear fits use CPU float64, Adam (learning rate 0.001), seeds 0–2, and checkpoints at epochs 100, 300, 500, and 1,000. Evaluation includes pooled RMSE, normalized RMSE, and node win rates.

## Key findings

- Network information can improve forecasts for many industries even when pooled error increases.
- Additional message-passing depth can introduce unstable estimates; regularization can mitigate this problem.
- Predictive value differs substantially across industries and periods.
- In the domestic six-month two-hop example, deterioration between epochs 300 and 1,000 is concentrated in a small subset of observations, notably rice and grain milling. Input sensitivity and gradient-times-input analyses help characterize excessive amplification.
- Forward and reverse relation coefficients exhibit different temporal stability. These patterns motivate economic interpretations but do not establish causal transmission.

## Repository structure

| Notebook | Purpose |
| --- | --- |
| `01_data_construction.ipynb` | Construct the industry price panel from raw statistics and mapping tables. |
| `02_economic_graph.ipynb` | Construct the economic graph and contract-currency export price inputs. |
| `03_forecasting_models.ipynb` | Fit and evaluate baseline, graph linear, and relational GNN models. |
| `04_network_information.ipynb` | Analyze topology, direction, depth, estimation stability, and regularization. |
| `05_industry_heterogeneity.ipynb` | Analyze industry-level differences in predictive value. |
| `06_excessive_amplification.ipynb` | Analyze error concentration, input Jacobians, and gradient-times-input attribution. |
| `07_temporal_heterogeneity.ipynb` | Analyze lag relevance, training windows, and temporal coefficient variation. |

`data/raw/` contains source statistics and the author-generated vegetable index; `data/master/` contains mapping tables; `data/processed/` contains constructed model inputs. See [DATA_LICENSES.md](DATA_LICENSES.md) for attribution and terms. Generated experiment outputs and model checkpoints are not distributed.

## Installation

The experiments were run on macOS with Python 3.14.4. From the repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open the notebooks in VS Code with the Python and Jupyter extensions, select the `.venv` kernel, and run from the repository root. Other platforms and Python versions have not been independently tested. The requirements specify direct dependencies from the tested environment, not a complete transitive lockfile.

## Quick start

The notebooks retain saved research outputs for inspection. Saved outputs may reflect Full runs even when the current configuration selects Quick or Smoke. Running a notebook replaces its displayed outputs with the new run's results.

1. Run 01 and 02 to rebuild inputs, or use the included processed datasets.
2. Run 03 with `RUN_MODE = "quick"` and `CONFIRM_LONG_TRAINING = False` to estimate linear models without nonlinear training.
3. Run 04 with the same Quick settings to compute linear network experiments.
4. Run 05 after 04 Quick; it reads `outputs/network_information/quick/linear_predictions.csv`.
5. Run 07 for temporal linear analyses.

Quick runs perform actual estimation and do not require reference results. They do not reproduce the complete nonlinear experiments.

### Nonlinear smoke test

Run 03 with `RUN_MODE = "smoke"`, then 04 and 06 with `RUN_MODE = "smoke"`. Smoke uses a reduced set of nonlinear fits (D, six-month horizon, first origin, seed 0) and separate output directories. It still trains for 1,000 epochs per selected fit. Notebook 06 has no Quick mode and requires the corresponding 03 checkpoints; do not run it after only 03 Quick.

## Full reproduction

1. Run 01 and 02 (or use the supplied processed inputs).
2. Run 03 with `RUN_MODE = "full"` and `CONFIRM_LONG_TRAINING = True`. This fits 2,808 nonlinear models and saves checkpoints in `outputs/model_v4_1/fits/`.
3. Run 04 Quick once to generate the input for 05, then run 04 Full with `RUN_MODE = "full"` and `CONFIRM_LONG_TRAINING = True`. Full reuses 936 fits from 03 and trains 150 additional regularized fits. Quick and Full outputs are separate.
4. Run 05 using the Quick output from 04.
5. Run 06 with `RUN_MODE = "full"`. It reuses 1,872 fits from 03 and computes 3,744 checkpoint Jacobians without retraining.
6. Run 07.

03 and 04 support fit-level checkpoint reuse for compatible saved fits. Keep the generated outputs when resuming or running dependent notebooks. 06 requires the corresponding checkpoints and does not train missing models.

| Notebook | Output directory |
| --- | --- |
| 01 | `data/processed/price_panel/` |
| 02 | `data/processed/graph_v2/`, `data/processed/auxiliary_price/` |
| 03 | `outputs/model_v4_1/` (Full), `quick/` or `smoke/` subdirectories |
| 04 | `outputs/network_information/{quick,smoke,full}/` |
| 05 | `outputs/industry_heterogeneity/` |
| 06 | `outputs/excessive_amplification/` (Full), `smoke/` subdirectory |
| 07 | `outputs/temporal_heterogeneity/` |

Full reproduction requires several hours of CPU computation and approximately 0.7 GB of generated outputs in the author's environment (including multiple run modes). Runtime depends on hardware. Allow additional space for the Python environment. No GPU is required.

## Limitations

The sample is short, the graph is fixed at its 2020 structure, and price coverage is incomplete. The rolling evaluation is retrospective and exploratory; there is no independent final holdout, and publication delays and revisions are not explicitly modeled. Sensitivity and attribution measures characterize fitted models rather than identify causal economic effects. The notebooks reproduce the analytical calculations, not every publication figure.

## License

The original source code in this repository is released under the MIT License.

The statistical datasets used in this project are sourced from the Bank of Japan (BOJ), the Statistics Bureau of Japan, the Ministry of Land, Infrastructure, Transport and Tourism (MLIT), the Ministry of Agriculture, Forestry and Fisheries (MAFF), and the Portal Site of Official Statistics of Japan (e-Stat).

Third-party datasets remain subject to their respective terms of use and are not covered by the MIT License.

The author's original contributions to the mapping tables and derived datasets are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), subject to the applicable terms of use of the underlying third-party data.

For detailed information on data sources, attribution, licensing, and redistribution conditions, see [DATA_LICENSES.md](DATA_LICENSES.md).
