# AML---Case-Study-Analysis---2

**Predictive Maintenance & Anomaly Diagnosis in IoT Telemetry (NASA C-MAPSS Turbofan Engine Degradation)**

- **Name:** Ashutosh Kumar Singh (92301733016)
- **Subject:** Advance Machine Learning

## Deliverables

| File | Contents |
|---|---|
| [`predictive_maintenance.ipynb`](predictive_maintenance.ipynb) | Full pipeline, executed end-to-end with all outputs and plots |
| [`predictive_maintenance.py`](predictive_maintenance.py) | Same code as a plain Python script (percent-format cells) |
| [`report.pdf`](report.pdf) / [`REPORT.md`](REPORT.md) | 4-page engineering report |
| [`figures/`](figures/) | All plots produced by the notebook |
| [`results/`](results/) | Metrics (`metrics.json`), CV folds, test results, stress test, early-warning table, maintenance playbook |
| [`data/`](data/) | NASA C-MAPSS dataset ([Kaggle mirror](https://www.kaggle.com/datasets/bishals098/nasa-turbofan-engine-degradation-simulation)) |
| [`tools/`](tools/) | Helpers: script → notebook converter, report → PDF builder |

## What the notebook covers

**Part A – Evaluation & temporal cross-validation**
- Constant-channel removal (14 informative sensors kept).
- Causal rolling-window features (mean, std, EWMA, slope) and a sliding-window sequence generator.
- Engine-grouped rolling-origin CV, plus a demonstration of how shuffled k-fold leaks.
- RMSE and the asymmetric NASA/PHM08 score.

**Part B – Analysis & latent-space diagnostics**
- Random Forest and LightGBM vs LSTM-Attention, GRU and TCN.
- Supervised vs unsupervised early warning (autoencoder, Isolation Forest).
- UMAP and t-SNE of the LSTM latent space and the autoencoder bottleneck.
- Unsupervised fault-mode discovery on FD003.
- Stress tests: sensor noise, packet loss and dead sensors.

**Part C – Interpretation & root-cause analysis**
- Integrated Gradients with a completeness check, attention weights, and a TreeSHAP cross-check.
- Single-engine RUL trajectory with the detection cycles marked.
- Automatically generated maintenance playbook.

## Key results (FD001 test set)

| Model | CV RMSE | Test RMSE | Test PHM score |
|---|---|---|---|
| LightGBM | 15.6 | 15.3 | **353** |
| **GRU** | **13.6** | **14.8** | 405 |
| LSTM-Attention | 16.4 | 15.6 | 507 |

All 25 engines that truly fail within 30 cycles are flagged P1/P2, and no engine fails before its conservative RUL estimate. In 40 of 43 work orders the attribution points to the HPC / core, which is FD001's documented fault mode.

## How to run

```bash
pip install numpy pandas scikit-learn lightgbm torch umap-learn matplotlib seaborn scipy jupyter
jupyter nbconvert --to notebook --execute predictive_maintenance.ipynb   # ~36 min on CPU
# quick smoke run (fewer epochs):  PM_FAST=1 python predictive_maintenance.py
python tools/build_report.py   # rebuild report.pdf from REPORT.md (needs Microsoft Edge)
```
