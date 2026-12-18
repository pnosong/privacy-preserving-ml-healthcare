# Privacy–Utility Trade-offs in Clinical Machine Learning

**MSc in Artificial Intelligence, TU Dublin: Thesis (2026)**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Flower](https://img.shields.io/badge/Flower-Federated%20Learning-F2B705)
![Opacus](https://img.shields.io/badge/Opacus-Differential%20Privacy-4B8BBE)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

A configuration-driven pipeline that measures how **anonymisation**, **differential privacy** and **federated learning** affect the predictive performance of ML models trained on clinical data (**MIMIC-IV**). It covers **13 prediction targets**, **4 model families** and **6 anonymisation levels**, and stores every result in a queryable database.

> **Headline findings:** anonymisation up to t-closeness costs almost no utility. Differential privacy costs about 10% AUC. **Federated DP outperforms centralised DP by about 7% AUC** at the same privacy budget.

---

## Workflow

```mermaid
flowchart LR
    A[(MIMIC-IV<br/>credentialed data)] --> B[Spec engine<br/>per-target data assembly]
    B --> C[Pre-processing<br/>KNN imputation · outlier capping · encoding]
    C --> D{Anonymisation level}
    D --> D1[none]
    D --> D2[pseudonymisation]
    D --> D3[k-anonymity]
    D --> D4[l-diversity]
    D --> D5[t-closeness]
    D --> D6[differential privacy]
    D1 & D2 & D3 & D4 & D5 & D6 --> E[Train & evaluate<br/>LogReg · RF · XGBoost · MLP]
    C --> F[Federated arm<br/>FedAvg / DP-FedAvg with Flower + Opacus]
    E --> G[(Results DB<br/>SQLite)]
    F --> G
    G --> H[Analysis notebooks<br/>trade-off curves · heatmaps]
    E --> I[Model export] --> J[FastAPI serving<br/>Docker · Prometheus metrics]
```

## Results

**Utility holds through t-closeness, then drops sharply under differential privacy.** The chart shows the AUC-ROC change against the non-anonymised baseline for all 13 targets; the black line is the mean.

![Utility by anonymisation level](docs/figures/utility_by_anonymisation_level.png)

**AUC-ROC for every target, model and anonymisation level.** Operational targets sit above the line and disease targets below it.

![AUC-ROC heatmap](docs/figures/auc_heatmap_all_targets.png)

**Federated vs centralised training.** Under DP, federated learning beats centralised training by about +0.07 AUC; without DP it costs a little (≈ −0.02).

<p align="center"><img src="docs/figures/federation_cost_per_level.png" width="600" alt="Federation cost per anonymisation level"></p>

---

## Tech stack

| Area | Tools |
|---|---|
| Data & ML | pandas, NumPy, scikit-learn, XGBoost, PyTorch (MLP) |
| Privacy | Custom k-anonymity / l-diversity / t-closeness engine, Opacus (DP-SGD, RDP accounting) |
| Federated learning | Flower (FedAvg, DP-FedAvg) |
| Experiment management | YAML configs, resumable subprocess-isolated runners, SQLite results store |
| Serving | FastAPI, Pydantic, Uvicorn, Prometheus instrumentation, JWT auth, Docker |
| Testing / CI | pytest, GitHub Actions |

## Repository layout

```
config/                  YAML experiment & model configuration
src/
  core/                  pipeline orchestrator + result types
  data/                  spec engine (per-target data assembly) + pre-processing
  privacy/               anonymisation engine, primitive anonymisers, federated simulation
  models/                model building, class-weighted training, 7-metric evaluation
  serving/               FastAPI app (routes, inference, model registry, middleware)
experiments/             run_all.py / run_fl_all.py (centralised & federated runners)
notebooks/               analysis notebooks 01–08
scripts/                 model export + local serving
tests/                   API and pre-processing tests
docs/figures/            headline result figures
```

## Data access

This repository contains **no patient data**. MIMIC-IV is a credentialed dataset: request access on [PhysioNet](https://physionet.org/content/mimiciv/), complete the required training and sign the data use agreement. Then point the pipeline at your local copy:

```bash
export MIMIC_DIR=/path/to/mimic-iv          # folder with the *.csv.gz tables
export MIMIC_PREPROCESSED=/path/to/data_preprocessed.csv
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Centralised experiments (13 targets × 4 models × 6 levels → 312 results)
python experiments/run_all.py            # resumable; skips completed runs

# 2. Federated experiments (13 targets × 3 privacy levels)
python experiments/run_fl_all.py

# 3. Analysis: open notebooks/01 … 08 in order

# 4. Serving API
pip install -r requirements-serving.txt
python scripts/export_models.py && python scripts/serve.py   # or: docker compose up
```

## Key design choices

- **Spec engine:** per-target data is assembled in memory and never persisted, so labels cannot leak across targets.
- **Generalise before suppress:** k-anonymity coarsens quasi-identifiers (with a 40% suppression guardrail) instead of deleting rows outright.
- **Prevalence-relative t-closeness:** privacy pressure stays comparable across targets with different base rates.
- **Cost-sensitive learning** (not SMOTE) handles class imbalance and keeps the anonymisation comparison clean.
- **Rigorous DP:** Opacus RDP accounting reports the epsilon actually spent.
