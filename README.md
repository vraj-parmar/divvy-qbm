# Divvy Hourly Station-Level Demand Prediction

## What This Is

This is my final year project for BSc Computer Science at King's College London. I built an interpretable hourly station-level demand forecasting system for Divvy, Chicago's public bike-sharing network, and evaluated it against a LightGBM baseline.

The central question was: **what does interpretability actually cost?** Instead of using a black-box gradient-boosting model with post-hoc SHAP explanations, I designed a k-nearest-neighbour "Query-Based Model" (QBM) that answers each prediction with the 50 most similar historical hours, ranked by weighted distance. The cost of that transparency is quantified honestly across three model versions.

---

## The Core Idea

A LightGBM model with SHAP attributions tells you which features were most influential for a given prediction. A QBM tells you: "these are the 50 most similar historical hours, and here is what happened next." An operator can read those 50 precedents, check whether they represent genuinely analogous conditions, and override the prediction with documented justification if not. No SHAP waterfall chart provides this.

The trade-off is accuracy. My goal was not to beat LightGBM; it was to get as close to its performance as possible through justified, data-driven iterations, and to measure the gap honestly.

---

## Results

### Accuracy by aggregation level

| Level | QBM v2 MAE | LightGBM MAE | Result |
|-------|-----------|-------------|--------|
| Station (individual) | 1.1950 | 1.0241 | LightGBM better (+16.69%) |
| Cluster (zone) | 18.52 | 20.13 | QBM v2 better |
| Network (whole system) | 79.47 | 84.57 | QBM v2 better |

At individual station level, QBM v2 costs +16.69% MAE versus LightGBM. This gap is stable across four fortnightly back-test windows (spread of 0.025 MAE units), which confirms it is a structural property of the interpretability trade-off rather than a seasonal artefact.

The gap reverses at the granularities where operators actually make decisions. LightGBM has a systematic underprediction bias (residual skewness -9.813) that accumulates across stations within a cluster. QBM v2 has a shallower bias (skewness -5.477), so individual station errors partially cancel when aggregated. Summed across the 339,748 validation station-hours, LightGBM leaves approximately 93,400 ride-equivalents of unmet demand versus QBM v2's 63,200 ride-equivalents of over-supply. Unmet demand strands riders; over-supply only costs an unnecessary rebalancing trip.

### Computational cost of interpretability

| Metric | QBM v2 | LightGBM | Ratio |
|--------|--------|----------|-------|
| Single-query latency, sklearn brute (ms) | 10.66 | 1.17 | 9.1x slower |
| Single-query latency, cKDTree exact (ms) | 3.39 | 1.17 | 2.9x slower |
| Model size on disk (MB) | 168.89 | 16.29 | 10.4x larger |

I integrated a `scipy.spatial.cKDTree` exact backend that reduces single-query latency from 10.66 ms to 3.39 ms (a 3.1x speedup) while returning the identical neighbour set (Recall@50 = 1.00). The 10.4x memory penalty remains the binding constraint for edge deployment.

### Summary

For zone-level fleet management, QBM v2 is the more accurate model. For individual station precision or high-throughput deployment, LightGBM is the right choice. The interpretability cost at station level is +0.1709 MAE units, 2.9x higher query latency with the cKDTree backend, and 10.4x greater memory.

---

## Data

This project uses two publicly available data sources:

- **Divvy trip history**: 68 monthly CSV files covering April 2020 to November 2025, downloaded from the Divvy system data archive. After cleaning and GPS-based station snapping for e-bike trips, 31,129,459 trip records remain across 3,958 unique stations.
- **Chicago weather**: hourly temperature, precipitation, humidity, wind speed, and pressure from the Chicago Weather Database on Kaggle.

---

## Reproducing the Results

> **Pre-processed data and model artefacts** (the `data/processed/` and `models/` directories) are available on OneDrive for direct download, bypassing steps 2–3 if you only want to inspect results:
> [OneDrive — data & models](https://emckclac-my.sharepoint.com/:f:/g/personal/k22001424_kcl_ac_uk/IgBKmMMn2GjOSaLMsO-ToW3YAa8W3y2LxsKZLsaC8R61OGk?e=I94uD1)

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the raw data

Populate the following directories before running any notebook:

```
data/raw/divvy/            68 monthly Divvy trip CSV files (Apr 2020 to Nov 2025)
                           https://divvybikes.com/system-data

data/raw/weather/
weather_data.csv           Chicago Weather Database
                           https://www.kaggle.com/datasets/curiel/chicago-weather-database
```

### 3. Run notebooks in order

```bash
jupyter notebook
```

Run notebooks `01_ingestion` through `11_inference_benchmark` in sequence. Each notebook reads outputs from the prior phase in `data/processed/` and writes its own outputs there. All figures are saved automatically to `figures/`.

---

## Repository Layout

```
divvy-qbm/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_ingestion.ipynb           schema unification across 68 CSV files
│   ├── 02_cleaning.ipynb            hard drops, soft duration cap, GPS snapping
│   ├── 03_eda.ipynb                 demand patterns, ACF/PACF, weather thresholds
│   ├── 04_feature_engineering.ipynb lag, rolling, and interaction features
│   ├── 05_clustering.ipynb          K=5 station clusters (silhouette = 0.294)
│   ├── 06_lgbm_baseline.ipynb       LightGBM performance ceiling
│   ├── 07_qbm_v1.ipynb              vanilla k-NN, failure diagnosis
│   ├── 08_qbm_v2.ipynb              feature weighting and cluster OHE, ablation study
│   ├── 09_qbm_v3.ipynb              adaptive neighbourhood sizing (documented failure)
│   ├── 10_evaluation.ipynb          final comparison, backtesting, residual analysis
│   ├── 11_inference_benchmark.ipynb latency, throughput, and cKDTree backend
│   └── 12_sensitivity.ipynb         k/sigma grid and feature weight tier sensitivity
├── src/
│   └── models/
│       └── qbm.py                   QBM class hierarchy: QueryBasedModel → QBMv2 → QBMv3
├── tests/
│   └── test_qbm.py                  unit tests (100% coverage)
├── figures/                         all phase output plots, phases 1 to 11
├── models/
│   ├── lgbm_results.json
│   ├── qbm_v1_results.json
│   ├── qbm_v2_results.json
│   ├── qbm_v3_results.json
│   └── phase10_results.json
└── data/
    ├── raw/                         not tracked; download separately
    └── processed/                   not tracked; generated by notebooks
```

---

## Key Design Decisions

Every hyperparameter and threshold is justified by a figure or statistic from a prior notebook.

- **Lag selection** (lag_1h, lag_3h, lag_24h, lag_168h): included because ACF exceeded 0.30 at those lags in notebook 03. Lag_6h excluded (ACF = 0.285, below threshold).
- **Temperature threshold T = 12 degrees C** for the `leisure_score` feature: read from figure `03_04`, where weekend demand first exceeds weekday demand.
- **K = 5 clusters**: silhouette score peaked at K = 5 (0.294); inertia elbow was at K = 10. I chose the lower K for interpretability, as fewer cluster types are easier for an operator to understand.
- **Feature weights**: top-5 LightGBM features (rolling_mean_24h, rolling_mean_3h, rolling_mean_12h, lag_168h, hour_cos) receive weight 3.0; ranks 6 to 15 receive 1.5; remainder 1.0. Weights derived from notebook 06 importance rankings.
- **k = 50 neighbours, sigma = 1.0**: k provides enough diversity; a neighbour at distance 1.0 in the scaled feature space receives weight e^(-0.5) ~ 0.607 relative to the nearest neighbour.
