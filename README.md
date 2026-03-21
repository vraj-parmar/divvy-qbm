# Divvy Hourly Station-Level Demand Prediction

## Project Brief

This project builds an interpretable hourly station-level demand forecasting system for Divvy (Chicago) bikes.

**Core thesis:** A k-NN "Query-Based Model" (QBM) — which says *"these are the 50 most similar past hours, here is what happened next"* — is worth slightly worse aggregate metrics compared to LightGBM, because a human operator can inspect, trust, and act on it. LightGBM + SHAP is a post-hoc explanation of a black box; QBM is inherently transparent.

**Explicit goal:** Get QBM as close to LightGBM performance as possible through justified, data-driven iterations. The gap *is the honest cost of interpretability* and should be quantified, not hidden.

---

## Findings

### Accuracy

| Level | QBM v2 MAE | LightGBM MAE | Winner |
|-------|-----------|-------------|--------|
| Station | 1.1950 | 1.0241 | LightGBM (+16.69%) |
| Cluster | 18.52 | 20.13 | **QBM v2** |
| Network | 79.47 | 84.57 | **QBM v2** |

At the station level, QBM v2 costs +16.69% MAE versus LightGBM. This gap is stable across four fortnightly back-test windows (spread of 0.025 MAE units), confirming it is a structural property of the interpretability trade-off rather than a seasonal artefact.

The gap **reverses at operational granularities**: QBM v2 outperforms LightGBM at cluster and network level because LightGBM has a systematic underprediction bias (residual skewness -9.813) that accumulates across stations. QBM v2's shallower bias (skewness -5.477) means errors partially cancel when aggregated. Summed across 339,748 validation station-hours, LightGBM leaves approximately 93,400 ride-equivalents of unmet demand versus QBM v2's 63,200 ride-equivalents of over-supply.

### Computational cost

| Metric | QBM v2 | LightGBM | Ratio |
|--------|--------|----------|-------|
| Latency, sklearn brute (ms) | 10.66 | 1.17 | 9.1x slower |
| Latency, cKDTree exact (ms) | 3.39 | 1.17 | 2.9x slower |
| Model size on disk (MB) | 168.89 | 16.29 | 10.4x larger |

The `scipy.spatial.cKDTree` exact backend reduces single-query latency from 10.66 ms to 3.39 ms (3.1x speedup) while returning the identical neighbour set (Recall@50 = 1.00). For scheduled batch forecasting at hourly resolution, the latency cost is operationally acceptable.

### Conclusion

For zone-level fleet management — the granularity at which human operators actually make rebalancing decisions — QBM v2 is the more accurate model and the one whose predictions can be inspected, challenged, and authorised against historical evidence. The interpretability cost at individual station level is +0.1709 MAE units, 2.9x higher query latency (cKDTree), and 10.4x greater memory.

---

## Reproduce the Results

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Obtain raw data

Populate the following directories before running any notebooks:

```
data/raw/divvy/          ← 68 monthly Divvy trip CSV files (Apr 2020 to Nov 2025)
                           Download from: https://divvybikes.com/system-data
data/raw/weather/        ← Chicago Weather Database CSV
weather_data.csv           Download from: https://www.kaggle.com/datasets/curiel/chicago-weather-database
```

### 3. Run notebooks in order

```bash
jupyter notebook
```

Execute notebooks `01_ingestion` through `11_inference_benchmark` in sequence. Each notebook reads outputs from the prior phase in `data/processed/` and writes its own outputs there. Figures are saved automatically to `figures/`.

---

## Repository Layout

```
divvy-qbm/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_ingestion.ipynb          ← schema unification, 31M rows
│   ├── 02_cleaning.ipynb           ← hard drops, soft cap, GPS snapping
│   ├── 03_eda.ipynb                ← demand patterns, ACF, weather thresholds
│   ├── 04_feature_engineering.ipynb← lag/rolling/interaction features
│   ├── 05_clustering.ipynb         ← K=5 station clusters (silhouette=0.294)
│   ├── 06_lgbm_baseline.ipynb      ← LightGBM performance ceiling
│   ├── 07_qbm_v1.ipynb             ← vanilla k-NN, failure diagnosis
│   ├── 08_qbm_v2.ipynb             ← feature weighting + cluster OHE, ablation
│   ├── 09_qbm_v3.ipynb             ← adaptive neighbourhood (documented failure)
│   ├── 10_evaluation.ipynb         ← final comparison, backtesting, residuals
│   └── 11_inference_benchmark.ipynb← latency, throughput, cKDTree backend
├── src/
│   └── models/
│       └── qbm.py                  ← QBM class hierarchy (v1, v2, v3)
├── tests/
│   └── test_qbm.py                 ← 100% coverage unit tests
├── figures/                        ← all phase output plots (phases 1-11)
├── models/                         ← saved evaluation results (JSON)
│   ├── lgbm_results.json
│   ├── qbm_v1_results.json
│   ├── qbm_v2_results.json
│   ├── qbm_v3_results.json
│   └── phase10_results.json
└── data/
    ├── raw/                        ← not tracked (download separately)
    └── processed/                  ← not tracked (generated by notebooks)
```

---

## Key Design Decisions

Every hyperparameter and threshold in this project is justified by a figure from a prior phase — no magic numbers. Examples:

- **Lag selection** (lag_1h, lag_3h, lag_24h, lag_168h): ACF > 0.30 threshold from notebook 03
- **Temperature threshold T=12°C** for `leisure_score`: read from figure `03_04` where weekend demand first exceeds weekday
- **K=5 clusters**: silhouette score peaked at K=5 (0.294); inertia elbow at K=10; lower K chosen for interpretability
- **Feature weights** (top-5 features get weight=3.0): derived from LightGBM feature importance in notebook 06
- **k=50 neighbours, σ=1.0**: k provides enough diversity; σ means a neighbour at distance 1.0 receives weight e^(-0.5) ≈ 0.607
