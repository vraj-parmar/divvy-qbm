import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
import numpy as np
import pandas as pd
from src.models.qbm import QueryBasedModel, QBMv2, QBMv3

@pytest.fixture
def data_v1():
    np.random.seed(42)
    n = 50
    X = np.random.rand(n, 4)
    y = np.random.rand(n) * 10
    meta_df = pd.DataFrame({
        "start_station_id": ["STN_" + str(i % 3) for i in range(n)],
        "hour_ts": pd.date_range("2024-01-01", periods=n, freq="h"),
        "ride_count": y
    })
    return X, y, meta_df

@pytest.fixture
def data_v2(data_v1):
    X, y, meta_df = data_v1
    cluster_ids = np.random.choice([0, 1, 2], size=len(X))
    return X, y, cluster_ids, meta_df

# --- QBM v1 Tests ---

def test_qbm_v1_fit_predict(data_v1):
    X, y, meta_df = data_v1
    model = QueryBasedModel(k=5, sigma=1.0)
    model.fit(X, y, meta_df=meta_df)
    
    assert model.scaler_ is not None
    assert model.nn_ is not None

    preds = model.predict(X[:5])
    assert preds.shape == (5,)
    assert not np.isnan(preds).any()

    preds_batch = model.predict_batch(X[:5])
    assert preds_batch.shape == (5,)
    np.testing.assert_allclose(preds, preds_batch)

def test_qbm_v1_gaussian_weights():
    model = QueryBasedModel(k=3, sigma=1.0)
    # distance 0 -> weight 1, distance large -> weight ~0
    dists = np.array([[0.0, 1.0, 10.0]])
    w = model._gaussian_weights(dists)
    assert w.shape == (1, 3)
    np.testing.assert_allclose(w.sum(axis=1), np.array([1.0]))
    assert w[0, 0] > w[0, 1] > w[0, 2]

def test_qbm_v1_gaussian_weights_zero_sum():
    model = QueryBasedModel(k=3, sigma=0.1) # tiny sigma so large dists -> 0 weights
    dists = np.array([[100.0, 100.0, 100.0]])
    w = model._gaussian_weights(dists)
    # If all weights are 0, row sum becomes 1 in denominator to prevent div by zero, 
    # so weights stay 0, but since they are 0 sum should technically be 0.
    # The gaussian formula handles empty sums.
    assert not np.isnan(w).any()

def test_qbm_v1_explain(data_v1):
    X, y, meta_df = data_v1
    model = QueryBasedModel(k=3, sigma=1.0)
    
    with pytest.raises(RuntimeError):
        model.explain(X[0])
    
    model.fit(X, y, meta_df=meta_df)
    
    explanation = model.explain(X[0], {"actual_ride_count": y[0], "temp_c": 20})
    assert "neighbours" in explanation
    assert len(explanation["neighbours"]) == 3
    assert "temp_c=20" in explanation["interpretation"]
    assert "query" in explanation

# --- QBM v2 Tests ---

def test_qbm_v2_fit_predict(data_v2):
    X, y, cluster_ids, meta_df = data_v2
    feature_names = ["f1", "f2", "f3", "f4"]
    feature_weights = {"f1": 2.0, "f3": 0.5}

    model = QBMv2(k=5, feature_names=feature_names, feature_weights=feature_weights, 
                  use_cluster_ohe=True, cluster_weight=3.0)
    model.fit(X, y, cluster_ids=cluster_ids, meta_df=meta_df)

    assert model._weight_vec is not None
    assert len(model._weight_vec) == 4 + len(np.unique(cluster_ids))
    assert model._weight_vec[0] == 2.0  # f1
    assert model._weight_vec[1] == 1.0  # f2 defaulted
    assert model._weight_vec[4] == 3.0  # ohe

    preds = model.predict(X[:5], cluster_ids[:5])
    assert preds.shape == (5,)

    preds_batch = model.predict_batch(X[:5], cluster_ids[:5])
    np.testing.assert_allclose(preds, preds_batch)

def test_qbm_v2_no_ohe(data_v2):
    X, y, cluster_ids, meta_df = data_v2
    feature_names = ["f1", "f2", "f3", "f4"]
    model = QBMv2(k=5, feature_names=feature_names, use_cluster_ohe=False)
    model.fit(X, y, cluster_ids=None, meta_df=meta_df)
    
    assert len(model._weight_vec) == X.shape[1]
    preds = model.predict(X[:3])
    assert preds.shape == (3,)

def test_qbm_v2_explain(data_v2):
    X, y, cluster_ids, meta_df = data_v2
    feature_names = ["f1", "f2", "f3", "f4"]
    model = QBMv2(k=3, feature_names=feature_names, use_cluster_ohe=True)
    
    with pytest.raises(RuntimeError):
        model.explain(X[0], cluster_id=cluster_ids[0])
        
    model.fit(X, y, cluster_ids=cluster_ids, meta_df=meta_df)
    
    exp = model.explain(X[0], cluster_id=cluster_ids[0], query_meta={"test": 1})
    assert len(exp["neighbours"]) == 3
    assert "test=1" in exp["interpretation"]


# --- QBM v3 Tests ---

@pytest.fixture
def data_v3(data_v2):
    X, y, cluster_ids, meta_df = data_v2
    surge_index = np.random.rand(len(X)) * 2
    leisure_score = np.random.choice([0, 1], size=len(X))
    return X, y, cluster_ids, meta_df, surge_index, leisure_score

def test_qbm_v3_fit_predict(data_v3):
    X, y, cluster_ids, meta_df, surge_index, leisure_score = data_v3
    feature_names = ["lag_1h", "f2", "f3", "f4"]
    
    model = QBMv3(k_pool=6, k_volatile=2, t_surge=1.0, feature_names=feature_names)
    model.fit(X, y, cluster_ids=cluster_ids, meta_df=meta_df)

    assert model._lag1h_train is not None
    assert model._lag1h_col_idx == 0

    preds = model.predict_batch(X[:10], cluster_ids[:10], surge_index[:10], leisure_score[:10])
    assert preds.shape == (10,)

def test_qbm_v3_volatile_mask():
    model = QBMv3(t_surge=1.5)
    surge = np.array([1.0, 2.0, 1.0, 2.0])
    leisure = np.array([0, 0, 1, 1])
    # volatile if surge > 1.5 OR leisure > 0
    # -> False, True, True, True
    mask = model._volatile_mask(4, surge, leisure)
    np.testing.assert_array_equal(mask, [False, True, True, True])

def test_qbm_v3_ratio_scaling(data_v3):
    X, y, cluster_ids, meta_df, surge_index, leisure_score = data_v3
    feature_names = ["lag_1h", "f2", "f3", "f4"]
    model = QBMv3(ratio_cap_low=0.5, ratio_cap_high=2.0, feature_names=feature_names)
    model.fit(X, y, cluster_ids=cluster_ids, meta_df=meta_df)
    
    targets = np.array([[10.0, 20.0]])
    lag1h_query = np.array([10.0])
    # If neighbour lag is 5, ratio is 10/5 = 2.0
    # If neighbour lag is 40, ratio is 10/40 = 0.25 -> clamped to 0.5
    # Let's mock _lag1h_train directly
    model._lag1h_train = np.array([5.0, 40.0])
    idx = np.array([[0, 1]])
    
    scaled = model._apply_ratio_scaling(targets, lag1h_query, idx)
    # targets: 10 * 2.0 = 20
    # targets: 20 * 0.5 = 10
    np.testing.assert_allclose(scaled, [[20.0, 10.0]], rtol=1e-2)

def test_qbm_v3_explain_stable(data_v3):
    X, y, cluster_ids, meta_df, surge_index, leisure_score = data_v3
    feature_names = ["lag_1h", "f2", "f3", "f4"]
    model = QBMv3(k_pool=5, k_volatile=2, t_surge=2.0, feature_names=feature_names) # all stable
    
    with pytest.raises(RuntimeError):
        model.explain(X[0], cluster_id=cluster_ids[0], surge_index=0, leisure_score=0)
        
    model.fit(X, y, cluster_ids=cluster_ids, meta_df=meta_df)
    
    # Force stable by passing surge=0, leisure=0
    exp = model.explain(X[0], cluster_id=cluster_ids[0], surge_index=0, leisure_score=0)
    assert exp["regime"] == "stable"
    assert len(exp["neighbours"]) == 5

def test_qbm_v3_explain_volatile(data_v3):
    X, y, cluster_ids, meta_df, surge_index, leisure_score = data_v3
    feature_names = ["lag_1h", "f2", "f3", "f4"]
    model = QBMv3(k_pool=5, k_volatile=2, t_surge=1.0, feature_names=feature_names)
    model.fit(X, y, cluster_ids=cluster_ids, meta_df=meta_df)

    # Force volatile by passing surge=2.0
    exp = model.explain(X[0], cluster_id=cluster_ids[0], surge_index=2.0, leisure_score=0)
    assert exp["regime"] == "volatile"
    assert len(exp["neighbours"]) == 2
    assert "scaled_ride_count" in exp["neighbours"][0]


# --- cKDTree backend tests ---

def test_build_ckdtree_v1(data_v1):
    """build_ckdtree() sets _ckd_tree and predictions stay close to sklearn brute."""
    X, y, meta_df = data_v1
    model = QueryBasedModel(k=5, sigma=1.0)
    model.fit(X, y, meta_df=meta_df)

    assert getattr(model, '_ckd_tree', None) is None

    model.build_ckdtree()
    assert model._ckd_tree is not None

    preds_ckd   = model.predict_batch(X[:10])

    # Rebuild without cKDTree to get brute-force reference
    model_brute = QueryBasedModel(k=5, sigma=1.0)
    model_brute.fit(X, y, meta_df=meta_df)
    preds_brute = model_brute.predict_batch(X[:10])

    # Predictions should be close (small float rounding differences are acceptable)
    np.testing.assert_allclose(preds_ckd, preds_brute, atol=0.1)


def test_build_ckdtree_v2(data_v2):
    """build_ckdtree() works on QBMv2 with OHE; predictions match brute within tolerance."""
    X, y, cluster_ids, meta_df = data_v2
    feature_names = ["f1", "f2", "f3", "f4"]

    model = QBMv2(k=5, feature_names=feature_names, use_cluster_ohe=True)
    model.fit(X, y, cluster_ids=cluster_ids, meta_df=meta_df)
    model.build_ckdtree()

    preds_ckd = model.predict_batch(X[:10], cluster_ids[:10])

    model_brute = QBMv2(k=5, feature_names=feature_names, use_cluster_ohe=True)
    model_brute.fit(X, y, cluster_ids=cluster_ids, meta_df=meta_df)
    preds_brute = model_brute.predict_batch(X[:10], cluster_ids[:10])

    np.testing.assert_allclose(preds_ckd, preds_brute, atol=0.1)


def test_build_ckdtree_chaining(data_v1):
    """build_ckdtree() returns self, enabling method chaining."""
    X, y, meta_df = data_v1
    model = QueryBasedModel(k=5, sigma=1.0).fit(X, y, meta_df=meta_df)
    result = model.build_ckdtree()
    assert result is model


def test_ckdtree_fallback_without_build(data_v1):
    """_kneighbors falls back to sklearn if build_ckdtree() was never called."""
    X, y, meta_df = data_v1
    model = QueryBasedModel(k=5, sigma=1.0)
    model.fit(X, y, meta_df=meta_df)
    # _ckd_tree is None -> should use sklearn path without error
    preds = model.predict_batch(X[:5])
    assert preds.shape == (5,)
    assert not np.isnan(preds).any()
