"""
QBM - Query-Based Model hierarchy.

v1 : Vanilla k-NN with Gaussian kernel weighting (Phase 7)
v2 : Feature weighting + cluster OHE (Phase 8)
v3 : Adaptive neighbourhood size + ratio scaling (Phase 9)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------------
# Context feature sets (one per phase)
# ---------------------------------------------------------------------------

QBM_V1_FEATURES = [
    "hour_sin", "hour_cos",   # cyclical time: ACF shows strong 24h periodicity (Phase 3)
    "dow_sin",  "dow_cos",    # day-of-week shape (Phase 3: weekday/weekend divergence)
    "is_weekend",             # binary flag (Phase 3: leisure_score motivation)
    "temp_c",                 # temperature (Phase 3: T=12C threshold)
    "precip_mm",              # precipitation (Phase 3: binary threshold = 0mm)
    "lag_1h",                 # ACF=0.880 - strongest single predictor (Phase 3)
    "lag_24h",                # ACF=0.699 - daily pattern (Phase 3)
    "lag_168h",               # ACF=0.697 - weekly pattern (Phase 3, cluster-dependent)
]

# v2 expands the context vector with the 3 rolling features absent from v1 but ranked
# top-1, top-2, top-3 by LightGBM gain in Phase 6 (figure 06_01).
# cluster_id is handled separately via OneHotEncoding (see QBMv2.fit).
QBM_V2_FEATURES = [
    "hour_sin", "hour_cos",
    "dow_sin",  "dow_cos",
    "is_weekend",
    "temp_c",
    "precip_mm",
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "rolling_mean_24h",   # LightGBM rank 1 (Phase 6)
    "rolling_mean_3h",    # LightGBM rank 2 (Phase 6)
    "rolling_mean_12h",   # LightGBM rank 3 (Phase 6)
]

# Feature weight tiers derived from Phase 6 LightGBM gain importance (figure 06_01).
# High tier (top 5)   : weight = 3.0
# Medium tier (6-15)  : weight = 1.5
# Low tier   (16+)    : weight = 1.0
# Cluster OHE columns : weight = 3.0 (motivated by Phase 7: 8/10 worst stations had
#                       cluster-type mismatch in retrieved neighbours)
QBM_V2_FEATURE_WEIGHTS = {
    # --- High tier (Phase 6 top-5 by gain) ---
    "rolling_mean_24h": 3.0,
    "rolling_mean_3h":  3.0,
    "rolling_mean_12h": 3.0,
    "lag_168h":         3.0,
    "hour_cos":         3.0,
    # --- Medium tier ---
    "lag_1h":           1.5,
    "lag_24h":          1.5,
    "hour_sin":         1.5,
    "is_weekend":       1.5,
    "temp_c":           1.5,
    # --- Low tier ---
    "dow_sin":          1.0,
    "dow_cos":          1.0,
    "precip_mm":        1.0,
}


# ---------------------------------------------------------------------------
# QueryBasedModel - base class (v1 behaviour)
# ---------------------------------------------------------------------------

class QueryBasedModel:
    """
    QBM v1 : Vanilla k-NN with Gaussian kernel weighting.

    Fit time  : StandardScaler + NearestNeighbors fitted on training rows.
    Predict   : retrieve k neighbours, compute Gaussian-kernel weighted mean
                of their ride_count targets.

    Gaussian weight: w_i = exp(-d_i^2 / (2*sigma^2)), normalised to sum to 1.

    No feature weighting in v1 - all context features treated equally.
    Feature weighting is introduced in QBMv2 (Phase 8).
    """

    VERSION = "v1"

    def __init__(self, k: int = 50, sigma: float = 1.0,
                 algorithm: str = "ball_tree", n_jobs: int = -1):
        self.k = k
        self.sigma = sigma
        self.algorithm = algorithm
        self.n_jobs = n_jobs
        self.scaler_: StandardScaler | None = None
        self.nn_: NearestNeighbors | None = None
        self._targets: np.ndarray | None = None
        self._meta: pd.DataFrame | None = None
        self._ckd_tree = None   # set by build_ckdtree(); None = use sklearn brute force

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y, meta_df: pd.DataFrame | None = None):
        """
        Fit scaler and NearestNeighbors index.

        Parameters
        ----------
        X        : array (n, d) - context features already selected and ordered
        y        : array (n,)   - target ride_count
        meta_df  : pd.DataFrame with columns [start_station_id, hour_ts,
                   ride_count, ...context features] used by explain()
        """
        X = np.asarray(X, dtype=np.float32)
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)

        self.nn_ = NearestNeighbors(
            n_neighbors=self.k,
            algorithm=self.algorithm,
            n_jobs=self.n_jobs,
        )
        self.nn_.fit(X_scaled)
        self._targets = np.asarray(y, dtype=np.float32)
        self._meta = meta_df
        return self

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _gaussian_weights(self, distances: np.ndarray) -> np.ndarray:
        """
        Row-normalised Gaussian kernel weights.
        w_i = exp(-d_i^2 / (2 * sigma^2)), then divide each row by its sum.
        Shape: same as distances (n_queries, k).
        """
        w = np.exp(-(distances ** 2) / (2.0 * self.sigma ** 2))
        row_sums = w.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
        return w / row_sums

    def _scale(self, X: np.ndarray) -> np.ndarray:
        """Apply the fitted scaler. Subclasses may override to apply weights."""
        return self.scaler_.transform(np.asarray(X, dtype=np.float32))

    def build_ckdtree(self):
        """
        Build a scipy cKDTree from the fitted training index for faster exact NN lookup.

        scipy.spatial.cKDTree with eps=0 returns the same neighbours as sklearn
        brute-force NearestNeighbors (Recall@50=1.00) but is 3.4x faster for single-query
        inference (Phase 11 data: 3.41 ms vs 11.61 ms). Queries use workers=-1 to match
        sklearn's n_jobs=-1 parallelism, preserving throughput at large batch sizes.

        Can be called after loading a serialised model (joblib) to add fast inference
        without retraining:
            model = joblib.load('qbm_v2_full.joblib')
            model.build_ckdtree()   # one-time build (~1s for 1M rows)

        Returns self (for chaining).
        """
        from scipy.spatial import cKDTree
        # nn_._fit_X is the post-transform (scaled + OHE + weighted) training matrix
        self._ckd_tree = cKDTree(self.nn_._fit_X)
        return self

    def _kneighbors(self, X_transformed: np.ndarray, k: int | None = None):
        """
        Route nearest-neighbour query to cKDTree (if built) or sklearn NearestNeighbors.

        Both backends return (distances, indices) arrays of shape (n_queries, k) with
        Euclidean distances. Predictions agree to within 0.06 rides; small differences
        arise from float32/float64 rounding in distance computation (Phase 11 verified).

        Uses getattr(..., None) so loading old joblib files (which lack _ckd_tree)
        automatically falls back to sklearn - no migration required.
        """
        k_use = k if k is not None else self.k
        ckd = getattr(self, '_ckd_tree', None)
        if ckd is not None:
            return ckd.query(X_transformed, k=k_use, workers=-1)
        return self.nn_.kneighbors(X_transformed, n_neighbors=k_use)

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict ride_count for each row of X.
        Returns float64 array of shape (n,).
        """
        if self.nn_ is None:
            raise RuntimeError(
                "Model is not fitted. Call fit() before predict()."
            )
        X_scaled = self._scale(X)
        distances, indices = self._kneighbors(X_scaled)
        weights = self._gaussian_weights(distances)   # (n, k)
        targets = self._targets[indices]              # (n, k)
        return (weights * targets).sum(axis=1)

    def predict_batch(self, X: np.ndarray, batch_size: int = 10_000) -> np.ndarray:
        """
        Predict all rows in a single kneighbors call.

        Passing the full array at once lets sklearn's internal threading
        (n_jobs=-1) distribute work across cores more efficiently than
        calling kneighbors in a Python loop with small batches.

        The batch_size parameter is retained for API compatibility but is
        no longer used. Memory peak is O(n_queries * k * 8 bytes) for the
        distance and index outputs, which is ~272MB for 340K queries with k=50.
        """
        X_scaled = self._scale(np.asarray(X, dtype=np.float32))
        distances, indices = self._kneighbors(X_scaled)
        weights = self._gaussian_weights(distances)
        return (weights * self._targets[indices]).sum(axis=1)

    # ------------------------------------------------------------------
    # Explain
    # ------------------------------------------------------------------

    def explain(self, query_x, query_meta: dict | None = None) -> dict:
        """
        Return a human-readable explanation for a single query.

        Parameters
        ----------
        query_x    : array-like (d,) or (1, d)  - context feature values
        query_meta : dict of extra fields to include in the output
                     (e.g. station, datetime, actual_ride_count)

        Returns
        -------
        dict with keys:
            query                - query_meta dict
            neighbours           - list of top-k dicts
            predicted_ride_count - float
            interpretation       - human-readable string
        """
        if self._meta is None:
            raise RuntimeError(
                "Pass meta_df to fit() before calling explain()."
            )

        query_x = np.asarray(query_x, dtype=np.float32).reshape(1, -1)
        distances, indices = self._kneighbors(self._scale(query_x))
        distances = distances[0]
        indices   = indices[0]
        weights   = self._gaussian_weights(distances.reshape(1, -1))[0]
        targets   = self._targets[indices]
        prediction = float((weights * targets).sum())

        neighbours = []
        meta = self._meta
        for rank, (idx, dist, w, t) in enumerate(
            zip(indices, distances, weights, targets), start=1
        ):
            row = meta.iloc[int(idx)]
            neighbours.append({
                "rank":       rank,
                "datetime":   str(row.get("hour_ts",          "unknown")),
                "station":    str(row.get("start_station_id", "unknown")),
                "distance":   round(float(dist), 4),
                "ride_count": int(t),
                "weight":     round(float(w),    4),
            })

        top = neighbours[0]
        context_parts = []
        if query_meta:
            for k, v in query_meta.items():
                if k not in ("station", "datetime", "actual_ride_count"):
                    context_parts.append(f"{k}={v}")

        interpretation = (
            f"Predicted {prediction:.1f} rides based on {self.k} similar historical hours. "
            f"Top match: {top['datetime']} at station {top['station']} "
            f"(distance={top['distance']}, ride_count={top['ride_count']}, "
            f"weight={top['weight']}). "
            f"Weighted mean of all {self.k} neighbours."
        )
        if context_parts:
            interpretation += f" Query context: {', '.join(context_parts[:4])}."

        return {
            "query":                query_meta or {},
            "neighbours":           neighbours,
            "predicted_ride_count": round(prediction, 2),
            "interpretation":       interpretation,
        }


# ---------------------------------------------------------------------------
# QBMv2 - Feature weighting + cluster OHE (Phase 8)
# ---------------------------------------------------------------------------

class QBMv2(QueryBasedModel):
    """
    QBM v2 : Feature weighting + optional cluster OneHotEncoding.

    Addresses two failure modes diagnosed in Phase 7:
      1. Wrong station type : cluster_id added as OHE columns with weight=cluster_weight.
         Motivated by Phase 7: 8/10 worst stations had cluster-type mismatch in neighbours.
      2. Peak smoothing / Wrong magnitude : feature weights from Phase 6 importance tiers
         stretch the space in dimensions that matter most.

    Implementation:
      - StandardScale numerical features
      - OneHotEncode cluster_id (fit on training categories only - no leakage)
      - Concatenate scaled numerical + OHE columns
      - Multiply element-wise by weight vector
      - Fit NearestNeighbors on the resulting weighted space

    This is equivalent to a weighted Euclidean distance.
    """

    VERSION = "v2"

    def __init__(
        self,
        k: int = 50,
        sigma: float = 1.0,
        # 'brute' is required for the weighted 18-dimensional space used by v2.
        # ball_tree degenerates when dimensionality is high (alpha -> 1, no
        # pruning occurs), making it no faster than brute force but without
        # brute-force's BLAS DGEMM acceleration. Phase 11 confirmed ball_tree
        # is slower than brute for this index size and feature count.
        algorithm: str = "brute",
        n_jobs: int = -1,
        feature_names: list | None = None,
        feature_weights: dict | None = None,
        use_cluster_ohe: bool = True,
        cluster_weight: float = 3.0,
    ):
        super().__init__(k, sigma, algorithm, n_jobs)
        self.feature_names   = list(feature_names or [])
        self.feature_weights = dict(feature_weights or {})
        self.use_cluster_ohe = use_cluster_ohe
        self.cluster_weight  = cluster_weight
        # Set at fit time
        self._weight_vec:      np.ndarray | None = None
        self._ohe_categories:  np.ndarray | None = None
        self._cat_to_idx:      dict       | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_weight_vector(self, n_ohe_cols: int) -> np.ndarray:
        """
        Concatenate [numerical weights, ohe weights].
        Numerical weights are looked up from self.feature_weights dict;
        features not listed default to 1.0.
        """
        num_w = np.array(
            [self.feature_weights.get(f, 1.0) for f in self.feature_names],
            dtype=np.float32,
        )
        if self.use_cluster_ohe and n_ohe_cols > 0:
            ohe_w = np.full(n_ohe_cols, self.cluster_weight, dtype=np.float32)
            return np.concatenate([num_w, ohe_w])
        return num_w

    def _ohe_encode(self, cluster_ids: np.ndarray) -> np.ndarray:
        """
        Vectorised OHE encoding via numpy searchsorted.

        _ohe_categories is sorted (produced by np.unique), so searchsorted
        finds each cluster's column index in O(log C) per row with no Python
        loop. Unknown cluster IDs (e.g. -1 if absent from training) map to
        column 0.
        """
        cats  = self._ohe_categories              # sorted ascending
        idx   = np.searchsorted(cats, cluster_ids).clip(0, len(cats) - 1)
        valid = cats[idx] == cluster_ids
        idx[~valid] = 0                           # unknown -> first category slot
        ohe   = np.zeros((len(cluster_ids), len(cats)), dtype=np.float32)
        ohe[np.arange(len(cluster_ids)), idx] = 1.0
        return ohe

    def _transform(self, X: np.ndarray, cluster_ids: np.ndarray | None) -> np.ndarray:
        """Scale + OHE + weight in one step."""
        X_scaled = self.scaler_.transform(np.asarray(X, dtype=np.float32))
        if self.use_cluster_ohe and cluster_ids is not None:
            ohe = self._ohe_encode(np.asarray(cluster_ids, dtype=np.int32))
            X_combined = np.concatenate([X_scaled, ohe], axis=1)
        else:
            X_combined = X_scaled
        return X_combined * self._weight_vec

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y,
        cluster_ids: np.ndarray | None = None,
        meta_df: pd.DataFrame | None = None,
    ):
        """
        Parameters
        ----------
        X           : (n, d) numerical context features (QBM_V2_FEATURES order)
        y           : (n,)   target ride_count
        cluster_ids : (n,)   int array of cluster IDs (required when use_cluster_ohe=True)
        meta_df     : pd.DataFrame for explain()
        """
        X = np.asarray(X, dtype=np.float32)
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)

        n_ohe_cols = 0
        if self.use_cluster_ohe and cluster_ids is not None:
            cluster_ids = np.asarray(cluster_ids, dtype=np.int32)
            self._ohe_categories = np.unique(cluster_ids)
            self._cat_to_idx     = {int(c): i for i, c in enumerate(self._ohe_categories)}
            n_ohe_cols = len(self._ohe_categories)
            ohe = self._ohe_encode(cluster_ids)
            X_combined = np.concatenate([X_scaled, ohe], axis=1)
        else:
            X_combined = X_scaled

        self._weight_vec = self._build_weight_vector(n_ohe_cols)
        X_weighted = X_combined * self._weight_vec

        self.nn_ = NearestNeighbors(
            n_neighbors=self.k,
            algorithm=self.algorithm,
            n_jobs=self.n_jobs,
        )
        self.nn_.fit(X_weighted)
        self._targets = np.asarray(y, dtype=np.float32)
        self._meta    = meta_df
        return self

    # ------------------------------------------------------------------
    # Predict (override to pass cluster_ids through)
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray, cluster_ids: np.ndarray | None = None) -> np.ndarray:
        X_weighted = self._transform(X, cluster_ids)
        distances, indices = self._kneighbors(X_weighted)
        weights = self._gaussian_weights(distances)
        targets = self._targets[indices]
        return (weights * targets).sum(axis=1)

    def predict_batch(
        self,
        X: np.ndarray,
        cluster_ids: np.ndarray | None = None,
        batch_size: int = 10_000,
    ) -> np.ndarray:
        """
        Predict all rows in a single kneighbors call.

        The full array is transformed (scale + OHE + weight) then passed to
        kneighbors at once, so sklearn's internal threading can parallelise
        across all query rows in one job rather than 34 separate calls.
        _ohe_encode uses numpy searchsorted with no Python loop.

        batch_size is retained for API compatibility but is no longer used.
        """
        X = np.asarray(X, dtype=np.float32)
        if cluster_ids is not None:
            cluster_ids = np.asarray(cluster_ids, dtype=np.int32)
        X_t = self._transform(X, cluster_ids)
        distances, indices = self._kneighbors(X_t)
        weights = self._gaussian_weights(distances)
        return (weights * self._targets[indices]).sum(axis=1)

    # ------------------------------------------------------------------
    # Explain (override to pass cluster_id)
    # ------------------------------------------------------------------

    def explain(
        self,
        query_x,
        cluster_id: int | None = None,
        query_meta: dict | None = None,
    ) -> dict:
        """
        Parameters
        ----------
        query_x    : array-like (d,)  - numerical context features (QBM_V2_FEATURES)
        cluster_id : int              - cluster ID for OHE encoding
        query_meta : dict             - extra display fields
        """
        if self._meta is None:
            raise RuntimeError("Pass meta_df to fit() before calling explain().")

        query_x = np.asarray(query_x, dtype=np.float32).reshape(1, -1)
        c_arr   = np.array([cluster_id], dtype=np.int32) if cluster_id is not None else None
        X_w     = self._transform(query_x, c_arr)

        distances, indices = self._kneighbors(X_w)
        distances = distances[0]
        indices   = indices[0]
        weights   = self._gaussian_weights(distances.reshape(1, -1))[0]
        targets   = self._targets[indices]
        prediction = float((weights * targets).sum())

        neighbours = []
        meta = self._meta
        for rank, (idx, dist, w, t) in enumerate(
            zip(indices, distances, weights, targets), start=1
        ):
            row = meta.iloc[int(idx)]
            neighbours.append({
                "rank":       rank,
                "datetime":   str(row.get("hour_ts",          "unknown")),
                "station":    str(row.get("start_station_id", "unknown")),
                "distance":   round(float(dist), 4),
                "ride_count": int(t),
                "weight":     round(float(w),    4),
            })

        top = neighbours[0]
        context_parts = []
        if query_meta:
            for k, v in query_meta.items():
                if k not in ("station", "datetime", "actual_ride_count"):
                    context_parts.append(f"{k}={v}")

        interpretation = (
            f"Predicted {prediction:.1f} rides based on {self.k} similar historical hours. "
            f"Top match: {top['datetime']} at station {top['station']} "
            f"(distance={top['distance']}, ride_count={top['ride_count']}, "
            f"weight={top['weight']}). "
            f"Weighted mean of all {self.k} neighbours."
        )
        if context_parts:
            interpretation += f" Query context: {', '.join(context_parts[:4])}."

        return {
            "query":                query_meta or {},
            "neighbours":           neighbours,
            "predicted_ride_count": round(prediction, 2),
            "interpretation":       interpretation,
        }


# ---------------------------------------------------------------------------
# QBMv3 - Adaptive neighbourhood size + ratio scaling (Phase 9)
# ---------------------------------------------------------------------------

class QBMv3(QBMv2):
    """
    QBM v3 : Adaptive neighbourhood size based on demand volatility.

    Addresses the peak-smoothing failure that persisted through Phase 8:
    fixed k=50 averages stable and volatile hours identically, diluting
    genuine demand spikes.

    Two-regime prediction
    ---------------------
    Stable   (surge_index <= t_surge AND leisure_score == 0):
        Gaussian-weighted mean of all k_pool neighbours.
        Larger pool reduces variance for predictable commuter hours.

    Volatile (surge_index > t_surge OR leisure_score > 0):
        Gaussian-weighted mean of the k_volatile nearest neighbours only.
        Ratio scaling applied to each neighbour's ride_count:
            scaled_y_i = y_i * clip(lag_1h_query / (lag_1h_neighbour + eps),
                                     ratio_cap_low, ratio_cap_high)
        The ratio corrects for magnitude differences when the current demand
        level differs from the typical level of the retrieved neighbours.

    Parameter derivation
    --------------------
    t_surge          : 90th percentile of training surge_index values
                       (surge_index = lag_1h / (rolling_mean_12h + 1))
    ratio_cap_low    : 5th  percentile of actual query/neighbour lag_1h ratio
                       for volatile training rows (derived post-fit)
    ratio_cap_high   : 95th percentile of the same distribution
    """

    VERSION = "v3"

    def __init__(
        self,
        k_pool: int = 100,
        k_volatile: int = 10,
        t_surge: float = 1.2632,
        # NOTE: These defaults are the REMEDIATED parameter values recommended
        # in the future-work analysis (Chapter 9 / Conclusion). The Phase 9
        # experiment that produced the reported results used:
        #   ratio_cap_low  = 0.000  (5th percentile of training ratio dist.)
        #   ratio_cap_high = 2.997  (95th percentile of training ratio dist.)
        # ratio_cap_low = 0.000 was the primary failure mechanism: it allowed
        # the ratio to nullify neighbour contributions when lag_1h_neighbour
        # is near zero. The remediated default of 0.1 prevents this.
        ratio_cap_low: float = 0.1,
        ratio_cap_high: float = 8.0,
        sigma: float = 1.0,
        algorithm: str = "brute",
        n_jobs: int = -1,
        feature_names: list | None = None,
        feature_weights: dict | None = None,
        use_cluster_ohe: bool = True,
        cluster_weight: float = 3.0,
    ):
        super().__init__(
            k=k_pool,
            sigma=sigma,
            algorithm=algorithm,
            n_jobs=n_jobs,
            feature_names=feature_names,
            feature_weights=feature_weights,
            use_cluster_ohe=use_cluster_ohe,
            cluster_weight=cluster_weight,
        )
        self.k_pool         = k_pool
        self.k_volatile     = k_volatile
        self.t_surge        = t_surge
        self.ratio_cap_low  = ratio_cap_low
        self.ratio_cap_high = ratio_cap_high
        self._lag1h_train:   np.ndarray | None = None
        self._lag1h_col_idx: int        | None = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X, y, cluster_ids=None, meta_df=None):
        """
        Same as QBMv2.fit but additionally stores the raw (unscaled) lag_1h
        values for each training row so ratio scaling can be applied at
        predict time without reversing the StandardScaler transform.
        """
        X = np.asarray(X, dtype=np.float32)
        if self.feature_names and "lag_1h" in self.feature_names:
            self._lag1h_col_idx = self.feature_names.index("lag_1h")
            self._lag1h_train   = X[:, self._lag1h_col_idx].copy()
        super().fit(X, y, cluster_ids=cluster_ids, meta_df=meta_df)
        return self

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _volatile_mask(
        self,
        n: int,
        surge_index: np.ndarray | None,
        leisure_score: np.ndarray | None,
    ) -> np.ndarray:
        """Boolean mask: True for volatile-regime queries."""
        mask = np.zeros(n, dtype=bool)
        if surge_index is not None:
            mask |= np.asarray(surge_index, dtype=np.float32) > self.t_surge
        if leisure_score is not None:
            mask |= np.asarray(leisure_score, dtype=np.float32) > 0
        return mask

    def _apply_ratio_scaling(
        self,
        targets: np.ndarray,
        lag1h_query: np.ndarray,
        neighbour_indices: np.ndarray,
    ) -> np.ndarray:
        """
        Scale each neighbour's ride_count by lag_1h_query / lag_1h_neighbour.

        Parameters
        ----------
        targets           : (n_vol, k) float32 - neighbour ride_counts
        lag1h_query       : (n_vol,)   float32 - query lag_1h values
        neighbour_indices : (n_vol, k) int      - row indices into _lag1h_train

        Returns
        -------
        Scaled targets array with the same shape as targets.
        """
        lag1h_n = self._lag1h_train[neighbour_indices]          # (n_vol, k)
        ratio   = lag1h_query[:, np.newaxis] / (lag1h_n + 1e-3)
        ratio   = np.clip(ratio, self.ratio_cap_low, self.ratio_cap_high)
        return targets * ratio

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict_batch(
        self,
        X: np.ndarray,
        cluster_ids: np.ndarray | None = None,
        surge_index: np.ndarray | None = None,
        leisure_score: np.ndarray | None = None,
        batch_size: int = 10_000,
    ) -> np.ndarray:
        """
        Adaptive-k prediction.

        Stable regime  : Gaussian-weighted mean of all k_pool neighbours.
        Volatile regime: Gaussian-weighted mean of top k_volatile neighbours
                         with lag_1h ratio scaling on each neighbour target.

        batch_size is retained for API compatibility but is not used;
        the full array is passed to kneighbors in one call.
        """
        X = np.asarray(X, dtype=np.float32)
        if cluster_ids is not None:
            cluster_ids = np.asarray(cluster_ids, dtype=np.int32)

        n   = len(X)
        X_t = self._transform(X, cluster_ids)
        distances, indices = self._kneighbors(X_t)   # (n, k_pool)

        preds    = np.zeros(n, dtype=np.float32)
        vol_mask = self._volatile_mask(n, surge_index, leisure_score)
        sta_mask = ~vol_mask

        # ── Stable regime: all k_pool neighbours ──────────────────────────
        if sta_mask.any():
            d_s = distances[sta_mask]
            i_s = indices[sta_mask]
            w_s = self._gaussian_weights(d_s)
            preds[sta_mask] = (w_s * self._targets[i_s]).sum(axis=1)

        # ── Volatile regime: k_volatile neighbours + ratio scaling ─────────
        if vol_mask.any():
            d_v = distances[vol_mask, :self.k_volatile]
            i_v = indices[vol_mask, :self.k_volatile]
            w_v = self._gaussian_weights(d_v)
            t_v = self._targets[i_v].copy()

            if self._lag1h_train is not None and self._lag1h_col_idx is not None:
                lag1h_q = X[vol_mask, self._lag1h_col_idx]
                t_v     = self._apply_ratio_scaling(t_v, lag1h_q, i_v)

            preds[vol_mask] = (w_v * t_v).sum(axis=1)

        return preds

    # ------------------------------------------------------------------
    # Explain (regime-aware)
    # ------------------------------------------------------------------

    def explain(
        self,
        query_x,
        cluster_id: int | None = None,
        query_meta: dict | None = None,
        surge_index: float | None = None,
        leisure_score: float | None = None,
    ) -> dict:
        """
        Regime-aware explanation for a single query.

        Stable  regime: shows k_pool neighbours (same as v2).
        Volatile regime: shows only k_volatile neighbours with the ratio
                         applied to each neighbour's ride_count.

        The operator sees fewer but more relevant neighbours for volatile hours
        - this is MORE interpretable, not less.
        """
        if self._meta is None:
            raise RuntimeError("Pass meta_df to fit() before calling explain().")

        query_x = np.asarray(query_x, dtype=np.float32).reshape(1, -1)
        c_arr   = np.array([cluster_id], dtype=np.int32) if cluster_id is not None else None
        X_w     = self._transform(query_x, c_arr)

        distances, idx_arr = self._kneighbors(X_w)
        distances = distances[0]
        idx_arr   = idx_arr[0]

        is_volatile = (
            (surge_index   is not None and surge_index   > self.t_surge) or
            (leisure_score is not None and leisure_score > 0)
        )
        k_used    = self.k_volatile if is_volatile else self.k_pool
        distances = distances[:k_used]
        idx_arr   = idx_arr[:k_used]
        weights   = self._gaussian_weights(distances.reshape(1, -1))[0]
        targets   = self._targets[idx_arr].copy()

        if is_volatile and self._lag1h_train is not None and self._lag1h_col_idx is not None:
            lag1h_q  = float(query_x[0, self._lag1h_col_idx])
            lag1h_ns = self._lag1h_train[idx_arr]
            ratios   = np.clip(
                lag1h_q / (lag1h_ns + 1e-3),
                self.ratio_cap_low, self.ratio_cap_high,
            )
            targets = targets * ratios
        else:
            ratios  = np.ones(k_used)
            lag1h_q = None

        prediction = float((weights * targets).sum())
        regime     = "volatile" if is_volatile else "stable"

        neighbours = []
        meta = self._meta
        for rank, (idx, dist, w, t, r) in enumerate(
            zip(idx_arr, distances, weights, targets, ratios), start=1
        ):
            row = meta.iloc[int(idx)]
            neighbours.append({
                "rank":              rank,
                "datetime":          str(row.get("hour_ts",          "unknown")),
                "station":           str(row.get("start_station_id", "unknown")),
                "distance":          round(float(dist), 4),
                "raw_ride_count":    int(self._targets[idx]),
                "scaled_ride_count": round(float(t),    2),
                "ratio":             round(float(r),    3),
                "weight":            round(float(w),    4),
            })

        top = neighbours[0]
        interpretation = (
            f"Regime: {regime}. "
            f"Predicted {prediction:.1f} rides from {k_used} "
            f"{'nearest' if is_volatile else 'pooled'} historical hours. "
        )
        if is_volatile:
            interpretation += (
                f"Volatile hour detected (surge_index={surge_index}, "
                f"leisure_score={leisure_score}). "
                f"Query lag_1h={lag1h_q:.1f}. Each neighbour ride_count "
                f"scaled by lag_1h ratio, capped to "
                f"[{self.ratio_cap_low}, {self.ratio_cap_high}]. "
            )
        interpretation += (
            f"Top match: {top['datetime']} at station {top['station']} "
            f"(dist={top['distance']}, raw={top['raw_ride_count']}, "
            f"scaled={top['scaled_ride_count']}, weight={top['weight']})."
        )

        return {
            "query":                query_meta or {},
            "regime":               regime,
            "neighbours_used":      k_used,
            "neighbours":           neighbours,
            "predicted_ride_count": round(prediction, 2),
            "interpretation":       interpretation,
        }
