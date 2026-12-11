"""Unsupervised batch models with reusable training-time calibration."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.utils.validation import check_is_fitted

from .features import build_features


SHARING_FEATURES = (
    "n_unique_ips", "n_unique_subnets_24", "n_unique_asns", "n_unique_countries",
    "n_unique_cities", "n_unique_devices", "n_unique_device_types", "n_unique_os",
    "n_unique_browsers", "n_unique_full_contexts", "context_entropy",
    "primary_context_share", "rapid_context_switches", "rapid_switch_rate",
    "rapid_geo_switches", "rtt_std", "hour_std",
)
SHARING_LOG_FEATURES = tuple(
    name for name in SHARING_FEATURES
    if name.startswith("n_unique_") and name != "n_unique_device_types"
) + ("rapid_context_switches", "rapid_geo_switches", "rtt_std")
MULTI_FEATURES = (
    "n_unique_users", "user_entropy", "primary_user_share", "users_per_login",
    "rapid_account_switches", "rapid_acct_switch_rate", "total_logins", "rtt_std",
)
MULTI_LOG_FEATURES = ("n_unique_users", "rapid_account_switches", "total_logins", "rtt_std")


@dataclass
class DetectionResult:
    accounts: pd.DataFrame
    contexts: pd.DataFrame


class _ViewModel:
    def __init__(self, *, sharing: bool, random_state: int, n_clusters: int):
        self.sharing = sharing
        self.random_state = random_state
        self.n_clusters = n_clusters
        self.features = SHARING_FEATURES if sharing else MULTI_FEATURES
        self.log_features = SHARING_LOG_FEATURES if sharing else MULTI_LOG_FEATURES

    def _matrix(self, frame: pd.DataFrame) -> pd.DataFrame:
        matrix = frame.loc[:, list(self.features)].astype(float).copy()
        matrix.loc[:, list(self.log_features)] = np.log1p(matrix.loc[:, list(self.log_features)].clip(lower=0))
        if not np.isfinite(matrix.to_numpy()).all():
            raise ValueError("Model features must be finite")
        return matrix

    def _signals(self, frame: pd.DataFrame) -> np.ndarray:
        if self.sharing:
            return np.column_stack((frame["context_entropy"], np.log1p(frame["rapid_context_switches"])))
        return np.column_stack((np.log1p(frame["n_unique_users"]), np.log1p(frame["rapid_account_switches"])))

    def fit(self, frame: pd.DataFrame) -> "_ViewModel":
        view = "accounts" if self.sharing else "contexts"
        if len(frame) < 2:
            raise ValueError(f"Training requires at least 2 {view} with >=2 successful logins each")
        self.scaler = RobustScaler()
        matrix = self.scaler.fit_transform(self._matrix(frame))
        # Small or identical datasets cannot support three distinct clusters.
        k = min(self.n_clusters, len(np.unique(matrix, axis=0)))
        self.kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=15)
        labels = self.kmeans.fit_predict(matrix)
        ordering_features = (
            ["context_entropy", "n_unique_full_contexts", "rapid_context_switches"]
            if self.sharing else ["n_unique_users"]
        )
        order = frame[ordering_features].groupby(labels).mean().sum(axis=1).sort_values(kind="stable").index
        self.cluster_order = {int(label): rank for rank, label in enumerate(order)}
        self.isolation = IsolationForest(
            n_estimators=200 if self.sharing else 150,
            contamination=0.05 if self.sharing else 0.03,
            random_state=self.random_state, n_jobs=-1,
        ).fit(matrix)
        self.anomaly_scaler = MinMaxScaler(clip=True).fit(
            -self.isolation.decision_function(matrix).reshape(-1, 1),
        )
        self.signal_scaler = MinMaxScaler(clip=True).fit(self._signals(frame))
        self.pca = None
        if np.any(np.var(matrix, axis=0) > 0):
            self.pca = PCA(n_components=min(4, *matrix.shape), random_state=self.random_state).fit(matrix)
        projected = self._project(matrix)
        self.core_neighbors = None
        if self.sharing:
            dbscan = DBSCAN(eps=0.85, min_samples=20, algorithm="kd_tree", n_jobs=-1).fit(projected)
            # DBSCAN has no predict method. A new point is an inlier only when
            # it lies within eps of a TRAINING core point; no batch refitting.
            if len(dbscan.core_sample_indices_):
                self.core_neighbors = NearestNeighbors(n_neighbors=1).fit(dbscan.components_)
        self.metrics = {"entities": len(frame), "n_clusters": k, "silhouette": None}
        if 1 < len(np.unique(labels)) < len(labels):
            rng = np.random.RandomState(self.random_state)
            sample = rng.choice(len(labels), min(2000, len(labels)), replace=False)
            if 1 < len(np.unique(labels[sample])) < len(sample):
                self.metrics["silhouette"] = float(silhouette_score(matrix[sample], labels[sample]))
        return self

    def _project(self, matrix: np.ndarray) -> np.ndarray:
        return self.pca.transform(matrix) if self.pca is not None else matrix[:, :1]

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        score_column = "sharing_risk_score" if self.sharing else "multi_account_risk_score"
        if frame.empty:
            for name in ["kmeans_cluster", "iso_pred", "iso_anomaly_score", "pca_1", "pca_2", score_column]:
                result[name] = pd.Series(index=frame.index, dtype=float)
            if self.sharing:
                result["dbscan_outlier"] = pd.Series(index=frame.index, dtype=int)
            return result
        matrix = self.scaler.transform(self._matrix(frame))
        result["kmeans_cluster"] = [self.cluster_order[int(label)] for label in self.kmeans.predict(matrix)]
        result["iso_pred"] = self.isolation.predict(matrix)
        anomaly = self.anomaly_scaler.transform(-self.isolation.decision_function(matrix).reshape(-1, 1)).ravel()
        result["iso_anomaly_score"] = anomaly
        signals = self.signal_scaler.transform(self._signals(frame))
        projected = self._project(matrix)
        result["pca_1"] = projected[:, 0]
        result["pca_2"] = projected[:, 1] if projected.shape[1] > 1 else 0.0
        if self.sharing:
            outlier = np.ones(len(frame), dtype=int)
            if self.core_neighbors is not None:
                distances = self.core_neighbors.kneighbors(projected, return_distance=True)[0].ravel()
                outlier = (distances > 0.85 + 1e-12).astype(int)
            result["dbscan_outlier"] = outlier
            cluster = result["kmeans_cluster"].to_numpy() / max(1, self.kmeans.n_clusters - 1)
            score = 0.45 * anomaly + 0.20 * cluster + 0.15 * outlier + 0.10 * signals.sum(axis=1)
        else:
            score = 0.45 * anomaly + 0.35 * signals[:, 0] + 0.20 * signals[:, 1]
        result[score_column] = np.clip(100 * score, 0, 100)
        return result


class AccountSharingDetector(BaseEstimator):
    """Fit once on a historical window, score complete windows without refitting.

    Scores are relative anomaly indicators, not calibrated probabilities of abuse.
    Login logs lack session end times and unique physical device identifiers.
    """

    def __init__(self, random_state: int = 42, n_clusters: int = 3):
        if not isinstance(n_clusters, int) or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer")
        self.random_state = random_state
        self.n_clusters = n_clusters

    def fit(self, events: pd.DataFrame) -> "AccountSharingDetector":
        accounts, contexts = build_features(events)
        # Construct locally so a failed retraining leaves an existing model usable.
        sharing = _ViewModel(sharing=True, random_state=self.random_state, n_clusters=self.n_clusters).fit(accounts)
        multi = _ViewModel(sharing=False, random_state=self.random_state, n_clusters=self.n_clusters).fit(contexts)
        scores = sharing.score(accounts)["sharing_risk_score"]
        self.medium_threshold_, self.high_threshold_ = map(float, scores.quantile([0.85, 0.95]))
        self.sharing_ = sharing
        self.multi_ = multi
        self.metrics_ = {"account_sharing": sharing.metrics, "multi_accounting": multi.metrics}
        return self

    def predict(self, events: pd.DataFrame) -> DetectionResult:
        check_is_fitted(self, ["sharing_", "multi_"])
        accounts, contexts = build_features(events)
        accounts = self.sharing_.score(accounts)
        contexts = self.multi_.score(contexts)
        diverse = accounts["n_unique_full_contexts"].ge(2)
        high = (
            accounts["sharing_risk_score"].ge(self.high_threshold_) & diverse
            & (accounts["n_unique_devices"].ge(2) | accounts["n_unique_asns"].ge(2))
        )
        medium = accounts["sharing_risk_score"].ge(self.medium_threshold_) & diverse
        accounts["risk_tier"] = np.select([high, medium], ["high", "medium"], default="low")
        accounts["recommended_action"] = accounts["risk_tier"].map({
            "low": "allow", "medium": "step_up_mfa", "high": "review_sharing_or_extra_seat",
        })
        accounts["reasons"] = accounts.apply(_explain_account, axis=1) if len(accounts) else pd.Series(dtype=str)
        contexts["multi_account_suspect"] = contexts["n_unique_users"].ge(2) & contexts["multi_account_risk_score"].ge(55)
        contexts["recommended_action"] = np.where(contexts["multi_account_suspect"], "review_multi_accounting", "allow")
        return DetectionResult(accounts, contexts)

    def fit_predict(self, events: pd.DataFrame) -> DetectionResult:
        return self.fit(events).predict(events)

    def save(self, path: str | Path) -> None:
        check_is_fitted(self, ["sharing_", "multi_"])
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "AccountSharingDetector":
        """Load a trusted artifact only: joblib/pickle can execute arbitrary code."""
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise ValueError("Artifact does not contain an AccountSharingDetector")
        check_is_fitted(model, ["sharing_", "multi_"])
        return model


def _explain_account(row: pd.Series) -> str:
    reasons = []
    for feature, label in [
        ("n_unique_devices", "device signatures"), ("n_unique_asns", "ASNs"),
        ("n_unique_countries", "countries"),
    ]:
        if row[feature] >= 2:
            reasons.append(f"{int(row[feature])} {label}")
    if row["rapid_context_switches"]:
        reasons.append(f"{int(row['rapid_context_switches'])} context switches within 60 min")
    return "; ".join(reasons) or "Consistent device and network profile"
