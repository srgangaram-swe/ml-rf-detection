from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestClassifier


def make_model(cfg: dict) -> RandomForestClassifier:
    rf_cfg = cfg["random_forest"]
    model = RandomForestClassifier(
        n_estimators=int(rf_cfg["n_estimators"]),
        max_depth=rf_cfg["max_depth"],
        min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
        class_weight=rf_cfg["class_weight"],
        n_jobs=int(rf_cfg["n_jobs"]),
        random_state=0,
    )
    return model


def fit_model(model: RandomForestClassifier, X: np.ndarray, y: np.ndarray) -> RandomForestClassifier:
    model.fit(X, y)
    return model


def score_model(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    # probability of class 1
    proba = model.predict_proba(X)[:, 1]
    return proba
