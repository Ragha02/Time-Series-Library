from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


def flatten_windows(windows: np.ndarray) -> np.ndarray:
    return windows.reshape(windows.shape[0], -1)


def fit_isolation_forest(train_windows: np.ndarray, random_state: int) -> IsolationForest:
    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(flatten_windows(train_windows))
    return model


def isolation_forest_scores(model: IsolationForest, windows: np.ndarray) -> np.ndarray:
    # Higher scores should mean "more anomalous".
    return -model.score_samples(flatten_windows(windows))
