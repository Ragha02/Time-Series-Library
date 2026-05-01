from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass(slots=True)
class WindowedData:
    train_windows: np.ndarray
    val_windows: np.ndarray
    test_windows: np.ndarray
    train_labels: np.ndarray
    val_labels: np.ndarray
    test_labels: np.ndarray
    scaler: StandardScaler
    n_features: int
    train_point_count: int
    test_point_labels: np.ndarray


def make_windows(values: np.ndarray, labels: np.ndarray, window_size: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    if len(values) < window_size:
        raise ValueError(f"Sequence length {len(values)} is shorter than window size {window_size}.")

    windows = []
    window_labels = []
    for start in range(0, len(values) - window_size + 1, stride):
        end = start + window_size
        windows.append(values[start:end])
        window_labels.append(int(labels[start:end].max()))
    return np.asarray(windows, dtype=np.float32), np.asarray(window_labels, dtype=np.int64)


def prepare_windowed_data(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    train_labels: pd.Series,
    test_labels: pd.Series,
    window_size: int,
    stride: int,
    validation_fraction: float,
) -> WindowedData:
    n_train = len(train_frame)
    split_idx = max(int(n_train * (1.0 - validation_fraction)), window_size + 1)
    split_idx = min(split_idx, n_train - window_size)

    fit_frame = train_frame.iloc[:split_idx]
    val_frame = train_frame.iloc[split_idx:]
    fit_labels = train_labels.iloc[:split_idx]
    val_labels = train_labels.iloc[split_idx:]

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(fit_frame)
    val_scaled = scaler.transform(val_frame)
    test_scaled = scaler.transform(test_frame)

    train_windows, train_window_labels = make_windows(train_scaled, fit_labels.to_numpy(), window_size, stride)
    val_windows, val_window_labels = make_windows(val_scaled, val_labels.to_numpy(), window_size, stride)
    test_windows, test_window_labels = make_windows(test_scaled, test_labels.to_numpy(), window_size, stride)

    return WindowedData(
        train_windows=train_windows,
        val_windows=val_windows,
        test_windows=test_windows,
        train_labels=train_window_labels,
        val_labels=val_window_labels,
        test_labels=test_window_labels,
        scaler=scaler,
        n_features=train_frame.shape[1],
        train_point_count=len(fit_frame),
        test_point_labels=test_labels.to_numpy(dtype=np.int64),
    )


def window_scores_to_point_scores(
    window_scores: np.ndarray,
    total_points: int,
    window_size: int,
    stride: int,
) -> np.ndarray:
    point_scores = np.zeros(total_points, dtype=np.float32)
    point_counts = np.zeros(total_points, dtype=np.float32)

    for index, score in enumerate(window_scores):
        start = index * stride
        end = min(start + window_size, total_points)
        point_scores[start:end] += score
        point_counts[start:end] += 1.0

    point_counts = np.clip(point_counts, 1.0, None)
    return point_scores / point_counts
