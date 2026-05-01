from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from huggingface_hub import hf_hub_url


LABEL_CANDIDATES = (
    "label",
    "labels",
    "attack",
    "is_anomaly",
    "anomaly",
    "normal_attack",
    "Normal/Attack",
)

DATASET_FILES = {
    "SWaT": {
        "train": "SWaT/swat_train2.csv",
        "test": "SWaT/swat2.csv",
    },
    "PSM": {
        "train": "PSM/train.csv",
        "test": "PSM/test.csv",
        "test_label": "PSM/test_label.csv",
    },
    "SMD": {
        "train": "SMD/SMD_train.npy",
        "test": "SMD/SMD_test.npy",
        "test_label": "SMD/SMD_test_label.npy",
    },
    "MSL": {
        "train": "MSL/MSL_train.npy",
        "test": "MSL/MSL_test.npy",
        "test_label": "MSL/MSL_test_label.npy",
    },
    "SMAP": {
        "train": "SMAP/SMAP_train.npy",
        "test": "SMAP/SMAP_test.npy",
        "test_label": "SMAP/SMAP_test_label.npy",
    },
}
DATA_DIR = Path("data/raw")


@dataclass(slots=True)
class DatasetBundle:
    name: str
    train_frame: pd.DataFrame
    test_frame: pd.DataFrame
    train_labels: pd.Series
    test_labels: pd.Series


def _infer_label_column(frame: pd.DataFrame) -> str | None:
    for column in LABEL_CANDIDATES:
        if column in frame.columns:
            return column
    return None


def _coerce_labels(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(int).clip(lower=0, upper=1)

    normalized = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .replace(
            {
                "normal": 0,
                "normal.": 0,
                "benign": 0,
                "false": 0,
                "attack": 1,
                "anomaly": 1,
                "true": 1,
            }
        )
    )
    return normalized.astype(int)


def _finalize_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    frame = frame.copy()
    label_column = _infer_label_column(frame)
    if label_column is None:
        labels = pd.Series(0, index=frame.index, name="label", dtype=int)
    else:
        labels = _coerce_labels(frame.pop(label_column)).rename("label")

    numeric_frame = frame.select_dtypes(include=["number"]).copy()
    numeric_frame = numeric_frame.ffill().bfill().fillna(0.0)

    if numeric_frame.empty:
        raise ValueError("Dataset did not contain numeric feature columns after preprocessing.")

    return numeric_frame, labels


def _download_path(repo_id: str, filename: str) -> str:
    destination = DATA_DIR / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return str(destination)

    url = hf_hub_url(repo_id=repo_id, repo_type="dataset", filename=filename)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    return str(destination)


def _load_csv_frame(repo_id: str, filename: str) -> pd.DataFrame:
    return pd.read_csv(_download_path(repo_id, filename))


def _load_npy_frame(repo_id: str, filename: str) -> pd.DataFrame:
    array = np.load(_download_path(repo_id, filename), allow_pickle=True)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D array for {filename}, got shape {array.shape}.")
    columns = [f"feature_{index}" for index in range(array.shape[1])]
    return pd.DataFrame(array, columns=columns)


def _load_labels(repo_id: str, filename: str) -> pd.Series:
    if filename.endswith(".csv"):
        frame = _load_csv_frame(repo_id, filename)
        label_column = _infer_label_column(frame)
        if label_column is None:
            numeric_columns = [column for column in frame.columns if pd.api.types.is_numeric_dtype(frame[column])]
            if not numeric_columns:
                raise ValueError(f"Could not infer a label column in {filename}.")
            label_column = numeric_columns[-1]
        return _coerce_labels(frame[label_column]).reset_index(drop=True)

    array = np.load(_download_path(repo_id, filename), allow_pickle=True)
    return pd.Series(np.asarray(array).reshape(-1), name="label").astype(int)


def load_hf_timeseries_dataset(
    config_name: str = "SWaT",
    repo_id: str = "thuml/Time-Series-Library",
) -> DatasetBundle:
    normalized_name = config_name.strip()
    if normalized_name not in DATASET_FILES:
        supported = ", ".join(sorted(DATASET_FILES))
        raise ValueError(f"Unsupported dataset '{config_name}'. Supported values: {supported}.")

    paths = DATASET_FILES[normalized_name]
    if paths["train"].endswith(".csv"):
        train_frame_raw = _load_csv_frame(repo_id, paths["train"])
        test_frame_raw = _load_csv_frame(repo_id, paths["test"])
    else:
        train_frame_raw = _load_npy_frame(repo_id, paths["train"])
        test_frame_raw = _load_npy_frame(repo_id, paths["test"])

    train_frame, train_labels = _finalize_frame(train_frame_raw)
    test_frame, test_labels = _finalize_frame(test_frame_raw)

    if "test_label" in paths:
        test_labels = _load_labels(repo_id, paths["test_label"])

    if len(test_frame) != len(test_labels):
        raise ValueError(
            f"Feature rows and labels do not align for '{normalized_name}': "
            f"{len(test_frame)} rows vs {len(test_labels)} labels."
        )

    return DatasetBundle(
        name=normalized_name,
        train_frame=train_frame,
        test_frame=test_frame,
        train_labels=train_labels,
        test_labels=test_labels,
    )
