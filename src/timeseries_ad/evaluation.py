from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(slots=True)
class BenchmarkMetrics:
    threshold: float
    precision: float
    recall: float
    f1: float
    pr_auc: float
    roc_auc: float | None


def choose_quantile_threshold(train_scores: np.ndarray, quantile: float) -> float:
    return float(np.quantile(train_scores, quantile))


def choose_best_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(labels, scores)
    if len(thresholds) == 0:
        return float(scores.mean())

    f1_values = (2 * precisions[:-1] * recalls[:-1]) / np.clip(precisions[:-1] + recalls[:-1], 1e-12, None)
    return float(thresholds[int(np.nanargmax(f1_values))])


def compute_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> BenchmarkMetrics:
    predictions = (scores >= threshold).astype(int)
    unique_labels = np.unique(labels)
    roc_auc = None
    if len(unique_labels) > 1:
        roc_auc = float(roc_auc_score(labels, scores))

    return BenchmarkMetrics(
        threshold=float(threshold),
        precision=float(precision_score(labels, predictions, zero_division=0)),
        recall=float(recall_score(labels, predictions, zero_division=0)),
        f1=float(f1_score(labels, predictions, zero_division=0)),
        pr_auc=float(average_precision_score(labels, scores)),
        roc_auc=roc_auc,
    )


def save_metrics(path: Path, metrics: dict[str, BenchmarkMetrics]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: asdict(value) for name, value in metrics.items()}
    path.write_text(json.dumps(payload, indent=2))


def save_training_curve(path: Path, train_loss: list[float], val_loss: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(train_loss, label="train")
    plt.plot(val_loss, label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("LSTM autoencoder training curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def save_score_plot(
    path: Path,
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 4))
    plt.plot(scores, label="anomaly score", linewidth=1)
    plt.plot(labels * scores.max(initial=1.0), label="ground truth", alpha=0.5)
    plt.axhline(threshold, color="red", linestyle="--", label="threshold")
    plt.title(title)
    plt.xlabel("Timestep")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
