from __future__ import annotations

import argparse
from pathlib import Path
import random

import numpy as np
import torch

from .baselines import fit_isolation_forest, isolation_forest_scores
from .datasets import load_hf_timeseries_dataset
from .evaluation import (
    choose_best_f1_threshold,
    choose_quantile_threshold,
    compute_metrics,
    save_metrics,
    save_score_plot,
    save_training_curve,
)
from .models import LSTMAutoencoder, reconstruction_errors, train_autoencoder
from .preprocessing import prepare_windowed_data, window_scores_to_point_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark time-series anomaly detectors.")
    parser.add_argument("--dataset", default="SWaT", help="HF config name from thuml/Time-Series-Library.")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for metrics and plots.")
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--threshold-quantile", type=float, default=0.995)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir) / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_hf_timeseries_dataset(config_name=args.dataset)
    windowed = prepare_windowed_data(
        bundle.train_frame,
        bundle.test_frame,
        bundle.train_labels,
        bundle.test_labels,
        window_size=args.window_size,
        stride=args.stride,
        validation_fraction=args.validation_fraction,
    )

    autoencoder = LSTMAutoencoder(
        n_features=windowed.n_features,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
    )

    history = train_autoencoder(
        autoencoder,
        windowed.train_windows,
        windowed.val_windows,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
    )

    train_recon_scores = reconstruction_errors(
        autoencoder,
        windowed.train_windows,
        batch_size=args.batch_size,
        device=args.device,
    )
    train_recon_point_scores = window_scores_to_point_scores(
        train_recon_scores,
        total_points=windowed.train_point_count,
        window_size=args.window_size,
        stride=args.stride,
    )
    test_recon_window_scores = reconstruction_errors(
        autoencoder,
        windowed.test_windows,
        batch_size=args.batch_size,
        device=args.device,
    )
    test_recon_scores = window_scores_to_point_scores(
        test_recon_window_scores,
        total_points=len(bundle.test_frame),
        window_size=args.window_size,
        stride=args.stride,
    )

    forest = fit_isolation_forest(windowed.train_windows, random_state=args.seed)
    train_forest_scores = isolation_forest_scores(forest, windowed.train_windows)
    train_forest_point_scores = window_scores_to_point_scores(
        train_forest_scores,
        total_points=windowed.train_point_count,
        window_size=args.window_size,
        stride=args.stride,
    )
    test_forest_window_scores = isolation_forest_scores(forest, windowed.test_windows)
    test_forest_scores = window_scores_to_point_scores(
        test_forest_window_scores,
        total_points=len(bundle.test_frame),
        window_size=args.window_size,
        stride=args.stride,
    )

    recon_threshold = choose_quantile_threshold(train_recon_point_scores, args.threshold_quantile)
    forest_threshold = choose_quantile_threshold(train_forest_point_scores, args.threshold_quantile)

    metrics = {
        "lstm_autoencoder_quantile": compute_metrics(
            test_recon_scores,
            windowed.test_point_labels,
            recon_threshold,
        ),
        "lstm_autoencoder_best_f1_diagnostic": compute_metrics(
            test_recon_scores,
            windowed.test_point_labels,
            choose_best_f1_threshold(test_recon_scores, windowed.test_point_labels),
        ),
        "isolation_forest_quantile": compute_metrics(
            test_forest_scores,
            windowed.test_point_labels,
            forest_threshold,
        ),
        "isolation_forest_best_f1_diagnostic": compute_metrics(
            test_forest_scores,
            windowed.test_point_labels,
            choose_best_f1_threshold(test_forest_scores, windowed.test_point_labels),
        ),
    }

    save_metrics(output_dir / "metrics.json", metrics)
    save_training_curve(output_dir / "training_curve.png", history["train_loss"], history["val_loss"])
    save_score_plot(
        output_dir / "lstm_scores.png",
        test_recon_scores,
        windowed.test_point_labels,
        recon_threshold,
        title=f"{args.dataset} LSTM autoencoder scores",
    )
    save_score_plot(
        output_dir / "isolation_forest_scores.png",
        test_forest_scores,
        windowed.test_point_labels,
        forest_threshold,
        title=f"{args.dataset} Isolation Forest scores",
    )

    print(f"Saved benchmark artifacts to {output_dir}")
    for name, result in metrics.items():
        print(
            f"{name}: "
            f"precision={result.precision:.4f} "
            f"recall={result.recall:.4f} "
            f"f1={result.f1:.4f} "
            f"pr_auc={result.pr_auc:.4f} "
            f"roc_auc={result.roc_auc if result.roc_auc is not None else 'n/a'}"
        )


if __name__ == "__main__":
    main()
