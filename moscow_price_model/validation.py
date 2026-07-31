from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .features import FeatureScaler, TargetScaler
from .metrics import rmse
from .ridge import RidgeRegressionGD


@dataclass(frozen=True)
class CVResult:
    learning_rate: float
    alpha: float
    mean_rmse: float
    fold_rmse: list[float]


def train_test_split_indices(
    n_samples: int,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    n_test = int(round(n_samples * test_size))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    return train_idx, test_idx


def kfold_indices(
    indices: np.ndarray,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(random_state)
    shuffled = np.array(indices, copy=True)
    rng.shuffle(shuffled)
    folds = np.array_split(shuffled, n_splits)
    result = []
    for i in range(n_splits):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(n_splits) if j != i])
        result.append((train_idx, val_idx))
    return result


def cross_validate(
    x: np.ndarray,
    y: np.ndarray,
    *,
    train_indices: np.ndarray,
    continuous_indices: list[int],
    learning_rates: list[float],
    alphas: list[float],
    folds: int = 4,
    epochs: int = 1200,
    random_state: int = 42,
) -> tuple[dict[str, float], list[CVResult]]:
    results: list[CVResult] = []
    split_indices = kfold_indices(train_indices, n_splits=folds, random_state=random_state)

    for learning_rate, alpha in product(learning_rates, alphas):
        fold_scores: list[float] = []
        for fold_train_idx, fold_val_idx in split_indices:
            feature_scaler = FeatureScaler(continuous_indices)
            target_scaler = TargetScaler()

            x_train = feature_scaler.fit_transform(x[fold_train_idx])
            x_val = feature_scaler.transform(x[fold_val_idx])
            y_train = target_scaler.fit_transform(y[fold_train_idx])

            model = RidgeRegressionGD(
                learning_rate=learning_rate,
                alpha=alpha,
                epochs=epochs,
                record_every=max(epochs // 8, 1),
            )
            model.fit(x_train, y_train)
            y_val_pred = target_scaler.inverse_transform(model.predict(x_val))
            fold_scores.append(rmse(y[fold_val_idx], y_val_pred))

        results.append(
            CVResult(
                learning_rate=learning_rate,
                alpha=alpha,
                mean_rmse=float(np.mean(fold_scores)),
                fold_rmse=fold_scores,
            )
        )

    results.sort(key=lambda item: item.mean_rmse)
    best = {
        "learning_rate": results[0].learning_rate,
        "alpha": results[0].alpha,
        "mean_rmse": results[0].mean_rmse,
    }
    return best, results

