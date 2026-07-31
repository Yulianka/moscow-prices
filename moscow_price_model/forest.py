from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RandomForestConfig:
    n_estimators: int = 300
    max_depth: int | None = 22
    min_samples_split: int = 4
    min_samples_leaf: int = 2
    max_features: float | str | None = 0.8
    random_state: int = 42
    n_jobs: int = -1
    oob_score: bool = True


def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    config: RandomForestConfig | None = None,
):
    try:
        from sklearn.ensemble import RandomForestRegressor
    except Exception as exc:  # pragma: no cover - depends on the runtime environment.
        raise RuntimeError("scikit-learn is required for the random forest model") from exc

    cfg = config or RandomForestConfig()
    model = RandomForestRegressor(n_estimators=cfg.n_estimators, max_depth=cfg.max_depth, min_samples_split=cfg.min_samples_split, min_samples_leaf=cfg.min_samples_leaf,
        max_features=cfg.max_features,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
        oob_score=cfg.oob_score,
    )
    model.fit(x_train, y_train)
    return model
