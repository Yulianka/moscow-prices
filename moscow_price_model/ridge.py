from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrainingPoint:
    epoch: int
    train_loss: float
    val_loss: float | None = None


class RidgeRegressionGD:
    """Linear regression with L2 regularization trained by full-batch GD."""

    def __init__(
        self,
        *,
        learning_rate: float,
        alpha: float,
        epochs: int = 2000,
        tolerance: float = 1e-10,
        record_every: int = 50,
    ) -> None:
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.epochs = epochs
        self.tolerance = tolerance
        self.record_every = record_every
        self.weights_: np.ndarray | None = None
        self.history_: list[TrainingPoint] = []

    @staticmethod
    def add_intercept(x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(x.shape[0], dtype=float), x])

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        validation: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> "RidgeRegressionGD":
        x_with_bias = self.add_intercept(x)
        self.weights_ = np.zeros(x_with_bias.shape[1], dtype=float)
        previous_loss = float("inf")
        self.history_ = []

        if validation is not None:
            x_val, y_val = validation
            x_val_with_bias = self.add_intercept(x_val)
        else:
            x_val_with_bias = None
            y_val = None

        n_samples = x_with_bias.shape[0]
        for epoch in range(1, self.epochs + 1):
            predictions = x_with_bias @ self.weights_
            errors = predictions - y
            gradient = (2.0 / n_samples) * (x_with_bias.T @ errors)
            gradient[1:] += 2.0 * self.alpha * self.weights_[1:]
            self.weights_ -= self.learning_rate * gradient

            if not np.all(np.isfinite(self.weights_)):
                raise FloatingPointError("Gradient descent diverged")

            should_record = epoch == 1 or epoch % self.record_every == 0 or epoch == self.epochs
            if should_record:
                train_loss = self.loss(x_with_bias, y)
                val_loss = None
                if x_val_with_bias is not None and y_val is not None:
                    val_loss = self.loss(x_val_with_bias, y_val)
                self.history_.append(TrainingPoint(epoch, train_loss, val_loss))

                if abs(previous_loss - train_loss) < self.tolerance:
                    break
                previous_loss = train_loss

        return self

    def loss(self, x_with_bias: np.ndarray, y: np.ndarray) -> float:
        if self.weights_ is None:
            raise RuntimeError("Model must be fitted before loss calculation")
        errors = x_with_bias @ self.weights_ - y
        penalty = self.alpha * float(np.sum(self.weights_[1:] ** 2))
        return float(np.mean(errors**2) + penalty)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Model must be fitted before prediction")
        return self.add_intercept(x) @ self.weights_

