from __future__ import annotations

from dataclasses import dataclass

import numpy as np


CONTINUOUS_FEATURES = (
    "min_to_metro",
    "inv_min_to_metro",
    "min_to_metro_squared",
    "total_area",
    "living_area",
    "area_per_room",
    "number_of_rooms",
    "floor",
    "number_of_floors",
    "floor_ratio",
    "construction_year",
    "building_age",
    "ceiling_height",
)


BINARY_FEATURES = (
    "is_new",
    "is_apartments",
)


@dataclass(frozen=True)
class FeatureMatrix:
    x: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    continuous_indices: list[int]
    regions: list[str]


class FeatureScaler:
    def __init__(self, columns: list[int]):
        self.columns = list(columns)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "FeatureScaler":
        if not self.columns:
            self.mean_ = np.array([], dtype=float)
            self.std_ = np.array([], dtype=float)
            return self
        selected = x[:, self.columns]
        self.mean_ = selected.mean(axis=0)
        self.std_ = selected.std(axis=0)
        self.std_[self.std_ == 0.0] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("FeatureScaler must be fitted before transform")
        result = x.astype(float, copy=True)
        if self.columns:
            result[:, self.columns] = (result[:, self.columns] - self.mean_) / self.std_
        return result

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


class TargetScaler:
    def __init__(self) -> None:
        self.mean_: float = 0.0
        self.std_: float = 1.0

    def fit(self, y: np.ndarray) -> "TargetScaler":
        self.mean_ = float(y.mean())
        self.std_ = float(y.std())
        if self.std_ == 0.0:
            self.std_ = 1.0
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return (y - self.mean_) / self.std_

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        return y * self.std_ + self.mean_

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        return self.fit(y).transform(y)


def build_feature_matrix(rows: list[dict], regions: list[str] | None = None) -> FeatureMatrix:
    region_values = regions or sorted({row["region_of_moscow"] for row in rows})
    feature_names = list(CONTINUOUS_FEATURES) + list(BINARY_FEATURES)
    feature_names += [f"region_{region}" for region in region_values]

    continuous_indices = list(range(len(CONTINUOUS_FEATURES)))
    region_to_index = {region: index for index, region in enumerate(region_values)}
    x_rows = []
    y_values = []

    for row in rows:
        features = [float(row[name]) for name in CONTINUOUS_FEATURES]
        features += [float(row[name]) for name in BINARY_FEATURES]
        one_hot = [0.0] * len(region_values)
        one_hot[region_to_index[row["region_of_moscow"]]] = 1.0
        features += one_hot
        x_rows.append(features)
        y_values.append(float(row["price"]))

    return FeatureMatrix(
        x=np.asarray(x_rows, dtype=float),
        y=np.asarray(y_values, dtype=float),
        feature_names=feature_names,
        continuous_indices=continuous_indices,
        regions=list(region_values),
    )

