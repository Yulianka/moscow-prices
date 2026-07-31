from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


NUMERIC_COLUMNS = (
    "price",
    "min_to_metro",
    "total_area",
    "living_area",
    "floor",
    "number_of_floors",
    "construction_year",
    "is_new",
    "is_apartments",
    "ceiling_height",
    "number_of_rooms",
)


REQUIRED_COLUMNS = (
    "price",
    "min_to_metro",
    "region_of_moscow",
    "total_area",
    "floor",
    "number_of_floors",
    "is_new",
    "is_apartments",
    "number_of_rooms",
)


@dataclass(frozen=True)
class PreparedData:
    rows: list[dict[str, Any]]
    source_path: str
    raw_count: int
    basic_valid_count: int
    final_count: int
    imputation_values: dict[str, float]
    outlier_bounds: dict[str, tuple[float, float]]
    regions: list[str]


def parse_float(value: str | None) -> float:
    if value is None:
        return float("nan")
    text = value.strip().replace(",", ".")
    if not text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def is_finite(value: float) -> bool:
    return math.isfinite(value)


def median(values: list[float]) -> float:
    clean = [v for v in values if is_finite(v)]
    if not clean:
        return 0.0
    return float(np.median(np.asarray(clean, dtype=float)))


def quantile_bounds(values: list[float], low: float, high: float) -> tuple[float, float]:
    clean = np.asarray([v for v in values if is_finite(v)], dtype=float)
    if clean.size == 0:
        return 0.0, 0.0
    return float(np.quantile(clean, low)), float(np.quantile(clean, high))


def load_moscow_flats(
    path: str | Path,
    *,
    current_year: int = 2026,
    outlier_low: float = 0.01,
    outlier_high: float = 0.99,
) -> PreparedData:
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"Dataset not found: {source_path}")

    with source_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        raw_rows = list(reader)

    missing = [column for column in REQUIRED_COLUMNS if column not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"Dataset does not contain required columns: {missing}")

    parsed_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        region = (row.get("region_of_moscow") or "").strip()
        values = {name: parse_float(row.get(name)) for name in NUMERIC_COLUMNS}

        if not region:
            continue
        if any(not is_finite(values[name]) for name in REQUIRED_COLUMNS if name != "region_of_moscow"):
            continue
        if values["price"] <= 0 or values["total_area"] <= 0:
            continue
        if values["min_to_metro"] < 0:
            continue
        if values["floor"] <= 0 or values["number_of_floors"] <= 0:
            continue
        if values["floor"] > values["number_of_floors"] + 1:
            continue
        if values["number_of_rooms"] < 0:
            continue

        item: dict[str, Any] = dict(values)
        item["region_of_moscow"] = region
        item["link"] = row.get("link", "")
        parsed_rows.append(item)

    living_ratios = [
        row["living_area"] / row["total_area"]
        for row in parsed_rows
        if is_finite(row["living_area"])
        and row["living_area"] > 0
        and row["living_area"] <= row["total_area"] * 1.05
    ]
    living_ratio = float(np.median(np.asarray(living_ratios, dtype=float))) if living_ratios else 0.55

    imputation_values = {
        "living_area_ratio": living_ratio,
        "construction_year": median([row["construction_year"] for row in parsed_rows]),
        "ceiling_height": median([row["ceiling_height"] for row in parsed_rows]),
    }

    enriched: list[dict[str, Any]] = []
    for row in parsed_rows:
        item = dict(row)
        if not is_finite(item["living_area"]) or item["living_area"] <= 0:
            item["living_area"] = item["total_area"] * living_ratio
        if item["living_area"] > item["total_area"] * 1.05:
            item["living_area"] = item["total_area"] * living_ratio

        if not is_finite(item["construction_year"]):
            item["construction_year"] = imputation_values["construction_year"]
        if not is_finite(item["ceiling_height"]) or item["ceiling_height"] <= 0:
            item["ceiling_height"] = imputation_values["ceiling_height"]

        item["construction_year"] = min(max(item["construction_year"], 1800.0), float(current_year))
        item["building_age"] = max(0.0, float(current_year) - item["construction_year"])
        item["floor_ratio"] = item["floor"] / max(item["number_of_floors"], 1.0)
        item["area_per_room"] = item["total_area"] / max(item["number_of_rooms"], 1.0)
        item["inv_min_to_metro"] = 1.0 / (item["min_to_metro"] + 1.0)
        item["min_to_metro_squared"] = item["min_to_metro"] ** 2
        enriched.append(item)

    bounds_columns = ("price", "total_area", "living_area", "min_to_metro", "ceiling_height")
    outlier_bounds = {
        column: quantile_bounds([row[column] for row in enriched], outlier_low, outlier_high)
        for column in bounds_columns
    }

    final_rows = []
    for row in enriched:
        if row["ceiling_height"] < 2.0 or row["ceiling_height"] > 8.0:
            continue
        if row["number_of_floors"] > 95:
            continue
        keep = True
        for column, (low, high) in outlier_bounds.items():
            if row[column] < low or row[column] > high:
                keep = False
                break
        if keep:
            final_rows.append(row)

    regions = sorted({row["region_of_moscow"] for row in final_rows})
    return PreparedData(
        rows=final_rows,
        source_path=str(source_path),
        raw_count=len(raw_rows),
        basic_valid_count=len(parsed_rows),
        final_count=len(final_rows),
        imputation_values=imputation_values,
        outlier_bounds=outlier_bounds,
        regions=regions,
    )

