from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont


CANVAS = (1100, 700)
MARGIN = 80
BG = (255, 255, 255)
INK = (35, 39, 47)
MUTED = (107, 114, 128)
GRID = (226, 232, 240)
BLUE = (37, 99, 235)
RED = (220, 38, 38)
GREEN = (22, 163, 74)
ORANGE = (234, 88, 12)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_title(draw: ImageDraw.ImageDraw, title: str, subtitle: str | None = None) -> None:
    font_title = load_font(28)
    font_subtitle = load_font(18)
    draw.text((MARGIN, 28), title, fill=INK, font=font_title)
    if subtitle:
        draw.text((MARGIN, 64), subtitle, fill=MUTED, font=font_subtitle)


def clean_bounds(values: Iterable[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return 0.0, 1.0
    low = float(np.min(arr))
    high = float(np.max(arr))
    if low == high:
        return low - 1.0, high + 1.0
    padding = (high - low) * 0.06
    return low - padding, high + padding


def scale(value: float, source: tuple[float, float], target: tuple[float, float]) -> float:
    s0, s1 = source
    t0, t1 = target
    if s1 == s0:
        return (t0 + t1) / 2
    return t0 + (value - s0) * (t1 - t0) / (s1 - s0)


def draw_axes(
    draw: ImageDraw.ImageDraw,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    *,
    x_label: str,
    y_label: str,
) -> tuple[tuple[int, int], tuple[int, int]]:
    left, top = MARGIN, 145
    right, bottom = CANVAS[0] - 55, CANVAS[1] - 85
    font = load_font(16)
    small = load_font(13)

    for i in range(6):
        tx = left + (right - left) * i / 5
        ty = bottom - (bottom - top) * i / 5
        draw.line((tx, top, tx, bottom), fill=GRID)
        draw.line((left, ty, right, ty), fill=GRID)
        x_value = x_bounds[0] + (x_bounds[1] - x_bounds[0]) * i / 5
        y_value = y_bounds[0] + (y_bounds[1] - y_bounds[0]) * i / 5
        draw.text((tx - 22, bottom + 12), f"{x_value:.0f}", fill=MUTED, font=small)
        draw.text((10, ty - 8), f"{y_value:.1f}", fill=MUTED, font=small)

    draw.line((left, bottom, right, bottom), fill=INK, width=2)
    draw.line((left, top, left, bottom), fill=INK, width=2)
    draw.text(((left + right) / 2 - 70, CANVAS[1] - 42), x_label, fill=INK, font=font)
    draw.text((left, top - 32), y_label, fill=INK, font=font)
    return (left, right), (bottom, top)


def save_price_vs_metro(rows: list[dict], y_pred: np.ndarray, path: str | Path) -> None:
    image = Image.new("RGB", CANVAS, BG)
    draw = ImageDraw.Draw(image)
    draw_title(draw, "Price and metro accessibility", "Test sample: actual points and binned prediction")

    x = np.asarray([row["min_to_metro"] for row in rows], dtype=float)
    y = np.asarray([row["price"] / 1_000_000 for row in rows], dtype=float)
    y_hat = np.asarray(y_pred / 1_000_000, dtype=float)
    x_bounds = (0.0, float(np.max(x)) * 1.06)
    _, y_high = clean_bounds(np.concatenate([y, y_hat]))
    y_bounds = (0.0, y_high)
    x_target, y_target = draw_axes(
        draw,
        x_bounds,
        y_bounds,
        x_label="minutes to metro",
        y_label="price, mln RUB",
    )

    rng = np.random.default_rng(42)
    indices = np.arange(len(x))
    if len(indices) > 1200:
        indices = rng.choice(indices, size=1200, replace=False)

    for i in indices:
        px = scale(float(x[i]), x_bounds, x_target)
        py = scale(float(y[i]), y_bounds, y_target)
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(147, 197, 253))

    bins = np.linspace(float(np.min(x)), float(np.max(x)), 9)
    points = []
    for start, end in zip(bins[:-1], bins[1:]):
        mask = (x >= start) & (x <= end)
        if np.any(mask):
            bx = float((start + end) / 2)
            by = float(np.mean(y_hat[mask]))
            points.append((scale(bx, x_bounds, x_target), scale(by, y_bounds, y_target)))

    if len(points) > 1:
        draw.line(points, fill=BLUE, width=4)
        for px, py in points:
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=BLUE)

    legend_font = load_font(16)
    draw.rectangle((MARGIN, 92, MARGIN + 18, 110), fill=(147, 197, 253))
    draw.text((MARGIN + 26, 90), "actual sale price", fill=INK, font=legend_font)
    draw.line((MARGIN + 210, 101, MARGIN + 260, 101), fill=BLUE, width=4)
    draw.text((MARGIN + 270, 90), "mean prediction by distance bin", fill=INK, font=legend_font)
    image.save(path)


def save_region_prices(rows: list[dict], path: str | Path) -> None:
    image = Image.new("RGB", CANVAS, BG)
    draw = ImageDraw.Draw(image)
    draw_title(draw, "Median apartment price by district", "Cleaned dataset after outlier filtering")

    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(row["region_of_moscow"], []).append(row["price"] / 1_000_000)
    values = sorted((region, float(np.median(prices))) for region, prices in grouped.items())
    max_value = max(price for _, price in values) if values else 1.0

    left, top = MARGIN, 125
    right, bottom = CANVAS[0] - 55, CANVAS[1] - 105
    chart_width = right - left
    bar_gap = 12
    bar_height = max(18, int((bottom - top) / max(len(values), 1)) - bar_gap)
    font = load_font(16)
    small = load_font(14)

    for i in range(6):
        gx = left + chart_width * i / 5
        draw.line((gx, top, gx, bottom), fill=GRID)
        draw.text((gx - 18, bottom + 12), f"{max_value * i / 5:.0f}", fill=MUTED, font=small)
    draw.text((left + chart_width / 2 - 70, CANVAS[1] - 50), "median price, mln RUB", fill=INK, font=font)

    for index, (region, value) in enumerate(values):
        y0 = top + index * (bar_height + bar_gap)
        y1 = y0 + bar_height
        width = chart_width * value / max_value
        draw.text((left, y0 - 1), region, fill=INK, font=font)
        draw.rectangle((left + 78, y0, left + 78 + width * 0.9, y1), fill=GREEN)
        draw.text((left + 86 + width * 0.9, y0 - 1), f"{value:.1f}", fill=INK, font=small)

    image.save(path)


def save_residuals(y_true: np.ndarray, y_pred: np.ndarray, path: str | Path) -> None:
    image = Image.new("RGB", CANVAS, BG)
    draw = ImageDraw.Draw(image)
    draw_title(draw, "Residual analysis", "Predicted price versus residual on the test sample")

    x = y_pred / 1_000_000
    residual = (y_true - y_pred) / 1_000_000
    _, x_high = clean_bounds(x)
    x_bounds = (0.0, x_high)
    y_low, y_high = clean_bounds(residual)
    y_bounds = (min(0.0, y_low), max(0.0, y_high))
    x_target, y_target = draw_axes(
        draw,
        x_bounds,
        y_bounds,
        x_label="predicted price, mln RUB",
        y_label="residual, mln RUB",
    )

    zero_y = scale(0.0, y_bounds, y_target)
    draw.line((x_target[0], zero_y, x_target[1], zero_y), fill=RED, width=3)

    rng = np.random.default_rng(43)
    indices = np.arange(len(x))
    if len(indices) > 1400:
        indices = rng.choice(indices, size=1400, replace=False)
    for i in indices:
        px = scale(float(x[i]), x_bounds, x_target)
        py = scale(float(residual[i]), y_bounds, y_target)
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=ORANGE)

    image.save(path)


def save_model_comparison(metrics_by_model: dict[str, dict[str, float]], path: str | Path) -> None:
    image = Image.new("RGB", CANVAS, BG)
    draw = ImageDraw.Draw(image)
    draw_title(draw, "Model comparison", "Test metrics: lower RMSE/MAE is better, higher R2 is better")

    models = list(metrics_by_model)
    rmse = np.asarray([metrics_by_model[name]["rmse"] / 1_000_000 for name in models], dtype=float)
    mae = np.asarray([metrics_by_model[name]["mae"] / 1_000_000 for name in models], dtype=float)
    r2 = np.asarray([metrics_by_model[name]["r2"] for name in models], dtype=float)

    left, top = MARGIN, 145
    right, bottom = CANVAS[0] - 55, CANVAS[1] - 105
    group_width = (right - left) / max(len(models), 1)
    bar_width = min(86, group_width / 4)
    max_error = max(float(np.max(rmse)), float(np.max(mae)), 1.0)
    font = load_font(16)
    small = load_font(14)

    for i in range(6):
        y = bottom - (bottom - top) * i / 5
        value = max_error * i / 5
        draw.line((left, y, right, y), fill=GRID)
        draw.text((12, y - 8), f"{value:.0f}", fill=MUTED, font=small)
    draw.line((left, bottom, right, bottom), fill=INK, width=2)
    draw.line((left, top, left, bottom), fill=INK, width=2)
    draw.text((left, top - 32), "error, mln RUB", fill=INK, font=font)

    for index, name in enumerate(models):
        center = left + group_width * index + group_width / 2
        rmse_height = (bottom - top) * rmse[index] / max_error
        mae_height = (bottom - top) * mae[index] / max_error
        x0 = center - bar_width - 8
        x1 = center + 8
        draw.rectangle((x0, bottom - rmse_height, x0 + bar_width, bottom), fill=BLUE)
        draw.rectangle((x1, bottom - mae_height, x1 + bar_width, bottom), fill=GREEN)
        draw.text((center - group_width / 2 + 12, bottom + 16), name, fill=INK, font=font)
        draw.text((center - 42, bottom + 42), f"R2={r2[index]:.3f}", fill=MUTED, font=small)

    draw.rectangle((MARGIN, 92, MARGIN + 18, 110), fill=BLUE)
    draw.text((MARGIN + 26, 90), "RMSE", fill=INK, font=font)
    draw.rectangle((MARGIN + 120, 92, MARGIN + 138, 110), fill=GREEN)
    draw.text((MARGIN + 148, 90), "MAE", fill=INK, font=font)
    image.save(path)


def save_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    path: str | Path,
    *,
    limit: int = 12,
) -> None:
    image = Image.new("RGB", CANVAS, BG)
    draw = ImageDraw.Draw(image)
    draw_title(draw, "Random forest feature importance", "Top predictors by impurity-based importance")

    ranked = sorted(
        zip(feature_names, np.asarray(importances, dtype=float), strict=False),
        key=lambda item: item[1],
        reverse=True,
    )[:limit]
    max_value = max((value for _, value in ranked), default=1.0)

    left, top = MARGIN, 125
    right, bottom = CANVAS[0] - 55, CANVAS[1] - 95
    chart_width = right - left
    bar_gap = 10
    bar_height = max(18, int((bottom - top) / max(len(ranked), 1)) - bar_gap)
    font = load_font(16)
    small = load_font(14)

    for i in range(6):
        gx = left + chart_width * i / 5
        draw.line((gx, top, gx, bottom), fill=GRID)
        draw.text((gx - 16, bottom + 12), f"{max_value * i / 5:.2f}", fill=MUTED, font=small)
    draw.text((left + chart_width / 2 - 88, CANVAS[1] - 44), "relative importance", fill=INK, font=font)

    for index, (name, value) in enumerate(ranked):
        y0 = top + index * (bar_height + bar_gap)
        y1 = y0 + bar_height
        width = chart_width * value / max_value if max_value else 0.0
        label = name if len(name) <= 28 else f"{name[:25]}..."
        draw.text((left, y0 - 1), label, fill=INK, font=font)
        draw.rectangle((left + 255, y0, left + 255 + width * 0.72, y1), fill=ORANGE)
        draw.text((left + 263 + width * 0.72, y0 - 1), f"{value:.3f}", fill=INK, font=small)

    image.save(path)


def save_loss_curve(history: list[dict[str, float]], path: str | Path) -> None:
    image = Image.new("RGB", CANVAS, BG)
    draw = ImageDraw.Draw(image)
    draw_title(draw, "Gradient descent convergence", "MSE on the standardized target scale")

    epochs = np.asarray([point["epoch"] for point in history], dtype=float)
    losses = np.asarray([point["train_loss"] for point in history], dtype=float)
    x_bounds = (0.0, float(np.max(epochs)) * 1.03)
    y_bounds = clean_bounds(losses)
    x_target, y_target = draw_axes(
        draw,
        x_bounds,
        y_bounds,
        x_label="epoch",
        y_label="loss",
    )
    points = [
        (scale(float(epoch), x_bounds, x_target), scale(float(loss), y_bounds, y_target))
        for epoch, loss in zip(epochs, losses)
    ]
    if len(points) > 1:
        draw.line(points, fill=BLUE, width=4)
    for px, py in points:
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=BLUE)
    image.save(path)
