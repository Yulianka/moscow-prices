from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from moscow_price_model.data import load_moscow_flats
from moscow_price_model.features import FeatureScaler, TargetScaler, build_feature_matrix
from moscow_price_model.forest import RandomForestConfig, train_random_forest
from moscow_price_model.metrics import regression_metrics
from moscow_price_model.plots import (
    save_feature_importance,
    save_loss_curve,
    save_model_comparison,
    save_price_vs_metro,
    save_region_prices,
    save_residuals,
)
from moscow_price_model.ridge import RidgeRegressionGD
from moscow_price_model.validation import cross_validate, train_test_split_indices


def rub(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def print_console_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    table = [headers, *rows]
    widths = [max(len(str(row[index])) for row in table) for index in range(len(headers))]
    row_format = "  ".join(f"{{:<{width}}}" for width in widths)
    separator = "-" * len(row_format.format(*headers))

    print()
    print("=" * max(len(title), len(separator)))
    print(title)
    print("=" * max(len(title), len(separator)))
    print(row_format.format(*headers))
    print(separator)
    for row in rows:
        print(row_format.format(*row))
    print(separator)


def sklearn_reference(
    x_train: np.ndarray,
    y_train_scaled: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    target_scaler: TargetScaler,
    alpha: float,
) -> dict[str, float] | None:
    try:
        from sklearn.linear_model import Ridge
    except Exception:
        return None

    # sklearn minimizes ||y-Xw||^2 + alpha * ||w||^2, while the manual
    # implementation uses mean squared error + alpha * ||w||^2.
    reference_alpha = alpha * len(y_train_scaled)
    model = Ridge(alpha=reference_alpha, fit_intercept=True)
    model.fit(x_train, y_train_scaled)
    predictions = target_scaler.inverse_transform(model.predict(x_test))
    return regression_metrics(y_test, predictions)


def save_predictions(
    path: Path,
    rows: list[dict],
    y_true: np.ndarray,
    ridge_pred: np.ndarray,
    forest_pred: np.ndarray,
    best_pred: np.ndarray,
    best_model: str,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "price",
                "predicted_price",
                "residual",
                "ridge_predicted_price",
                "ridge_residual",
                "random_forest_predicted_price",
                "random_forest_residual",
                "best_model",
                "region",
                "min_to_metro",
            ]
        )
        for row, actual, ridge_value, forest_value, best_value in zip(
            rows,
            y_true,
            ridge_pred,
            forest_pred,
            best_pred,
            strict=True,
        ):
            writer.writerow(
                [
                    f"{actual:.2f}",
                    f"{best_value:.2f}",
                    f"{actual - best_value:.2f}",
                    f"{ridge_value:.2f}",
                    f"{actual - ridge_value:.2f}",
                    f"{forest_value:.2f}",
                    f"{actual - forest_value:.2f}",
                    best_model,
                    row["region_of_moscow"],
                    f"{row['min_to_metro']:.2f}",
                ]
            )


def save_feature_effects(
    path: Path,
    feature_names: list[str],
    weights: np.ndarray,
    target_scaler: TargetScaler,
) -> list[dict[str, float | str]]:
    effects = []
    for name, weight in zip(feature_names, weights[1:]):
        effects.append(
            {
                "feature": name,
                "effect_rub": float(weight * target_scaler.std_),
                "weight_scaled": float(weight),
            }
        )
    effects.sort(key=lambda item: abs(float(item["effect_rub"])), reverse=True)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["feature", "effect_rub", "weight_scaled"])
        writer.writeheader()
        writer.writerows(effects)
    return effects


def save_feature_importances_csv(
    path: Path,
    feature_names: list[str],
    importances: np.ndarray,
) -> list[dict[str, float | str]]:
    rows = [
        {"feature": name, "importance": float(value)}
        for name, value in zip(feature_names, importances, strict=True)
    ]
    rows.sort(key=lambda item: float(item["importance"]), reverse=True)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["feature", "importance"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def save_model_comparison_csv(
    path: Path,
    metrics_by_model: dict[str, dict[str, float]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "rmse", "mae", "r2"])
        for name, metrics in metrics_by_model.items():
            writer.writerow(
                [
                    name,
                    f"{metrics['rmse']:.6f}",
                    f"{metrics['mae']:.6f}",
                    f"{metrics['r2']:.6f}",
                ]
            )


def print_report_tables(
    prepared,
    best_params: dict[str, float],
    cv_results,
    train_metrics: dict[str, float],
    test_metrics: dict[str, float],
    forest_train_metrics: dict[str, float],
    forest_test_metrics: dict[str, float],
    reference_metrics: dict[str, float] | None,
    forest_model,
    forest_config: RandomForestConfig,
    feature_effects: list[dict[str, float | str]],
    forest_importances: list[dict[str, float | str]],
    train_rows: int,
    test_rows: int,
    args: argparse.Namespace,
    ) -> None:
    print_console_table(
        "Сводка по данным",
        ["Показатель", "Значение"],
        [
            ["Источник данных", str(prepared.source_path)],
            ["Строк в исходном CSV", rub(prepared.raw_count)],
            ["Строк после базовой проверки", rub(prepared.basic_valid_count)],
            ["Строк после очистки", rub(prepared.final_count)],
            ["Train/Test", f"{rub(train_rows)} / {rub(test_rows)}"],
            ["Административных округов", str(len(prepared.regions))],
            ["Целевая переменная", "price"],
            ["Метрика выбора", "RMSE"],
        ],
    )
    print_console_table(
        "Используемые модели",
        ["Модель", "Роль", "Ключевые параметры"],
        [
            [
                "Ridge GD",
                "простая интерпретируемая база",
                f"learning_rate={best_params['learning_rate']}, alpha={best_params['alpha']}, epochs={args.epochs}",
            ],
            [
                "Random Forest",
                "сложная нелинейная модель",
                (
                    f"n_estimators={forest_config.n_estimators}, max_depth={forest_config.max_depth}, "
                    f"min_samples_leaf={forest_config.min_samples_leaf}, "
                    f"OOB R2={getattr(forest_model, 'oob_score_', float('nan')):.3f}"
                ),
            ],
        ],
    )
    print_console_table(
        "Лучшие результаты кросс-валидации Ridge",
        ["learning_rate", "alpha", "CV RMSE, руб."],
        [
            [str(item.learning_rate), str(item.alpha), rub(item.mean_rmse)]
            for item in cv_results[:5]
        ],
    )

    metric_rows = [
        ["Ridge GD", "Train", rub(train_metrics["rmse"]), rub(train_metrics["mae"]), f"{train_metrics['r2']:.3f}"],
        ["Ridge GD", "Test", rub(test_metrics["rmse"]), rub(test_metrics["mae"]), f"{test_metrics['r2']:.3f}"],
        [
            "Random Forest",
            "Train",
            rub(forest_train_metrics["rmse"]),
            rub(forest_train_metrics["mae"]),
            f"{forest_train_metrics['r2']:.3f}",
        ],
        [
            "Random Forest",
            "Test",
            rub(forest_test_metrics["rmse"]),
            rub(forest_test_metrics["mae"]),
            f"{forest_test_metrics['r2']:.3f}",
        ],
    ]
    if reference_metrics is not None:
        metric_rows.append(
            [
                "sklearn Ridge",
                "Контроль",
                rub(reference_metrics["rmse"]),
                rub(reference_metrics["mae"]),
                f"{reference_metrics['r2']:.3f}",
            ]
        )
    print_console_table(
        "Метрики качества моделей",
        ["Модель", "Выборка", "RMSE, руб.", "MAE, руб.", "R2"],
        metric_rows,
    )
    print_console_table(
        "Наиболее сильные эффекты Ridge",
        ["Признак Ridge", "Эффект, руб."],
        [[str(item["feature"]), rub(float(item["effect_rub"]))] for item in feature_effects[:8]],
    )
    print_console_table(
        "Важность признаков Random Forest",
        ["Признак Random Forest", "Важность"],
        [[str(item["feature"]), f"{float(item['importance']):.3f}"] for item in forest_importances[:8]],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Ridge GD and Random Forest models for Moscow flats.")
    parser.add_argument("--data", default="data/moscow_flats_dataset.csv", help="Path to CSV dataset.")
    parser.add_argument("--output", default="outputs", help="Directory for training artifacts.")
    parser.add_argument("--epochs", type=int, default=2600, help="Final Ridge GD model epochs.")
    parser.add_argument("--cv-epochs", type=int, default=1300, help="Epochs for each CV candidate.")
    parser.add_argument("--folds", type=int, default=4, help="Number of CV folds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    plot_dir = output_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    prepared = load_moscow_flats(args.data)
    matrix = build_feature_matrix(prepared.rows, prepared.regions)

    train_idx, test_idx = train_test_split_indices(len(prepared.rows), test_size=0.2, random_state=42)
    best_params, cv_results = cross_validate(
        matrix.x,
        matrix.y,
        train_indices=train_idx,
        continuous_indices=matrix.continuous_indices,
        learning_rates=[0.01, 0.03, 0.05],
        alphas=[0.0001, 0.001, 0.01, 0.05, 0.1],
        folds=args.folds,
        epochs=args.cv_epochs,
        random_state=42,
    )

    feature_scaler = FeatureScaler(matrix.continuous_indices)
    target_scaler = TargetScaler()
    x_train = feature_scaler.fit_transform(matrix.x[train_idx])
    x_test = feature_scaler.transform(matrix.x[test_idx])
    y_train_scaled = target_scaler.fit_transform(matrix.y[train_idx])

    model = RidgeRegressionGD(
        learning_rate=best_params["learning_rate"],
        alpha=best_params["alpha"],
        epochs=args.epochs,
        record_every=50,
    )
    model.fit(x_train, y_train_scaled, validation=(x_test, target_scaler.transform(matrix.y[test_idx])))

    train_pred = target_scaler.inverse_transform(model.predict(x_train))
    test_pred = target_scaler.inverse_transform(model.predict(x_test))
    train_metrics = regression_metrics(matrix.y[train_idx], train_pred)
    test_metrics = regression_metrics(matrix.y[test_idx], test_pred)
    reference_metrics = sklearn_reference(
        x_train,
        y_train_scaled,
        x_test,
        matrix.y[test_idx],
        target_scaler,
        best_params["alpha"],
    )

    forest_config = RandomForestConfig()
    forest_model = train_random_forest(matrix.x[train_idx], matrix.y[train_idx], config=forest_config)
    forest_train_pred = forest_model.predict(matrix.x[train_idx])
    forest_test_pred = forest_model.predict(matrix.x[test_idx])
    forest_train_metrics = regression_metrics(matrix.y[train_idx], forest_train_pred)
    forest_test_metrics = regression_metrics(matrix.y[test_idx], forest_test_pred)

    metrics_by_model = {
        "Ridge GD": test_metrics,
        "Random Forest": forest_test_metrics,
    }
    best_model_name = min(metrics_by_model, key=lambda name: metrics_by_model[name]["rmse"])
    best_test_pred = forest_test_pred if best_model_name == "Random Forest" else test_pred

    test_rows = [prepared.rows[int(i)] for i in test_idx]
    history = [
        {"epoch": point.epoch, "train_loss": point.train_loss, "val_loss": point.val_loss}
        for point in model.history_
    ]

    price_metro_plot = plot_dir / "price_vs_metro.png"
    region_plot = plot_dir / "region_prices.png"
    residual_plot = plot_dir / "residuals.png"
    loss_plot = plot_dir / "loss_curve.png"
    model_comparison_plot = plot_dir / "model_comparison.png"
    feature_importance_plot = plot_dir / "random_forest_importance.png"
    save_price_vs_metro(test_rows, best_test_pred, price_metro_plot)
    save_region_prices(prepared.rows, region_plot)
    save_residuals(matrix.y[test_idx], best_test_pred, residual_plot)
    save_loss_curve(history, loss_plot)
    save_model_comparison(metrics_by_model, model_comparison_plot)
    save_feature_importance(matrix.feature_names, forest_model.feature_importances_, feature_importance_plot)

    if model.weights_ is None:
        raise RuntimeError("Model has not been trained")
    feature_effects = save_feature_effects(
        output_dir / "feature_effects.csv",
        matrix.feature_names,
        model.weights_,
        target_scaler,
    )
    forest_importances = save_feature_importances_csv(
        output_dir / "random_forest_importance.csv",
        matrix.feature_names,
        forest_model.feature_importances_,
    )
    save_model_comparison_csv(output_dir / "model_comparison.csv", metrics_by_model)
    save_predictions(
        output_dir / "predictions.csv",
        test_rows,
        matrix.y[test_idx],
        test_pred,
        forest_test_pred,
        best_test_pred,
        best_model_name,
    )

    results = {
        "dataset": {
            "source_path": prepared.source_path,
            "raw_rows": prepared.raw_count,
            "basic_valid_rows": prepared.basic_valid_count,
            "final_rows": prepared.final_count,
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "regions": prepared.regions,
            "imputation_values": prepared.imputation_values,
            "outlier_bounds": {
                key: [float(value[0]), float(value[1])] for key, value in prepared.outlier_bounds.items()
            },
        },
        "model": {
            "type": "manual_ridge_regression_gradient_descent",
            "target": "price",
            "feature_count": len(matrix.feature_names),
            "feature_names": matrix.feature_names,
            "learning_rate": best_params["learning_rate"],
            "alpha": best_params["alpha"],
            "epochs_run": history[-1]["epoch"] if history else args.epochs,
        },
        "models": {
            "simple": {
                "name": "Ridge GD",
                "type": "manual_ridge_regression_gradient_descent",
                "role": "simple_interpretable_baseline",
                "target": "price",
                "feature_count": len(matrix.feature_names),
                "learning_rate": best_params["learning_rate"],
                "alpha": best_params["alpha"],
                "epochs_run": history[-1]["epoch"] if history else args.epochs,
            },
            "complex": {
                "name": "Random Forest",
                "type": "sklearn_random_forest_regressor",
                "role": "complex_nonlinear_model",
                "target": "price",
                "feature_count": len(matrix.feature_names),
                "n_estimators": forest_config.n_estimators,
                "max_depth": forest_config.max_depth,
                "min_samples_split": forest_config.min_samples_split,
                "min_samples_leaf": forest_config.min_samples_leaf,
                "max_features": forest_config.max_features,
                "random_state": forest_config.random_state,
                "oob_score": float(getattr(forest_model, "oob_score_", float("nan"))),
            },
        },
        "best_model": best_model_name,
        "cv": {
            "folds": args.folds,
            "best_mean_rmse": best_params["mean_rmse"],
            "top_results": [
                {
                    "learning_rate": item.learning_rate,
                    "alpha": item.alpha,
                    "mean_rmse": item.mean_rmse,
                    "fold_rmse": item.fold_rmse,
                }
                for item in cv_results[:8]
            ],
        },
        "metrics": {
            "train": train_metrics,
            "test": test_metrics,
            "sklearn_reference": reference_metrics,
            "by_model": {
                "Ridge GD": {
                    "train": train_metrics,
                    "test": test_metrics,
                },
                "Random Forest": {
                    "train": forest_train_metrics,
                    "test": forest_test_metrics,
                },
            },
        },
        "artifacts": {
            "predictions": str(output_dir / "predictions.csv"),
            "feature_effects": str(output_dir / "feature_effects.csv"),
            "random_forest_importance": str(output_dir / "random_forest_importance.csv"),
            "model_comparison": str(output_dir / "model_comparison.csv"),
            "plots": {
                "price_vs_metro": str(price_metro_plot),
                "region_prices": str(region_plot),
                "residuals": str(residual_plot),
                "loss_curve": str(loss_plot),
                "model_comparison": str(model_comparison_plot),
                "random_forest_importance": str(feature_importance_plot),
            },
        },
        "top_feature_effects": feature_effects[:10],
        "top_random_forest_importance": forest_importances[:10],
    }

    with (output_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    print("Moscow apartment price models finished")
    print(f"Rows: raw={prepared.raw_count}, final={prepared.final_count}")
    print(
        "Ridge CV: "
        f"lr={best_params['learning_rate']}, alpha={best_params['alpha']}, "
        f"RMSE={rub(best_params['mean_rmse'])} RUB"
    )
    print(
        "Ridge test: "
        f"RMSE={rub(test_metrics['rmse'])} RUB, "
        f"MAE={rub(test_metrics['mae'])} RUB, "
        f"R2={test_metrics['r2']:.3f}"
    )
    print(
        "Random Forest test: "
        f"RMSE={rub(forest_test_metrics['rmse'])} RUB, "
        f"MAE={rub(forest_test_metrics['mae'])} RUB, "
        f"R2={forest_test_metrics['r2']:.3f}"
    )
    print(f"Best test model: {best_model_name}")
    print(f"Artifacts: {output_dir}")
    print_report_tables(
        prepared,
        best_params,
        cv_results,
        train_metrics,
        test_metrics,
        forest_train_metrics,
        forest_test_metrics,
        reference_metrics,
        forest_model,
        forest_config,
        feature_effects,
        forest_importances,
        len(train_idx),
        len(test_idx),
        args,
    )


if __name__ == "__main__":
    main()
