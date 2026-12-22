"""Final evaluation of the automatically selected champion on the untouched
test set.

The champion is chosen in model_building.py using ONLY training data
(cross-validation + size/time criteria). This script never changes that choice;
test metrics for the other models are reported for comparison only.
"""
from pathlib import Path
import json
import os

import joblib
import mlflow
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features import read_feature_csv

X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")
SELECTION_PATH = Path("reports/model_selection.json")
COMPARISON_CSV_PATH = Path("reports/model_comparison.csv")
METRICS_PATH = Path("reports/metrics.json")
DETAILS_PATH = Path("reports/evaluation_details.json")

MODEL_NAMES = [
    "LogisticRegression",
    "KNN",
    "DecisionTree",
    "GaussianNB",
    "RandomForest",
    "HistGradientBoosting",
]


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        # Positive class = cancelled booking (the class the business cares about).
        "precision_canceled": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_canceled": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_canceled": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    target = config["target"]

    X_test = read_feature_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH)[target].astype(int)

    with open(SELECTION_PATH, "r", encoding="utf-8") as file:
        selection = json.load(file)

    champion_info = selection["champion"]
    champion_name = champion_info["model_name"]
    champion = joblib.load(Path(selection["champion_model_path"]))
    criteria = champion_info["criteria"]
    policy = selection["selection_policy"]

    # Test metrics for ALL candidates are for comparison/reporting only.
    # They are never used to pick or change the champion.
    all_results = {}
    for model_name in MODEL_NAMES:
        model = joblib.load(Path("models") / f"{model_name}.pkl")
        all_results[model_name] = evaluate_model(model, X_test, y_test)

    champion_metrics = evaluate_model(champion, X_test, y_test)
    test_acc_pct = champion_metrics["accuracy"] * 100.0

    # Flat, numeric-only file so `dvc metrics show` stays readable.
    metrics = {
        **champion_metrics,
        "champion_cv_accuracy": champion_info["best_cv_accuracy"],
        "champion_training_accuracy_pct": criteria["training_accuracy_pct"],
        "champion_validation_accuracy_pct": criteria["validation_accuracy_pct"],
        "champion_accuracy_gap_pct": criteria["accuracy_gap_pct"],
        "champion_model_size_mb": criteria["model_size_mb"],
        "champion_training_time_seconds": criteria["training_time_seconds"],
        "champion_prediction_time_ms": criteria["prediction_time_ms"],
        "test_vs_validation_gap_pct": criteria["validation_accuracy_pct"] - test_acc_pct,
    }

    predictions = champion.predict(X_test)
    details = {
        "champion_model": champion_name,
        "selection_basis": (
            "automated multi-criteria selection: accuracy gap strictly below "
            f"{policy['max_accuracy_gap_pct (strictly below)']}%, then highest validation "
            "accuracy (within tolerance), then smaller model size, lower training "
            "time and lower prediction time"
        ),
        "selection_explanation": champion_info["explanation"],
        "selection_policy": policy,
        "selection_comparison": {
            name: {
                k: selection[name][k]
                for k in (
                    "model_size_mb",
                    "training_time_seconds",
                    "prediction_time_ms",
                    "training_accuracy_pct",
                    "validation_accuracy_pct",
                    "accuracy_gap_pct",
                    "eligible",
                    "status",
                )
            }
            for name in MODEL_NAMES
        },
        "all_models_test_metrics": all_results,
        "champion_confusion_matrix": {
            "labels": ["not_canceled", "canceled"],
            "matrix": confusion_matrix(y_test, predictions).tolist(),
        },
        "champion_classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
    with open(DETAILS_PATH, "w", encoding="utf-8") as file:
        json.dump(details, file, indent=4)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", None)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["experiment_name"])
    with mlflow.start_run(run_name="champion_evaluation"):
        mlflow.log_param("champion_model", champion_name)
        mlflow.log_param("selection_method", "multi_criteria_gap_acc_size_time")
        mlflow.log_metrics({
            "test_accuracy": champion_metrics["accuracy"],
            "test_roc_auc": champion_metrics["roc_auc"],
            "test_f1_canceled": champion_metrics["f1_canceled"],
            "test_precision_canceled": champion_metrics["precision_canceled"],
            "test_recall_canceled": champion_metrics["recall_canceled"],
            "test_f1_macro": champion_metrics["f1_macro"],
            "champion_training_accuracy_pct": criteria["training_accuracy_pct"],
            "champion_validation_accuracy_pct": criteria["validation_accuracy_pct"],
            "champion_accuracy_gap_pct": criteria["accuracy_gap_pct"],
            "champion_model_size_mb": criteria["model_size_mb"],
            "champion_training_time_seconds": criteria["training_time_seconds"],
            "champion_prediction_time_ms": criteria["prediction_time_ms"],
        })
        mlflow.log_artifact(str(METRICS_PATH))
        mlflow.log_artifact(str(DETAILS_PATH))
        mlflow.log_artifact(str(SELECTION_PATH))
        if COMPARISON_CSV_PATH.exists():
            mlflow.log_artifact(str(COMPARISON_CSV_PATH))

    print(f"Champion model: {champion_name}")
    print(f"Why: {champion_info['explanation']}")
    print(f"Validation accuracy: {criteria['validation_accuracy_pct']:.2f}%  "
          f"Gap: {criteria['accuracy_gap_pct']:.2f}pp")
    print(f"Test accuracy: {champion_metrics['accuracy']:.4f}")
    print(f"Test ROC-AUC: {champion_metrics['roc_auc']:.4f}")
    print(f"Test F1 (canceled): {champion_metrics['f1_canceled']:.4f}")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
