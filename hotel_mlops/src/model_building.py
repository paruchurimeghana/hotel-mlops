"""Model building with automated multi-criteria champion selection.

Step 1  Train all six models (Optuna search + stratified CV per model).
Step 2  Measure six criteria per model:
        model size (MB), training time (s), prediction time (ms),
        training accuracy (%), validation accuracy (%), accuracy gap (pp).
Step 3  Apply selection rules:
        - accuracy gap must be strictly below the configured threshold
        - higher validation accuracy preferred
        - smaller size / lower training time / lower prediction time preferred
Step 4  Select the champion automatically and write reports/model_selection.json.

The test set is NEVER read here. Final evaluation happens in model_evaluation.py.

Cost control for a 70k-row dataset: the Optuna search runs its CV on a
stratified sample of the training split (params.yaml -> training.tuning_sample_size);
the winning configuration is then validated with CV on the FULL training split
and refit on all of it.
"""
from pathlib import Path
import json
import os
import shutil
import time
import warnings

# Set before importing scikit-learn/joblib components.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, read_feature_csv

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

X_TRAIN_PATH = Path("data/processed/X_train.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
SELECTION_PATH = REPORTS_DIR / "model_selection.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
COMPARISON_MD_PATH = REPORTS_DIR / "model_comparison.md"

MODEL_NAMES = [
    "LogisticRegression",
    "KNN",
    "DecisionTree",
    "GaussianNB",
    "RandomForest",
    "HistGradientBoosting",
]
DISPLAY_NAMES = {
    "LogisticRegression": "Logistic Regression",
    "KNN": "KNN",
    "DecisionTree": "Decision Tree",
    "GaussianNB": "Gaussian NB",
    "RandomForest": "Random Forest",
    "HistGradientBoosting": "Hist Gradient Boosting",
}


# --------------------------------------------------------------------------
# Search space / pipeline construction
# --------------------------------------------------------------------------
def suggest_params(model_name, trial):
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])

    if model_name == "LogisticRegression":
        params = {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    elif model_name == "KNN":
        params = {
            "n_neighbors": trial.suggest_int("n_neighbors", 5, 61, step=2),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            # Euclidean only: Manhattan (p=1) has no fast matrix path and made
            # the full-data CV prohibitively slow.
            "p": 2,
        }
    elif model_name == "DecisionTree":
        params = {
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
            "max_depth": trial.suggest_int("max_depth", 3, 25),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 40),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 60),
            "max_features": trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
        }
    elif model_name == "GaussianNB":
        params = {"var_smoothing": trial.suggest_float("var_smoothing", 1e-11, 1e-1, log=True)}
    elif model_name == "RandomForest":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 200, step=50),
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
            "max_depth": trial.suggest_int("max_depth", 5, 25),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        }
    elif model_name == "HistGradientBoosting":
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "max_iter": trial.suggest_int("max_iter", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 200),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-8, 10.0, log=True),
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return scaler_type, params


def build_preprocessor(scaler_type, onehot_min_frequency):
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    return ColumnTransformer(
        [
            ("Scaler", scaler, NUMERIC_FEATURES),
            (
                "Encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=onehot_min_frequency,
                    sparse_output=False,  # GaussianNB needs dense input
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_pipeline(model_name, params, scaler_type, random_state=42,
                   onehot_min_frequency=0.01, n_jobs=-1):
    if model_name == "LogisticRegression":
        estimator = LogisticRegression(**params, max_iter=2000, random_state=random_state)
    elif model_name == "KNN":
        estimator = KNeighborsClassifier(**params)
    elif model_name == "DecisionTree":
        estimator = DecisionTreeClassifier(**params, random_state=random_state)
    elif model_name == "GaussianNB":
        estimator = GaussianNB(**params)
    elif model_name == "RandomForest":
        estimator = RandomForestClassifier(**params, random_state=random_state, n_jobs=n_jobs)
    elif model_name == "HistGradientBoosting":
        estimator = HistGradientBoostingClassifier(**params, random_state=random_state)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline([
        ("Preprocessor", build_preprocessor(scaler_type, onehot_min_frequency)),
        ("Model", estimator),
    ])


# --------------------------------------------------------------------------
# Step 2: criteria measurement helpers
# --------------------------------------------------------------------------
def fit_with_timing(build_fn, X, y, repeats):
    """Fit a fresh pipeline `repeats` times; return the last fitted model and
    the median wall-clock fit time in seconds."""
    times = []
    pipeline = None
    for _ in range(max(1, repeats)):
        pipeline = build_fn()
        start = time.perf_counter()
        pipeline.fit(X, y)
        times.append(time.perf_counter() - start)
    return pipeline, float(np.median(times))


def measure_prediction_ms(model, X, n_samples, repeats, seed):
    """Median latency (ms) of ONE single-row prediction.

    Uses rows from the TRAINING data only; the test set is never touched.
    """
    sample = X.sample(n=min(n_samples, len(X)), random_state=seed)
    rows = [sample.iloc[[i]] for i in range(len(sample))]

    for row in rows[:3]:  # warm-up (lazy init, caches)
        model.predict(row)

    per_repeat_ms = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        for row in rows:
            model.predict(row)
        per_repeat_ms.append((time.perf_counter() - start) / len(rows) * 1000.0)
    return float(np.median(per_repeat_ms))


def file_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


# --------------------------------------------------------------------------
# Step 3 + 4: selection logic
# --------------------------------------------------------------------------
def _normalise(values):
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-12:
        return {k: 0.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def select_champion(results, cfg):
    """Apply the selection rules. Mutates `results` with eligibility/status
    fields and returns (champion_name, explanation, fallback_used, ranking)."""
    gap_limit = float(cfg["max_accuracy_gap_pct"])
    tolerance = float(cfg["accuracy_tolerance_pct"])
    weights = cfg["weights"]

    # Rule 1: gap must be STRICTLY below the limit.
    for r in results.values():
        r["eligible"] = bool(r["accuracy_gap_pct"] < gap_limit)

    eligible = {n: r for n, r in results.items() if r["eligible"]}
    fallback_used = False

    if not eligible:
        mode = cfg.get("fallback_if_none_eligible", "smallest_gap")
        if mode == "error":
            raise RuntimeError(
                f"No model has an accuracy gap strictly below {gap_limit}%."
            )
        warnings.warn("No eligible model; falling back to smallest accuracy gap.")
        fallback_used = True
        eligible = {n: r for n, r in results.items()}

    # Rule 2: validation accuracy first. Models within `tolerance` pp of the
    # best validation accuracy are finalists.
    best_val = max(r["validation_accuracy_pct"] for r in eligible.values())
    if fallback_used:
        smallest_gap = min(r["accuracy_gap_pct"] for r in eligible.values())
        finalists = {
            n: r for n, r in eligible.items()
            if r["accuracy_gap_pct"] - smallest_gap < 1e-9
        }
    else:
        finalists = {
            n: r for n, r in eligible.items()
            if best_val - r["validation_accuracy_pct"] <= tolerance + 1e-9
        }

    # Rules 3-5: smaller size, lower training time, lower prediction time.
    norm_size = _normalise({n: r["model_size_mb"] for n, r in finalists.items()})
    norm_train = _normalise({n: r["training_time_seconds"] for n, r in finalists.items()})
    norm_pred = _normalise({n: r["prediction_time_ms"] for n, r in finalists.items()})

    for n, r in finalists.items():
        r["selection_cost"] = float(
            weights["model_size_mb"] * norm_size[n]
            + weights["training_time_seconds"] * norm_train[n]
            + weights["prediction_time_ms"] * norm_pred[n]
        )

    # Lowest cost wins; ties -> higher validation accuracy -> name (deterministic).
    ranked = sorted(
        finalists,
        key=lambda n: (
            round(finalists[n]["selection_cost"], 12),
            -finalists[n]["validation_accuracy_pct"],
            n,
        ),
    )
    champion = ranked[0]

    for n, r in results.items():
        if n == champion:
            r["status"] = "champion"
        elif n in finalists:
            r["status"] = "finalist_runner_up"
        elif r["eligible"]:
            r["status"] = "eligible_but_below_accuracy_tolerance"
        else:
            r["status"] = f"rejected_accuracy_gap_>={gap_limit}%"

    for rank, n in enumerate(ranked, start=1):
        results[n]["finalist_rank"] = rank

    explanation = (
        f"{DISPLAY_NAMES[champion]} selected: "
        f"{'no model met the gap rule, so smallest gap was used' if fallback_used else f'passed gap rule (< {gap_limit}%)'}; "
        f"{len(finalists)} finalist(s) within {tolerance} pp of best validation "
        f"accuracy ({best_val:.2f}%); lowest weighted size/train-time/predict-time cost."
    )
    return champion, explanation, fallback_used, ranked


def write_comparison_reports(results, champion):
    rows = []
    for name in MODEL_NAMES:
        r = results[name]
        rows.append({
            "Model": DISPLAY_NAMES[name],
            "Size MB": round(r["model_size_mb"], 4),
            "Train time s": round(r["training_time_seconds"], 4),
            "Predict ms": round(r["prediction_time_ms"], 4),
            "Train acc %": round(r["training_accuracy_pct"], 2),
            "Val acc %": round(r["validation_accuracy_pct"], 2),
            "Gap %": round(r["accuracy_gap_pct"], 2),
            "Eligible": "Yes" if r["eligible"] else "No",
            "Status": r["status"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(COMPARISON_CSV_PATH, index=False)

    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    md = "\n".join(
        ["# Model Comparison", "", header, sep, *body, "",
         f"**Champion:** {DISPLAY_NAMES[champion]}", ""]
    )
    COMPARISON_MD_PATH.write_text(md, encoding="utf-8")
    return df


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    target = config["target"]
    sel_cfg = config["selection"]
    meas_cfg = config["measurement"]
    train_cfg = config["training"]
    gap_limit = float(sel_cfg["max_accuracy_gap_pct"])
    use_penalty = bool(sel_cfg.get("gap_penalty_in_search", True))
    penalty_weight = float(sel_cfg.get("gap_penalty_weight", 1.0))
    min_freq = float(config["features"]["onehot_min_frequency"])
    n_jobs = int(train_cfg.get("n_jobs", -1))

    X_train = read_feature_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH)[target].astype(int)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    random_state = int(config["random_state"])
    cv_folds = int(config["cv_folds"])
    n_trials = int(config["n_trials"])

    # Stratified sample used ONLY for the Optuna search.
    tune_n = int(train_cfg["tuning_sample_size"])
    if tune_n < len(X_train):
        X_tune, _, y_tune, _ = train_test_split(
            X_train, y_train, train_size=tune_n,
            random_state=random_state, stratify=y_train,
        )
    else:
        X_tune, y_tune = X_train, y_train
    print(f"Search sample: {len(X_tune)} rows | full training split: {len(X_train)} rows")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", None)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["experiment_name"])

    results = {}
    fitted = {}

    # ---------------- Step 1 + 2: train all six models, measure criteria ----
    for model_name in MODEL_NAMES:
        print(f"\n--- Optimizing {model_name} ---")

        with mlflow.start_run(run_name=model_name):
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("n_trials", n_trials)
            mlflow.log_param("cv_folds", cv_folds)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param("max_accuracy_gap_pct", gap_limit)
            mlflow.log_param("tuning_sample_size", len(X_tune))

            def objective(trial):
                scaler_type, model_params = suggest_params(model_name, trial)
                candidate = build_pipeline(
                    model_name, model_params, scaler_type,
                    random_state=random_state, onehot_min_frequency=min_freq, n_jobs=n_jobs,
                )
                cv_result = cross_validate(
                    candidate, X_tune, y_tune, scoring="accuracy", cv=cv,
                    n_jobs=1, return_train_score=True,
                )
                val_acc = float(cv_result["test_score"].mean())
                train_acc = float(cv_result["train_score"].mean())
                gap_pct = (train_acc - val_acc) * 100.0

                # Steer the search away from overfit configurations.
                objective_value = val_acc
                if use_penalty and gap_pct >= gap_limit:
                    objective_value -= penalty_weight * (gap_pct - gap_limit + 1.0) / 100.0

                trial.set_user_attr("cv_validation_accuracy", val_acc)
                trial.set_user_attr("cv_training_accuracy", train_acc)
                trial.set_user_attr("cv_gap_pct", gap_pct)

                with mlflow.start_run(
                    run_name=f"{model_name}_trial_{trial.number}", nested=True
                ):
                    mlflow.log_param("scaler_type", scaler_type)
                    mlflow.log_params(model_params)
                    mlflow.log_metric("cv_accuracy", val_acc)
                    mlflow.log_metric("cv_train_accuracy", train_acc)
                    mlflow.log_metric("cv_gap_pct", gap_pct)
                    mlflow.log_metric("objective_value", float(objective_value))

                return float(objective_value)

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=random_state),
            )
            search_start = time.time()
            study.optimize(objective, n_trials=n_trials)
            search_time = time.time() - search_start

            best_scaler = study.best_params["scaler_type"]
            best_model_params = {
                k: v for k, v in study.best_params.items() if k != "scaler_type"
            }

            def build_best():
                return build_pipeline(
                    model_name, best_model_params, best_scaler,
                    random_state=random_state, onehot_min_frequency=min_freq, n_jobs=n_jobs,
                )

            # Re-validate the winning configuration on the FULL training split.
            # Train/validation accuracy here are CV means, so the gap compares
            # like with like and never touches the test set.
            full_cv = cross_validate(
                build_best(), X_train, y_train, scoring="accuracy", cv=cv,
                n_jobs=1, return_train_score=True,
            )
            val_acc_pct = 100.0 * float(full_cv["test_score"].mean())
            train_acc_pct = 100.0 * float(full_cv["train_score"].mean())
            gap_pct = train_acc_pct - val_acc_pct

            # Final model on the full training set, timed.
            final_pipeline, train_time = fit_with_timing(
                build_best, X_train, y_train, int(meas_cfg["training_time_repeats"]),
            )
            # Serving is single-row: thread pools only add latency.
            if model_name == "RandomForest":
                final_pipeline.set_params(Model__n_jobs=1)

            model_path = MODELS_DIR / f"{model_name}.pkl"
            joblib.dump(final_pipeline, model_path, compress=3)
            size_mb = file_size_mb(model_path)

            pred_ms = measure_prediction_ms(
                final_pipeline, X_train,
                int(meas_cfg["prediction_n_samples"]),
                int(meas_cfg["prediction_repeats"]),
                random_state,
            )
            fitted[model_name] = final_pipeline

            mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
            mlflow.log_metrics({
                "search_best_cv_accuracy": float(study.best_trial.user_attrs["cv_validation_accuracy"]),
                "training_accuracy_pct": train_acc_pct,
                "validation_accuracy_pct": val_acc_pct,
                "accuracy_gap_pct": gap_pct,
                "model_size_mb": size_mb,
                "training_time_seconds": train_time,
                "prediction_time_ms": pred_ms,
                "search_time_seconds": float(search_time),
            })
            mlflow.log_artifact(str(model_path), artifact_path="models")

            results[model_name] = {
                "best_params": study.best_params,
                "model_size_mb": float(size_mb),
                "training_time_seconds": float(train_time),
                "prediction_time_ms": float(pred_ms),
                "training_accuracy_pct": float(train_acc_pct),
                "validation_accuracy_pct": float(val_acc_pct),
                "accuracy_gap_pct": float(gap_pct),
                "search_time_seconds": float(search_time),
                "model_path": str(model_path).replace("\\", "/"),
            }

            print(
                f"{model_name}: val={val_acc_pct:.2f}% train={train_acc_pct:.2f}% "
                f"gap={gap_pct:.2f}pp size={size_mb:.3f}MB "
                f"fit={train_time:.3f}s predict={pred_ms:.3f}ms"
            )

    # ---------------- Step 3 + 4: rules and automatic champion ------------
    champion, explanation, fallback_used, ranked = select_champion(results, sel_cfg)

    champion_path = MODELS_DIR / "model.pkl"
    shutil.copy2(MODELS_DIR / f"{champion}.pkl", champion_path)

    champ = results[champion]
    selection = dict(results)  # per-model entries stay at top level
    selection["champion"] = {
        # Keys read by model_evaluation.py:
        "model_name": champion,
        "best_cv_accuracy": champ["validation_accuracy_pct"] / 100.0,
        "display_name": DISPLAY_NAMES[champion],
        "criteria": {
            "model_size_mb": champ["model_size_mb"],
            "training_time_seconds": champ["training_time_seconds"],
            "prediction_time_ms": champ["prediction_time_ms"],
            "training_accuracy_pct": champ["training_accuracy_pct"],
            "validation_accuracy_pct": champ["validation_accuracy_pct"],
            "accuracy_gap_pct": champ["accuracy_gap_pct"],
        },
        "explanation": explanation,
    }
    selection["champion_model_path"] = str(champion_path).replace("\\", "/")
    selection["selection_policy"] = {
        "max_accuracy_gap_pct (strictly below)": gap_limit,
        "accuracy_tolerance_pct": float(sel_cfg["accuracy_tolerance_pct"]),
        "weights": sel_cfg["weights"],
        "fallback_used": fallback_used,
        "finalist_ranking": ranked,
        "selection_data": "training data only (CV validation); test set untouched",
    }

    with open(SELECTION_PATH, "w", encoding="utf-8") as file:
        json.dump(selection, file, indent=4)

    comparison = write_comparison_reports(results, champion)

    with mlflow.start_run(run_name="champion_selection"):
        mlflow.log_param("champion_model", champion)
        mlflow.log_param("fallback_used", fallback_used)
        mlflow.log_metrics({
            "champion_validation_accuracy_pct": champ["validation_accuracy_pct"],
            "champion_accuracy_gap_pct": champ["accuracy_gap_pct"],
            "champion_model_size_mb": champ["model_size_mb"],
            "champion_training_time_seconds": champ["training_time_seconds"],
            "champion_prediction_time_ms": champ["prediction_time_ms"],
        })
        mlflow.log_artifact(str(SELECTION_PATH))
        mlflow.log_artifact(str(COMPARISON_CSV_PATH))
        mlflow.log_artifact(str(COMPARISON_MD_PATH))
        # Only the champion is logged as an MLflow model (the other five are
        # already attached to their runs as .pkl artifacts).
        mlflow.sklearn.log_model(
            fitted[champion],
            name=f"{champion}_hotel_model",
            serialization_format="cloudpickle",
        )

    print("\n=== Model comparison ===")
    print(comparison.drop(columns=["Status"]).to_string(index=False))
    print(f"\nChampion: {DISPLAY_NAMES[champion]}")
    print(explanation)
    print(f"Champion model saved to: {champion_path}")
    print(f"Selection details: {SELECTION_PATH}")
    print(f"Comparison report: {COMPARISON_CSV_PATH} / {COMPARISON_MD_PATH}")


if __name__ == "__main__":
    main()
