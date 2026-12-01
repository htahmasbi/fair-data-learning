"""CLI stage: feature matrix -> tuned model + CV and held-out test metrics.

(1) Splits the data once into a training set and a held-out test set
    (`train.test_size` in params.yaml). The test set is not touched until (5).
(2) Tunes each model's hyperparameters with Optuna, scoring by k-fold
    cross-validation on the training set only
(3) Cross-validates every tuned model on the training set and picks the best
    one by mean CV R2
(4) Fits the best model on the full training set
(5) Scores it once on the held-out test set -> unbiased estimate of performance
(6) Logs everything to MLflow and saves model.pkl + metrics.json

Run:
    python src/train.py
"""

import json
import sys
from pathlib import Path

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# Make `from src import ...` work when run as `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_params

MODEL_REGISTRY = {
    "Ridge": Ridge,
    "RandomForest": RandomForestRegressor,
    "GradientBoost": HistGradientBoostingRegressor,
    "XGBoost": XGBRegressor,
}


def build_pipeline(model, feature_config, random_state) -> Pipeline:
    """Assemble preprocessor + model into a single scikit-learn Pipeline.
    A Pipeline guarantees training and inference apply the same transforms,
    and that imputation/scaling are fitted inside each CV fold (no leakage).
    """
    numeric, categorical = feature_config["numeric"], feature_config["categorical"]
    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline([("preprocess", preprocessor), ("model", model(random_state=random_state))])


def make_pipeline_kwargs(model_params: dict) -> dict:
    """Prefix plain hyperparameters for the pipeline's `model` step."""
    return {f"model__{k}": v for k, v in model_params.items()}


def split_data(X: pd.DataFrame, y: pd.Series, train_cfg: dict):
    """Deterministic train/test split shared by train.py and evaluate.py.

    Both stages call this with the same seed, so evaluation always sees
    exactly the rows that training never saw.
    """
    return train_test_split(
        X, y, test_size=train_cfg["test_size"], random_state=train_cfg["random_state"]
    )


def regression_metrics(y_true, y_pred, prefix: str) -> dict:
    return {
        f"{prefix}_r2": float(r2_score(y_true, y_pred)),
        f"{prefix}_mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def suggest_params(trial: optuna.Trial, space: dict) -> dict:
    """Translate a params.yaml search-space block into Optuna suggestions."""
    params = {}
    for name, spec in space.items():
        if spec["type"] == "int":
            params[name] = trial.suggest_int(
                name, spec["low"], spec["high"], step=spec.get("step", 1)
            )
        elif spec["type"] == "float":
            params[name] = trial.suggest_float(
                name, spec["low"], spec["high"], log=spec.get("log", False)
            )
        elif spec["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown search-space type for {name}: {spec['type']}")
    return params


def tune_model(name, X_train, y_train, cv, params) -> dict:
    """Return the best hyperparameters for one model (CV on training data only)."""
    train_cfg, feat_cfg = params["train"], params["features"]
    tuning = train_cfg.get("tuning", {})
    base = dict(train_cfg["models"].get(name, {}))
    space = tuning.get("search_space", {}).get(name)
    if not tuning.get("enabled", False) or not space:
        return base

    seed = train_cfg["random_state"]

    def objective(trial):
        pipe = build_pipeline(MODEL_REGISTRY[name], feat_cfg, seed)
        pipe.set_params(**make_pipeline_kwargs({**base, **suggest_params(trial, space)}))
        return cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring=tuning.get("metric", "r2")
        ).mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    # Start from the hand-picked defaults so tuning can only match or improve them
    study.enqueue_trial({k: v for k, v in base.items() if k in space}, skip_if_exists=True)
    study.optimize(objective, n_trials=tuning.get("n_trials", 30))
    print(f"[{name}] tuned in {len(study.trials)} trials, best CV R2={study.best_value:.3f}")
    return {**base, **study.best_params}


def main() -> None:
    params = load_params()
    train_cfg = params["train"]
    feat_cfg = params["features"]
    mlflow_cfg = params["mlflow"]
    seed = train_cfg["random_state"]

    X = pd.read_parquet(Path(params["data"]["output_dir"]) / "features.parquet")
    y = pd.read_parquet(Path(params["data"]["output_dir"]) / "target.parquet")[
        train_cfg["target"]
    ]
    X_train, X_test, y_train, y_test = split_data(X, y, train_cfg)
    print(f"Train: {len(X_train)} rows | held-out test: {len(X_test)} rows")

    cv = KFold(n_splits=train_cfg["cv_folds"], shuffle=True, random_state=seed)

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    results, tuned = {}, {}
    for name in train_cfg["models"]:
        tuned[name] = tune_model(name, X_train, y_train, cv, params)

        pipeline = build_pipeline(MODEL_REGISTRY[name], feat_cfg, seed)
        pipeline.set_params(**make_pipeline_kwargs(tuned[name]))

        with mlflow.start_run(run_name=name):
            scores = cross_validate(
                pipeline, X_train, y_train, cv=cv,
                scoring=("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"),
            )
            metrics = {
                "cv_r2_mean": float(scores["test_r2"].mean()),
                "cv_r2_std": float(scores["test_r2"].std()),
                "cv_mae": float(-scores["test_neg_mean_absolute_error"].mean()),
                "cv_rmse": float(-scores["test_neg_root_mean_squared_error"].mean()),
            }
            results[name] = metrics

            mlflow.log_params(make_pipeline_kwargs(tuned[name]))
            mlflow.log_metrics(metrics)
            mlflow.set_tags({"model": name, "tuned": str(train_cfg.get("tuning", {}).get("enabled", False))})
            print(f"[{name}] CV R2={metrics['cv_r2_mean']:.3f} MAE={metrics['cv_mae']:.3f}")

    # Fit the best model on the training set, then score it ONCE on the test set
    best_name = max(results, key=lambda k: results[k]["cv_r2_mean"])
    best_pipeline = build_pipeline(MODEL_REGISTRY[best_name], feat_cfg, seed)
    best_pipeline.set_params(**make_pipeline_kwargs(tuned[best_name]))
    best_pipeline.fit(X_train, y_train)

    train_metrics = regression_metrics(y_train, best_pipeline.predict(X_train), "train")
    test_preds = best_pipeline.predict(X_test)
    test_metrics = regression_metrics(y_test, test_preds, "test")

    signature = infer_signature(X_test, test_preds)
    model_path = PROJECT_ROOT / "models" / "model.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    with mlflow.start_run(run_name=f"{best_name}-final"):
        mlflow.log_params(make_pipeline_kwargs(tuned[best_name]))
        mlflow.log_metrics({**train_metrics, **test_metrics})
        mlflow.sklearn.log_model(
            best_pipeline, artifact_path="model", signature=signature,
            serialization_format="cloudpickle",
            registered_model_name="band_gap_predictor",
        )
        mlflow.log_artifact(str(model_path))

    summary = {
        "best_model": best_name,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_metrics": results,
        "test_metrics": test_metrics,
        "train_metrics": train_metrics,
        "tuned_params": tuned,
    }
    metrics_path = PROJECT_ROOT / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2))
    print(
        f"\nBest model: {best_name} (CV R2={results[best_name]['cv_r2_mean']:.3f}, "
        f"held-out test R2={test_metrics['test_r2']:.3f}, MAE={test_metrics['test_mae']:.3f} eV)"
    )
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
