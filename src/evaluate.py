"""CLI stage: trained model -> held-out test report (figures + CSV).

Everything here is computed on the held-out TEST split, which the model never
saw during training or hyperparameter tuning, so the numbers and plots reflect
how the model performs on new materials.

Outputs (in reports/, git-tracked so they render on GitHub):
  - pred_vs_true_test.png     predicted vs. true band gap on the test set
  - feature_importances.csv   permutation importance on the test set
  - feature_importances.png
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

# Make `from src import ...` work when run as `python src/evaluate.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_params
from src.train import regression_metrics, split_data

REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    params = load_params()
    train_cfg = params["train"]
    data_dir = Path(params["data"]["output_dir"])
    REPORTS_DIR.mkdir(exist_ok=True)

    X = pd.read_parquet(data_dir / "features.parquet")
    y = pd.read_parquet(data_dir / "target.parquet")[train_cfg["target"]]
    _, X_test, _, y_test = split_data(X, y, train_cfg)

    pipeline = joblib.load(PROJECT_ROOT / "models" / "model.pkl")
    best_name = json.loads((PROJECT_ROOT / "metrics.json").read_text())["best_model"]

    # ---- predicted vs. true on the held-out test set
    preds = pipeline.predict(X_test)
    m = regression_metrics(y_test, preds, "test")
    lim = max(y_test.max(), preds.max()) * 1.05
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(y_test, preds, alpha=0.5, s=14)
    ax.plot([0, lim], [0, lim], "r--", lw=1, label="perfect prediction")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("True band gap (eV)")
    ax.set_ylabel("Predicted band gap (eV)")
    ax.set_title(
        f"{best_name} on held-out test set (n={len(y_test)})\n"
        f"R² = {m['test_r2']:.2f}   MAE = {m['test_mae']:.2f} eV   RMSE = {m['test_rmse']:.2f} eV"
    )
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "pred_vs_true_test.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- permutation importance on the test set, per ORIGINAL feature
    # (shuffling raw columns through the whole pipeline keeps one-hot encoded
    # crystal_system as a single feature, which is easier to interpret)
    imp = permutation_importance(
        pipeline, X_test, y_test, n_repeats=20, random_state=train_cfg["random_state"], scoring="r2"
    )
    imp_df = (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance": imp.importances_mean,
                "importance_std": imp.importances_std,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(REPORTS_DIR / "feature_importances.csv", index=False)

    top = imp_df.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["importance"], xerr=top["importance_std"],
            color="tab:blue", alpha=0.8)
    ax.set_xlabel("Permutation importance on test set (drop in R²)")
    ax.set_title(f"What drives the predicted band gap ({best_name})")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "feature_importances.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Test R2={m['test_r2']:.3f} MAE={m['test_mae']:.3f} eV")
    print(imp_df.head(12).to_string(index=False))
    print(f"Saved reports to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
