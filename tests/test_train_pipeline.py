"""Tests for the train pipeline (src/train.py)."""

import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from src.config import load_params
from src.train import MODEL_REGISTRY, build_pipeline, split_data, tune_model


def test_params_yaml_loads():
    params = load_params()
    assert "train" in params
    assert "features" in params
    assert params["train"]["cv_folds"] == 5
    assert "band_gap" in params["train"]["target"]


def test_all_models_registered():
    assert set(MODEL_REGISTRY) == {"Ridge", "RandomForest", "GradientBoost", "XGBoost"}
    # every model has default hyperparameters and a tuning search space
    params = load_params()
    assert set(params["train"]["models"]) == set(MODEL_REGISTRY)
    assert set(params["train"]["tuning"]["search_space"]) == set(MODEL_REGISTRY)


def test_build_pipeline_returns_sklearn_pipeline():
    params = load_params()
    pipe = build_pipeline(MODEL_REGISTRY["GradientBoost"], params["features"], 42)
    assert isinstance(pipe, Pipeline)
    # Pipeline must have preprocess + model steps
    assert "preprocess" in pipe.named_steps and "model" in pipe.named_steps


def _toy_data(n=50, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "formation_energy_per_atom": rng.normal(size=n),
            "density": rng.normal(size=n),
            "nsites": rng.integers(1, 50, n),
            "energy_above_hull": rng.normal(size=n),
            "n_elements": rng.integers(1, 4, n),
            "avg_electroneg": rng.uniform(1, 3.5, n),
            "std_electroneg": rng.uniform(0, 1, n),
            "range_electroneg": rng.uniform(0, 2, n),
            "avg_atomic_number": rng.uniform(5, 60, n),
            "total_electrons": rng.uniform(10, 200, n),
            "spacegroup_num": rng.integers(1, 230, n),
            "crystal_system": ["Cubic"] * n,
        }
    )
    y = pd.Series(rng.normal(size=n))
    return X, y


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_pipeline_fits_predicts_on_small_data(name):
    params = load_params()
    X, y = _toy_data()
    pipe = build_pipeline(MODEL_REGISTRY[name], params["features"], 42)
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert preds.shape == (50,)
    assert np.isfinite(preds).all()


def test_split_is_disjoint_and_deterministic():
    """train.py and evaluate.py must see exactly complementary rows."""
    train_cfg = load_params()["train"]
    X, y = _toy_data(n=100)
    X_tr, X_te, _, _ = split_data(X, y, train_cfg)
    X_tr2, X_te2, _, _ = split_data(X, y, train_cfg)
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert len(X_tr) + len(X_te) == len(X)
    assert len(X_te) == int(round(train_cfg["test_size"] * len(X)))
    assert list(X_te.index) == list(X_te2.index)


def test_tuning_returns_params_inside_search_space():
    params = copy.deepcopy(load_params())
    params["train"]["tuning"]["n_trials"] = 3
    X, y = _toy_data(n=60)
    cv = KFold(n_splits=3, shuffle=True, random_state=0)
    best = tune_model("Ridge", X, y, cv, params)
    space = params["train"]["tuning"]["search_space"]["Ridge"]["alpha"]
    assert space["low"] <= best["alpha"] <= space["high"]