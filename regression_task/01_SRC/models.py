"""Metrics, baseline, model pipelines and search spaces for the regression task.

Every model has the same outer structure: it takes the feature frame and returns tonnes of CO2e.
Inside, the target is transformed with log1p and converted back with expm1. Preprocessing is part
of the pipeline, so it is fitted on the training folds only.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, mean_absolute_error, median_absolute_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

SEED = 42


# ---------------------------------------------------------------------------
# Metrics (inputs in tonnes)
# ---------------------------------------------------------------------------
def rmsle(y_true, y_pred):
    err = np.log1p(np.clip(np.asarray(y_pred), 0, None)) - np.log1p(np.asarray(y_true))
    return float(np.sqrt(np.mean(err ** 2)))


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.clip(np.asarray(y_pred), 0, None)
    ratio = y_pred / y_true
    return {
        "RMSLE": rmsle(y_true, y_pred),
        "within_x2": np.mean((ratio >= 0.5) & (ratio <= 2)),
        "MAE_t": mean_absolute_error(y_true, y_pred),
        "MedAE_t": median_absolute_error(y_true, y_pred),
        "R2_t": r2_score(y_true, y_pred),
    }


rmsle_scorer = make_scorer(rmsle, greater_is_better=False)


# ---------------------------------------------------------------------------
# Baseline without machine learning
# ---------------------------------------------------------------------------
def baseline_use_intensity(Xa, ya, Xb):
    """Floor area x median intensity of the building's main use type, learnt on (Xa, ya)."""
    gfa_a, gfa_b = np.expm1(Xa["log_GFABuildings"]), np.expm1(Xb["log_GFABuildings"])
    log_int = np.log(ya / gfa_a)
    by_use = log_int.groupby(Xa["LargestPropertyUseType"], observed=True).median()
    li = Xb["LargestPropertyUseType"].map(by_use).astype(float).fillna(log_int.median())
    return (gfa_b * np.exp(li)).to_numpy()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# LightGBM and CatBoost read categories and missing values directly. The others get one-hot
# encoded categories and median-imputed numbers. kNN also needs scaling, because it uses distances.
NATIVE = ("LightGBM", "CatBoost")

MODEL_NAMES = ["kNN", "Decision tree", "Random forest", "AdaBoost", "Gradient boosting",
               "XGBoost", "LightGBM", "CatBoost"]


def _preprocess(num_cols, cat_cols, scale):
    num = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ], verbose_feature_names_out=False)


def _estimator(name, cat_cols):
    """Library defaults, single-threaded: the parallelism is one level up, over folds and candidates."""
    return {
        "kNN": lambda: KNeighborsRegressor(),
        "Decision tree": lambda: DecisionTreeRegressor(random_state=SEED),
        "Random forest": lambda: RandomForestRegressor(random_state=SEED, n_jobs=1),
        "AdaBoost": lambda: AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3, random_state=SEED),
                                              random_state=SEED),
        "Gradient boosting": lambda: GradientBoostingRegressor(random_state=SEED),
        "XGBoost": lambda: XGBRegressor(random_state=SEED, n_jobs=1),
        "LightGBM": lambda: LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1, subsample_freq=1),
        "CatBoost": lambda: CatBoostRegressor(cat_features=list(cat_cols), random_seed=SEED, verbose=0,
                                              thread_count=1, allow_writing_files=False),
    }[name]()


def make_model(name, X, cat_cols, params=None):
    """Full model for one algorithm: preprocessing + estimator + log1p / expm1 of the target."""
    steps = []
    if name not in NATIVE:
        num_cols = [c for c in X.columns if c not in cat_cols]
        steps.append(("prep", _preprocess(num_cols, list(cat_cols), scale=name == "kNN")))
    steps.append(("model", _estimator(name, cat_cols)))
    model = TransformedTargetRegressor(regressor=Pipeline(steps), func=np.log1p, inverse_func=np.expm1)
    return model.set_params(**(params or {}))


_SPACES = {
    "kNN": {
        "n_neighbors": randint(3, 41), "weights": ["uniform", "distance"], "p": [1, 2],
    },
    "Decision tree": {
        "max_depth": randint(4, 16), "min_samples_leaf": randint(3, 41),
        "max_features": uniform(0.3, 0.7), "ccp_alpha": loguniform(1e-5, 1e-2),
    },
    "Random forest": {
        "n_estimators": randint(150, 401), "max_features": uniform(0.15, 0.75),
        "min_samples_leaf": randint(1, 9), "max_depth": [None, 10, 14, 18],
    },
    "AdaBoost": {
        "n_estimators": randint(50, 251), "learning_rate": loguniform(0.01, 1),
        "loss": ["linear", "square", "exponential"],
        "estimator__max_depth": randint(3, 13), "estimator__min_samples_leaf": randint(1, 11),
    },
    "Gradient boosting": {
        "n_estimators": randint(150, 701), "learning_rate": loguniform(0.015, 0.12),
        "max_depth": randint(3, 7), "min_samples_leaf": randint(3, 41),
        "subsample": uniform(0.5, 0.5), "max_features": uniform(0.15, 0.65),
    },
    "XGBoost": {
        "n_estimators": randint(150, 901), "learning_rate": loguniform(0.01, 0.12),
        "max_depth": randint(3, 8), "min_child_weight": randint(1, 21),
        "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.3, 0.7),
        "reg_lambda": loguniform(0.1, 20), "reg_alpha": loguniform(1e-3, 5),
    },
    "LightGBM": {
        "n_estimators": randint(150, 901), "learning_rate": loguniform(0.01, 0.12),
        "num_leaves": randint(6, 48), "max_depth": [-1, 4, 5, 6, 8],
        "min_child_samples": randint(5, 61),
        "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.3, 0.7),
        "reg_lambda": loguniform(1e-2, 30), "reg_alpha": loguniform(1e-3, 5),
        "cat_smooth": loguniform(1, 50), "min_data_per_group": randint(5, 51),
    },
    "CatBoost": {
        "iterations": randint(200, 801), "learning_rate": loguniform(0.02, 0.15),
        "depth": randint(4, 8), "l2_leaf_reg": loguniform(1, 20),
        "random_strength": uniform(0, 3), "bagging_temperature": uniform(0, 1),
    },
}

PREFIX = "regressor__model__"


def search_space(name):
    return {PREFIX + k: v for k, v in _SPACES[name].items()}
