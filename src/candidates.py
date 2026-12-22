"""Candidate models and the nested cross-validation that scores them.

model_comparison.ipynb and models.ipynb both import from here, so every model,
its search space, and the way it is scored are defined exactly once.

Two families:
  linear  OLS, ridge, LASSO, elastic net (features standardized first)
  trees   decision tree, random forest, extra trees, gradient boosting, XGBoost

Every model with settings is tuned by an inner search whose folds are whole
countries, on the training rows it is given and nothing else. nested_cv() calls
that inside every outer fold, so the countries a model is scored on never
influenced its settings (Neunhoeffer & Sternberg 2019).
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

RANDOM_STATE = 42
CV_REPEATS, CV_FOLDS = 3, 5
SCORING = "neg_root_mean_squared_error"
SEARCH_TREES, FINAL_TREES = 300, 1000   # forests: trees while searching / in the final fit
N_DRAWS = 30                            # boosting: random draws from its search space

# model name -> family, in display order
CANDIDATES = {
    "OLS": "linear",
    "ridge": "linear",
    "LASSO": "linear",
    "elastic net": "linear",
    "decision tree": "trees",
    "random forest": "trees",
    "extra trees": "trees",
    "gradient boosting": "trees",
    "XGBoost": "trees",
}

# random forest grid, the same one tuning.ipynb searches
FOREST_GRID = {
    "max_features": [0.2, 0.33, 0.5, 1.0],
    "min_samples_leaf": [1, 2, 5, 10],
    "max_samples": [None, 0.7],
}
# extra trees don't bootstrap, so no max_samples
EXTRA_TREES_GRID = {k: v for k, v in FOREST_GRID.items() if k != "max_samples"}
DECISION_TREE_GRID = {
    "max_depth": [2, 3, 4, 6, 8, None],
    "min_samples_leaf": [1, 5, 10, 20, 50],
}
# boosting has too many settings for a full grid. shallow trees, a slow
# learning rate, subsampling and penalties are all in the spaces, which is what
# keeps boosting from overfitting ~800 rows
GRADIENT_BOOSTING_SPACE = {
    "learning_rate": [0.01, 0.03, 0.1],
    "max_iter": [200, 500, 1000],
    "max_depth": [2, 3, 4, None],
    "min_samples_leaf": [5, 10, 20, 50],
    "l2_regularization": [0, 1, 10],
    "max_features": [0.3, 0.5, 1.0],
}
XGBOOST_SPACE = {
    "n_estimators": [200, 500, 1000],
    "learning_rate": [0.01, 0.03, 0.1],
    "max_depth": [2, 3, 4, 6],
    "min_child_weight": [1, 5, 10],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.3, 0.5, 0.8, 1.0],
    "reg_lambda": [1, 5, 10],
}


def _search(estimator, space, X, y, groups, draws=None):
    """Grid search (or `draws` random draws) with inner folds grouped by country."""
    if draws:
        search = RandomizedSearchCV(estimator, space, n_iter=draws, cv=GroupKFold(CV_FOLDS),
                                    scoring=SCORING, random_state=RANDOM_STATE, n_jobs=-1)
    else:
        search = GridSearchCV(estimator, space, cv=GroupKFold(CV_FOLDS),
                              scoring=SCORING, n_jobs=-1)
    return search.fit(X, y, groups=groups)


def _linear(estimator, space, X, y, groups):
    """Tune a penalized linear model on standardized features."""
    pipe = make_pipeline(StandardScaler(), estimator)
    step = pipe.steps[-1][0]
    # at the smallest penalties LASSO and elastic net are nearly OLS and can
    # stop just short of their convergence tolerance; that is harmless here
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        search = _search(pipe, {f"{step}__{k}": v for k, v in space.items()}, X, y, groups)
    return search.best_estimator_, {k.split("__", 1)[1]: v for k, v in search.best_params_.items()}


def _forest(cls, grid, X, y, groups):
    """Search with fewer trees, then refit the winning settings with more."""
    search = _search(cls(n_estimators=SEARCH_TREES, random_state=RANDOM_STATE, n_jobs=1),
                     grid, X, y, groups)
    forest = cls(n_estimators=FINAL_TREES, random_state=RANDOM_STATE, n_jobs=-1,
                 **search.best_params_)
    return forest.fit(X, y), search.best_params_


def fit_tuned(name, X, y, groups):
    """Fit model `name` on these rows, tuning its settings (if it has any) on
    these rows only. Returns the fitted model and the settings chosen."""
    if name == "baseline":
        return DummyRegressor(strategy="mean").fit(X, y), {}
    if name == "OLS":
        return make_pipeline(StandardScaler(), LinearRegression()).fit(X, y), {}
    if name == "ridge":
        return _linear(Ridge(), {"alpha": list(np.logspace(-3, 4, 15))}, X, y, groups)

    # LASSO and elastic net penalties scale with the target's spread: union
    # density is 0-100, the democracy index 0-1. at alpha = sd(y) LASSO keeps
    # (almost) nothing; at 1e-4 x sd(y) it is close to OLS
    alphas = list(y.std() * np.logspace(-4, 0, 17))
    if name == "LASSO":
        return _linear(Lasso(max_iter=100_000), {"alpha": alphas}, X, y, groups)
    if name == "elastic net":
        return _linear(ElasticNet(max_iter=100_000),
                       {"alpha": alphas, "l1_ratio": [0.2, 0.5, 0.8]}, X, y, groups)

    if name == "decision tree":
        search = _search(DecisionTreeRegressor(random_state=RANDOM_STATE),
                         DECISION_TREE_GRID, X, y, groups)
        return search.best_estimator_, search.best_params_
    if name == "random forest":
        return _forest(RandomForestRegressor, FOREST_GRID, X, y, groups)
    if name == "extra trees":
        return _forest(ExtraTreesRegressor, EXTRA_TREES_GRID, X, y, groups)
    if name == "gradient boosting":
        search = _search(HistGradientBoostingRegressor(early_stopping=False,
                                                       random_state=RANDOM_STATE),
                         GRADIENT_BOOSTING_SPACE, X, y, groups, draws=N_DRAWS)
        return search.best_estimator_, search.best_params_
    if name == "XGBoost":
        search = _search(XGBRegressor(tree_method="hist", random_state=RANDOM_STATE, n_jobs=1),
                         XGBOOST_SPACE, X, y, groups, draws=N_DRAWS)
        return search.best_estimator_, search.best_params_
    raise ValueError(f"unknown model: {name!r}")


def _settings_key(params):
    """Chosen settings as a short, sortable string (floats to 4 significant digits)."""
    short = {k: float(f"{v:.4g}") if isinstance(v, float) else v for k, v in params.items()}
    return json.dumps(short, sort_keys=True, default=str)


def _features_used(model):
    """Non-zero coefficients of a linear pipeline (LASSO drops features); None otherwise."""
    if isinstance(model, Pipeline) and hasattr(model[-1], "coef_"):
        return int(np.sum(model[-1].coef_ != 0))
    return None


def nested_cv(X, y, groups, models, explain=(), progress=False):
    """Score `models` with nested, grouped cross-validation.

    Outer loop: 5 folds of whole countries, repeated with the countries
    reshuffled (seeds 0, 1, 2), so every country is tested once per repeat. A
    single train/test split would rest on 20 test countries, which is far too
    few -- the same model scored anywhere from -2.06 to 0.50 depending on the
    draw. Every model sees the same folds, so comparisons are paired.

    Inner loop: fit_tuned() tunes each model on the outer fold's training
    countries only.

    Out-of-fold predictions are pooled and scored once per repeat -- averaging
    each fold's R2 instead is dragged down by folds with little spread to
    explain.

    Returns
      scores       one row per model and repeat: RMSE, MAE, R2
      importances  for each model in `explain`, permutation importances (RMSE
                   lost when a feature is shuffled) on the held-out countries,
                   one row per outer fold
      settings     one row per model and outer fold: the settings chosen, and
                   the number of features a linear model kept
    """
    rows, chosen = [], []
    importances = {name: [] for name in explain}
    for seed in range(CV_REPEATS):
        oof = {name: np.zeros(len(y)) for name in models}
        cv = GroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
            X_tr, y_tr, X_te, y_te = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
            for name in models:
                model, params = fit_tuned(name, X_tr, y_tr, groups.iloc[tr])
                oof[name][te] = model.predict(X_te)
                chosen.append({"model": name, "seed": seed, "fold": fold,
                               "settings": _settings_key(params),
                               "features_used": _features_used(model)})
                if name in importances:
                    # same shuffles for every model, so their importances compare
                    r = permutation_importance(model, X_te, y_te, n_repeats=10, scoring=SCORING,
                                               random_state=0, n_jobs=-1)
                    importances[name].append(pd.Series(r.importances_mean, index=X.columns))
        if progress:
            print(f"  repeat {seed + 1} of {CV_REPEATS} done", flush=True)

        for name in models:
            rows.append({"model": name, "seed": seed,
                         "RMSE": root_mean_squared_error(y, oof[name]),
                         "MAE": mean_absolute_error(y, oof[name]),
                         "R2": r2_score(y, oof[name])})

    return (pd.DataFrame(rows),
            {name: pd.DataFrame(imp) for name, imp in importances.items()},
            pd.DataFrame(chosen))


def score_table(scores):
    """Mean and sd across repeats of each metric, models in the order scored."""
    order = list(dict.fromkeys(scores["model"]))
    return (scores.groupby("model")[["RMSE", "MAE", "R2"]]
            .agg(["mean", "std"])
            .reindex(order))
