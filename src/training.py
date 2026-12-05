"""Baseline + early stopping, GridSearch/RandomizedSearch, final refit."""
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import RANDOM_STATE
from .preprocessing import build_preprocessor


def make_xgb(random_state=RANDOM_STATE, **kw) -> XGBClassifier:
    return XGBClassifier(objective="binary:logistic", eval_metric="aucpr",
                         tree_method="hist", n_jobs=-1, random_state=random_state, **kw)


def pos_weight(y) -> float:
    y = np.asarray(y)
    return float((y == 0).sum() / max((y == 1).sum(), 1))


BASELINE = dict(learning_rate=0.05, max_depth=5, min_child_weight=1,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1)


def train_with_early_stopping(params, Xtr, ytr, Xva, yva, max_rounds=3000, patience=50):
    """Fit on train, early-stop on validation. Returns (model, best_iteration)."""
    params = {k: v for k, v in params.items() if k != "n_estimators"}
    m = make_xgb(n_estimators=max_rounds, early_stopping_rounds=patience, **params)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m, int(m.best_iteration)


PARAM_GRID = {
    "n_estimators": [300, 500, 800], "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1], "min_child_weight": [1, 3, 5],
    "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0],
    "gamma": [0, 0.1], "reg_alpha": [0, 0.1], "reg_lambda": [1, 5],
}


def tune(Xtr, ytr, use_risk_score=True, n_iter=40, full_grid=False, cv=5, verbose=1):
    """Hyper-parameter search on the TRAIN partition only.
    The preprocessor lives inside the Pipeline, so encoding is re-fit in every CV fold (no leakage).
    No eval_set / early stopping here (it is applied afterwards on the validation set)."""
    spw = pos_weight(ytr)
    grid = {f"model__{k}": v for k, v in PARAM_GRID.items()}
    grid["model__scale_pos_weight"] = [1.0, spw]
    pipe = Pipeline([("prep", build_preprocessor(use_risk_score)),
                     ("model", make_xgb(scale_pos_weight=spw))])
    skf = StratifiedKFold(cv, shuffle=True, random_state=RANDOM_STATE)
    if full_grid:
        s = GridSearchCV(pipe, grid, scoring="average_precision", cv=skf, refit=False, verbose=verbose)
    else:
        s = RandomizedSearchCV(pipe, grid, n_iter=n_iter, scoring="average_precision", cv=skf,
                               refit=False, random_state=RANDOM_STATE, verbose=verbose)
    s.fit(Xtr, ytr)
    best = {k.replace("model__", ""): v for k, v in s.best_params_.items()}
    return best, float(s.best_score_)
