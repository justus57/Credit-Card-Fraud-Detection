"""Model pipelines, class balancing, leak-free CV, cost-based thresholds and metrics."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from .data import scale_cols

SAMPLING = ("none", "under", "over")
DEFAULT_REVIEW_COST = 5.0


def resample(X, y, method, seed=42):
    """'none' (use class weights), 'under' or 'over'. Apply to training data only."""
    if method not in SAMPLING:
        raise ValueError(f"sampling must be one of {SAMPLING}")
    if method == "none":
        return X, y
    data = pd.concat([X, y.rename("Class")], axis=1)
    fraud, genuine = data[data.Class == 1], data[data.Class == 0]
    if method == "under":
        genuine = genuine.sample(len(fraud), random_state=seed)
    else:
        fraud = fraud.sample(len(genuine), replace=True, random_state=seed)
    out = pd.concat([fraud, genuine]).sample(frac=1, random_state=seed)
    return out.drop(columns="Class"), out["Class"]


def pipeline(model, features):
    """RobustScaler on Time/Amount (V1..V28 are already PCA-scaled), then the model."""
    pre = ColumnTransformer([("robust", RobustScaler(), scale_cols(features))],
                            remainder="passthrough")
    return Pipeline([("scale", pre), ("model", model)])


def models(sampling="none", seed=42):
    w = "balanced" if sampling == "none" else None
    m = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight=w),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=seed,
            class_weight="balanced_subsample" if w else None),
        "GradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, class_weight=w, random_state=seed),
    }
    if sampling == "under":  # SVC / KNN are only practical on the small undersampled set
        m["SVM"] = SVC(probability=True, random_state=seed)
        m["KNN"] = KNeighborsClassifier()
    return m


def cross_val(model, features, X, y, sampling, n_splits=5, seed=42):
    """Resample *inside* each fold so duplicated fraud rows never reach the validation fold."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    ap, rec = [], []
    for tr, va in cv.split(X, y):
        X_f, y_f = resample(X.iloc[tr], y.iloc[tr], sampling, seed)
        p = pipeline(clone(model), features).fit(X_f, y_f).predict_proba(X.iloc[va])[:, 1]
        ap.append(average_precision_score(y.iloc[va], p))
        rec.append(recall_score(y.iloc[va], p >= 0.5))
    return float(np.mean(ap)), float(np.mean(rec))


def cost(y, pred, amount, review_cost=DEFAULT_REVIEW_COST):
    """Money lost: each missed fraud costs its amount, each false alarm costs a review."""
    y, pred, amount = np.asarray(y), np.asarray(pred), np.asarray(amount)
    return float(amount[(y == 1) & (pred == 0)].sum()
                 + review_cost * ((y == 0) & (pred == 1)).sum())


def best_threshold(y, proba, amount, review_cost=DEFAULT_REVIEW_COST):
    """Threshold that minimises cost (pick it on validation data, never test)."""
    proba = np.asarray(proba)
    grid = np.unique(np.round(proba, 4))
    if len(grid) > 500:
        grid = np.quantile(proba, np.linspace(0, 1, 500))
    costs = [cost(y, proba >= t, amount, review_cost) for t in grid]
    return float(grid[int(np.argmin(costs))])


def score(y, proba, threshold, amount, review_cost=DEFAULT_REVIEW_COST):
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {"pr_auc": float(average_precision_score(y, proba)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred)),
            "roc_auc": float(roc_auc_score(y, proba)),
            "accuracy": float(accuracy_score(y, pred)),
            "threshold": float(threshold),
            "cost": cost(y, pred, amount, review_cost)}
