"""Credit Card Fraud Detection.

Pipeline: EDA -> train / validation / test split -> class balancing
(class weights, or under/oversampling applied to training folds only)
-> Logistic Regression, Random Forest, Gradient Boosting, SVM, KNN, K-Means
-> leak-free cross-validation and hyperparameter tuning on PR-AUC
-> decision threshold chosen on the validation set by cost
-> test-set PR-AUC / precision / recall / ROC-AUC / confusion matrix / cost
-> outlier (anomaly) detection with IQR and Isolation Forest.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (creditcard.csv).
The OpenML copy (no Time column) also works.
Usage:   python fraud_detection.py --data creditcard.csv
"""
import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
SEED = 42
OUT = "outputs"
REVIEW_COST = 5.0  # cost of a false alarm (manual review); a missed fraud costs its Amount
V_COLS = [f"V{i}" for i in range(1, 29)]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=110, bbox_inches="tight")
    plt.close(fig)


def feature_cols(df):
    """V1..V28 + Amount, plus Time when the dataset has it (the OpenML copy does not)."""
    return (["Time"] if "Time" in df.columns else []) + V_COLS + ["Amount"]


def scale_cols(features):
    return [c for c in ("Time", "Amount") if c in features]


# ---------------------------------------------------------------- EDA
def eda(df):
    print("Shape:", df.shape, "| missing values:", int(df.isnull().sum().sum()))
    counts = df["Class"].value_counts()
    print(f"Non-fraud: {counts[0]}  Fraud: {counts[1]}  "
          f"({counts[1] / len(df) * 100:.3f}% fraud) -> highly imbalanced")
    raw = scale_cols(df.columns)
    print(df[raw].describe().T)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x="Class", data=df, ax=ax)
    ax.set_title("Class distribution (0 = genuine, 1 = fraud)")
    save(fig, "class_distribution.png")

    fig, axes = plt.subplots(1, len(raw), figsize=(6 * len(raw), 4), squeeze=False)
    for ax, c in zip(axes[0], raw):
        sns.histplot(df[c], bins=100, ax=ax).set_title(c)
    save(fig, "amount_time_distribution.png")

    fig, axes = plt.subplots(7, 4, figsize=(18, 24))
    for ax, f in zip(axes.ravel(), V_COLS):
        sns.kdeplot(df.loc[df.Class == 0, f], ax=ax, label="genuine", fill=True)
        sns.kdeplot(df.loc[df.Class == 1, f], ax=ax, label="fraud", fill=True)
        ax.set_title(f)
    axes[0, 0].legend()
    save(fig, "feature_distributions.png")

    corr = df.corr()["Class"].drop("Class").sort_values()
    print("Most class-correlated features:\n", pd.concat([corr.head(5), corr.tail(5)]))
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(df.corr(), cmap="coolwarm_r", ax=ax)
    save(fig, "correlation_heatmap.png")

    top = corr.abs().sort_values(ascending=False).index[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, f in zip(axes.ravel(), top):
        sns.boxplot(x="Class", y=f, data=df, ax=ax).set_title(f"{f} vs Class")
        q1, q3 = df[f].quantile([0.25, 0.75])
        print(f"{f}: IQR = {q3 - q1:.3f}")
    save(fig, "boxplots_top_features.png")
    return list(top)


# ---------------------------------------------------------------- Prep
def split(df, test_size=0.2, val_size=0.2):
    """Stratified train / validation / test. Validation picks the threshold;
    test is touched only for the final report. Scaling is fitted inside each
    model pipeline on training data, so nothing leaks from val/test."""
    X, y = df[feature_cols(df)], df["Class"]
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=test_size,
                                                stratify=y, random_state=SEED)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp,
                                                test_size=val_size / (1 - test_size),
                                                stratify=y_tmp, random_state=SEED)
    return X_tr, X_val, X_te, y_tr, y_val, y_te


def resample(X, y, method):
    """'none' (use class weights), 'under' or 'over'. Call on training data only."""
    if method == "none":
        return X, y
    data = pd.concat([X, y], axis=1)
    fraud, genuine = data[data.Class == 1], data[data.Class == 0]
    if method == "under":
        genuine = genuine.sample(len(fraud), random_state=SEED)
    else:
        fraud = fraud.sample(len(genuine), replace=True, random_state=SEED)
    out = pd.concat([fraud, genuine]).sample(frac=1, random_state=SEED)
    return out.drop("Class", axis=1), out["Class"]


def pipeline(model, features):
    """Scale Time/Amount with RobustScaler (V1..V28 are already PCA-scaled)."""
    pre = ColumnTransformer([("robust", RobustScaler(), scale_cols(features))],
                            remainder="passthrough")
    return Pipeline([("scale", pre), ("model", model)])


# ---------------------------------------------------------------- Models
def models(sampling="none"):
    w = "balanced" if sampling == "none" else None
    m = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight=w),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED,
            class_weight="balanced_subsample" if w else None),
        "GradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, class_weight=w, random_state=SEED),
    }
    if sampling == "under":  # SVC / KNN only practical on the small undersampled set
        m["SVM"] = SVC(probability=True, random_state=SEED)
        m["KNN"] = KNeighborsClassifier()
    return m


def cross_val(model, features, X, y, sampling, n_splits=5):
    """Resample *inside* each fold so duplicated fraud rows never reach the validation fold."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    ap, rec = [], []
    for tr, va in cv.split(X, y):
        X_f, y_f = resample(X.iloc[tr], y.iloc[tr], sampling)
        p = pipeline(clone(model), features).fit(X_f, y_f).predict_proba(X.iloc[va])[:, 1]
        ap.append(average_precision_score(y.iloc[va], p))
        rec.append(recall_score(y.iloc[va], p >= 0.5))
    return np.mean(ap), np.mean(rec)


def cost(y, pred, amount):
    """Money lost: missed frauds cost their amount, false alarms cost a review."""
    y, pred, amount = np.asarray(y), np.asarray(pred), np.asarray(amount)
    return amount[(y == 1) & (pred == 0)].sum() + REVIEW_COST * ((y == 0) & (pred == 1)).sum()


def best_threshold(y, proba, amount):
    """Threshold that minimises cost on the validation set."""
    grid = np.unique(np.round(proba, 4))
    if len(grid) > 500:
        grid = np.quantile(proba, np.linspace(0, 1, 500))
    costs = [cost(y, proba >= t, amount) for t in grid]
    return float(grid[int(np.argmin(costs))])


def score(y, proba, threshold, amount):
    pred = (proba >= threshold).astype(int)
    return {"pr_auc": average_precision_score(y, proba),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "roc_auc": roc_auc_score(y, proba),
            "accuracy": accuracy_score(y, pred),
            "threshold": threshold,
            "cost": cost(y, pred, amount)}


def evaluate(name, fitted, data, results, tag):
    X_val, y_val, X_te, y_te = data
    t = best_threshold(y_val, fitted.predict_proba(X_val)[:, 1], X_val["Amount"])
    proba = fitted.predict_proba(X_te)[:, 1]
    row = {"sampling": tag, "model": name, **score(y_te, proba, t, X_te["Amount"])}
    results.append(row)
    pred = (proba >= t).astype(int)
    print(f"\n[{tag}] {name}  threshold={t:.4f}  PR-AUC={row['pr_auc']:.4f}  "
          f"cost=${row['cost']:,.0f}\n", classification_report(y_te, pred, digits=4))

    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(confusion_matrix(y_te, pred), annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["genuine", "fraud"], yticklabels=["genuine", "fraud"])
    ax.set(title=f"{name} ({tag})", xlabel="Predicted", ylabel="Actual")
    save(fig, f"cm_{tag}_{name}.png")
    return precision_recall_curve(y_te, proba)


def run_sampling(tag, X_tr, y_tr, data, results):
    features = list(X_tr.columns)
    X_s, y_s = resample(X_tr, y_tr, tag)
    print(f"\n===== SAMPLING={tag}: train size {len(y_s)}, "
          f"class counts {y_s.value_counts().to_dict()} =====")

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in models(tag).items():
        cv_ap, cv_rec = cross_val(model, features, X_tr, y_tr, tag,
                                  n_splits=3 if tag == "over" else 5)
        print(f"{name:20s} CV PR-AUC {cv_ap:.4f}  CV recall@0.5 {cv_rec:.4f}")
        fitted = pipeline(model, features).fit(X_s, y_s)
        prec, rec, _ = evaluate(name, fitted, data, results, tag)
        ax.plot(rec, prec, label=name)

    # K-Means (unsupervised, k=2) as a baseline: map each cluster to its majority class
    if tag == "under":
        km = pipeline(KMeans(n_clusters=2, n_init=10, random_state=SEED), features).fit(X_s)
        labels = km.predict(X_s)
        mapping = pd.Series(y_s.values).groupby(labels).agg(lambda s: s.mode()[0]).to_dict()
        X_te, y_te = data[2], data[3]
        pred = np.vectorize(mapping.get)(km.predict(X_te))
        results.append({"sampling": tag, "model": "KMeans",
                         **score(y_te, pred.astype(float), 0.5, X_te["Amount"])})

    ax.set(title=f"Precision-recall curves (sampling={tag})", xlabel="Recall",
           ylabel="Precision")
    ax.legend()
    save(fig, f"pr_{tag}.png")


def tune(X_tr, y_tr, data, results):
    """Tune gradient boosting on PR-AUC with class weights (no resampling, so no CV leak)."""
    features = list(X_tr.columns)
    search = RandomizedSearchCV(
        pipeline(HistGradientBoostingClassifier(class_weight="balanced",
                                                random_state=SEED), features),
        {"model__learning_rate": loguniform(0.02, 0.2),
         "model__max_leaf_nodes": randint(15, 63),
         "model__min_samples_leaf": randint(20, 200),
         "model__l2_regularization": loguniform(1e-3, 10)},
        n_iter=12, scoring="average_precision",
        cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
        random_state=SEED, n_jobs=-1)
    search.fit(X_tr, y_tr)
    print(f"\nTunedGradientBoosting best params: {search.best_params_} "
          f"(CV PR-AUC {search.best_score_:.4f})")
    evaluate("TunedGradientBoosting", search.best_estimator_, data, results, "none")


# ---------------------------------------------------------------- Outliers
def outlier_detection(df, top_features, X_tr, X_te, y_te):
    print("\n===== OUTLIER DETECTION =====")
    genuine = df[df.Class == 0]
    for f in top_features[:3]:
        q1, q3 = genuine[f].quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = ((genuine[f] < lo) | (genuine[f] > hi)).sum()
        print(f"{f}: genuine-class outliers outside [{lo:.2f}, {hi:.2f}] = {n}")

    # Fit on training data (labels unused), evaluate on the held-out test set
    iso = IsolationForest(n_estimators=200, contamination=df.Class.mean(),
                          random_state=SEED, n_jobs=-1).fit(X_tr)
    pred = (iso.predict(X_te) == -1).astype(int)
    print("Isolation Forest (fraud = anomaly) on test set:\n",
          classification_report(y_te, pred, digits=4))
    print(f"PR-AUC from anomaly score: "
          f"{average_precision_score(y_te, -iso.score_samples(X_te)):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="creditcard.csv")
    ap.add_argument("--skip-eda", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(args.data)

    top = eda(df) if not args.skip_eda else list(
        df.corr()["Class"].drop("Class").abs().sort_values(ascending=False).index[:6])
    X_tr, X_val, X_te, y_tr, y_val, y_te = split(df)
    data = (X_val, y_val, X_te, y_te)
    results = []
    for tag in ("none", "under", "over"):
        run_sampling(tag, X_tr, y_tr, data, results)
    tune(X_tr, y_tr, data, results)

    res = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
    os.makedirs(OUT, exist_ok=True)
    res.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False)
    print("\n===== MODEL COMPARISON (test set, real fraud rate; threshold from validation) =====")
    print(res.to_string(index=False, float_format="%.4f"))
    best = res.iloc[0]
    print(f"\nBest by PR-AUC: {best.model} (sampling={best.sampling}) "
          f"PR-AUC={best.pr_auc:.4f} precision={best.precision:.4f} recall={best.recall:.4f} "
          f"cost=${best.cost:,.0f}")
    print("Note: accuracy and ROC-AUC look excellent for almost any model at a 0.17% fraud "
          "rate; compare models on PR-AUC and cost.")

    outlier_detection(df, top, X_tr, X_te, y_te)


if __name__ == "__main__":
    main()
