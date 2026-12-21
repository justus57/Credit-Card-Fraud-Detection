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
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
)
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
)

from fraud.data import V_COLS, scale_cols, split
from fraud.modeling import best_threshold, cross_val, models, pipeline, resample, score

warnings.filterwarnings("ignore")
SEED = 42
OUT = "outputs"


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=110, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- EDA
def eda(df):
    print("Shape:", df.shape, "| missing values:", int(df.isnull().sum().sum()))
    counts = df["Class"].value_counts()
    print(f"Non-fraud: {counts[0]}  Fraud: {counts[1]}  "
          f"({counts[1] / len(df) * 100:.3f}% fraud) -> highly imbalanced")
    raw = scale_cols(list(df.columns))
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
