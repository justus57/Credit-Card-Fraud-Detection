"""Credit Card Fraud Detection.

Pipeline: EDA -> scaling -> train/test split -> under/oversampling (train only)
-> Logistic Regression, Random Forest, SVM, KNN, K-Means with cross-validation
-> hyperparameter tuning (GridSearchCV on undersampled, RandomizedSearchCV on
oversampled) -> Recall / Precision / Accuracy / ROC-AUC / confusion matrix
-> outlier (anomaly) detection with IQR and Isolation Forest.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (creditcard.csv)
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
from scipy.stats import randint, uniform
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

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
    print(df[["Time", "Amount"]].describe().T)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x="Class", data=df, ax=ax)
    ax.set_title("Class distribution (0 = genuine, 1 = fraud)")
    save(fig, "class_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df["Amount"], bins=100, ax=axes[0]).set_title("Amount")
    sns.histplot(df["Time"], bins=100, ax=axes[1]).set_title("Time")
    save(fig, "amount_time_distribution.png")

    # Which PCA features separate the classes? Compare class-conditional densities.
    features = [f"V{i}" for i in range(1, 29)]
    fig, axes = plt.subplots(7, 4, figsize=(18, 24))
    for ax, f in zip(axes.ravel(), features):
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

    # Boxplots + IQR for the strongest features
    top = corr.abs().sort_values(ascending=False).index[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, f in zip(axes.ravel(), top):
        sns.boxplot(x="Class", y=f, data=df, ax=ax).set_title(f"{f} vs Class")
        q1, q3 = df[f].quantile([0.25, 0.75])
        print(f"{f}: IQR = {q3 - q1:.3f}")
    save(fig, "boxplots_top_features.png")
    return list(top)


# ---------------------------------------------------------------- Prep
def prepare(df):
    df = df.copy()
    # V1..V28 are already PCA-scaled; RobustScaler handles Amount's outliers.
    df[["Amount", "Time"]] = RobustScaler().fit_transform(df[["Amount", "Time"]])
    X, y = df.drop("Class", axis=1), df["Class"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def resample(X, y, method):
    """Random under/oversampling using pd.concat (no deprecated DataFrame.append)."""
    data = pd.concat([X, y], axis=1)
    fraud, genuine = data[data.Class == 1], data[data.Class == 0]
    if method == "under":
        genuine = genuine.sample(len(fraud), random_state=SEED)
    else:
        fraud = fraud.sample(len(genuine), replace=True, random_state=SEED)
    out = pd.concat([fraud, genuine]).sample(frac=1, random_state=SEED)
    return out.drop("Class", axis=1), out["Class"]


# ---------------------------------------------------------------- Models
def models(oversampled=False):
    m = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
        "KNN": KNeighborsClassifier(),
    }
    if not oversampled:  # SVC is O(n^2); only practical on the small undersampled set
        m["SVM"] = SVC(probability=True, random_state=SEED)
    return m


def evaluate(name, model, X_test, y_test, results, tag):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else pred
    row = {"sampling": tag, "model": name,
           "accuracy": accuracy_score(y_test, pred),
           "precision": precision_score(y_test, pred, zero_division=0),
           "recall": recall_score(y_test, pred),
           "roc_auc": roc_auc_score(y_test, proba)}
    results.append(row)
    print(f"\n[{tag}] {name}\n", classification_report(y_test, pred, digits=4))

    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["genuine", "fraud"], yticklabels=["genuine", "fraud"])
    ax.set(title=f"{name} ({tag})", xlabel="Predicted", ylabel="Actual")
    save(fig, f"cm_{tag}_{name}.png")
    return roc_curve(y_test, proba)


def run_sampling(tag, X_tr, y_tr, X_test, y_test, results):
    X_s, y_s = resample(X_tr, y_tr, tag)
    print(f"\n===== {tag.upper()}SAMPLING: train size {len(y_s)}, "
          f"class counts {y_s.value_counts().to_dict()} =====")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oversampled = tag == "over"
    if oversampled and len(y_s) > 60000:  # keep CV tractable on ~450k rows
        X_cv, _, y_cv, _ = train_test_split(X_s, y_s, train_size=60000,
                                            stratify=y_s, random_state=SEED)
    else:
        X_cv, y_cv = X_s, y_s

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in models(oversampled).items():
        cvs = cross_validate(model, X_cv, y_cv, cv=cv, scoring=["accuracy", "recall"], n_jobs=-1)
        print(f"{name:20s} CV accuracy {cvs['test_accuracy'].mean():.4f}  "
              f"CV recall {cvs['test_recall'].mean():.4f}")
        model.fit(X_s, y_s)
        fpr, tpr, _ = evaluate(name, model, X_test, y_test, results, tag)
        ax.plot(fpr, tpr, label=name)

    # K-Means (unsupervised, k=2): map each cluster to its majority class
    km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(X_s)
    mapping = pd.Series(y_s.values).groupby(km.labels_).agg(lambda s: s.mode()[0]).to_dict()
    pred = np.vectorize(mapping.get)(km.predict(X_test))
    results.append({"sampling": tag, "model": "KMeans",
                    "accuracy": accuracy_score(y_test, pred),
                    "precision": precision_score(y_test, pred, zero_division=0),
                    "recall": recall_score(y_test, pred),
                    "roc_auc": roc_auc_score(y_test, pred)})

    # Hyperparameter tuning: Grid (under) vs Randomized (over), optimise recall
    if not oversampled:
        search = GridSearchCV(LogisticRegression(max_iter=1000, solver="liblinear"),
                              {"C": [0.001, 0.01, 0.1, 1, 10, 100], "penalty": ["l1", "l2"]},
                              scoring="recall", cv=cv, n_jobs=-1)
        search.fit(X_s, y_s)
    else:
        search = RandomizedSearchCV(
            RandomForestClassifier(n_jobs=-1, random_state=SEED),
            {"n_estimators": randint(50, 200), "max_depth": randint(4, 20),
             "min_samples_leaf": randint(1, 10), "max_features": uniform(0.1, 0.6)},
            n_iter=8, scoring="recall", cv=3, random_state=SEED, n_jobs=-1)
        search.fit(X_cv, y_cv)
    name = f"Tuned{type(search.best_estimator_).__name__}"
    print(f"\n{name} best params: {search.best_params_}")
    fpr, tpr, _ = evaluate(name, search.best_estimator_, X_test, y_test, results, tag)
    ax.plot(fpr, tpr, "--", label=name)

    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(title=f"ROC curves ({tag}sampling)", xlabel="FPR", ylabel="TPR")
    ax.legend()
    save(fig, f"roc_{tag}sampling.png")


# ---------------------------------------------------------------- Outliers
def outlier_detection(df, top_features, X_test, y_test):
    print("\n===== OUTLIER DETECTION =====")
    genuine = df[df.Class == 0]
    for f in top_features[:3]:
        q1, q3 = genuine[f].quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = ((genuine[f] < lo) | (genuine[f] > hi)).sum()
        print(f"{f}: genuine-class outliers outside [{lo:.2f}, {hi:.2f}] = {n}")

    contamination = df.Class.mean()
    iso = IsolationForest(n_estimators=200, contamination=contamination,
                          random_state=SEED, n_jobs=-1).fit(X_test)
    pred = (iso.predict(X_test) == -1).astype(int)
    print("Isolation Forest (fraud = anomaly) on test set:\n",
          classification_report(y_test, pred, digits=4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="creditcard.csv")
    args = ap.parse_args()
    df = pd.read_csv(args.data)

    top = eda(df)
    X_tr, X_test, y_tr, y_test = prepare(df)
    results = []
    for tag in ("under", "over"):
        run_sampling(tag, X_tr, y_tr, X_test, y_test, results)

    res = pd.DataFrame(results).sort_values(["recall", "precision"], ascending=False)
    res.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False)
    print("\n===== MODEL COMPARISON (test set, original distribution) =====")
    print(res.to_string(index=False, float_format="%.4f"))
    best = res.iloc[0]
    print(f"\nBest by recall: {best.model} ({best.sampling}sampling) "
          f"recall={best.recall:.4f}, precision={best.precision:.4f}")
    print("Note: accuracy is misleading here - predicting 'genuine' always gives ~99.83%.")

    outlier_detection(df, top, X_test, y_test)


if __name__ == "__main__":
    main()
