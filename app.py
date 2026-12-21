"""Streamlit UI for Credit Card Fraud Detection.

Run:  streamlit run app.py
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from fraud.config import get_settings
from fraud.data import V_COLS, feature_cols, fetch_openml, split, validate
from fraud.modeling import best_threshold, models, pipeline, resample, score
from fraud.registry import ArtifactError, load_bundle

SETTINGS = get_settings()
REVIEW_COST, SEED = SETTINGS.review_cost, SETTINGS.seed

st.set_page_config(page_title="Fraud Detection", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detection")


# ------------------------------------------------------------ data
@st.cache_data(show_spinner="Downloading dataset from OpenML (first run only)…")
def load_openml():
    return fetch_openml()


@st.cache_data(show_spinner="Loading data…")
def load(src):
    df = load_openml() if isinstance(src, str) and not os.path.exists(src) else pd.read_csv(src)
    return validate(df)


@st.cache_resource
def production_model():
    """Saved model from `python -m fraud.train`, if one exists."""
    try:
        return load_bundle(SETTINGS.model_dir)
    except ArtifactError:
        return None


PROD = production_model()

SAMPLING = {"none": "Class weights (all data)", "under": "Undersampling",
            "over": "Oversampling"}

with st.sidebar:
    st.header("Data")
    up = st.file_uploader("Upload creditcard.csv", type="csv")
    path = st.text_input("…or path on disk", "creditcard.csv",
                         help="If this file doesn't exist, the dataset is downloaded from OpenML.")
    st.header("Training")
    sampling = st.radio("Class balancing", list(SAMPLING), format_func=SAMPLING.get,
                        help="Resampling is applied to the training split only; validation "
                             "and test keep the real fraud rate.")
    available = list(models(sampling))
    chosen = st.multiselect("Models", available, default=available)
    auto_t = st.checkbox("Use cost-optimal threshold from validation set", value=True,
                         help=f"Picks the threshold that minimises missed-fraud amount + "
                              f"${REVIEW_COST:.0f} per false alarm on the validation split.")
    threshold = st.slider("Manual fraud probability threshold", 0.01, 0.99, 0.5, 0.01,
                          disabled=auto_t)

try:
    df = load(up if up is not None else path)
except Exception as e:  # noqa: BLE001
    st.info("Upload the Kaggle **creditcard.csv** dataset (or give its path) in the sidebar "
            "to begin.")
    st.caption(f"({e})")
    st.stop()

FEATURES = feature_cols(df)
if "Time" not in FEATURES:
    st.caption("ℹ️ This dataset has no `Time` column; models use V1–V28 and Amount.")
with st.sidebar:
    st.header("Production model")
    if PROD is None:
        st.caption("None saved. Run `python -m fraud.train` to create one.")
    else:
        m = PROD.metadata.get("metrics", {}).get("test", {})
        st.caption(f"v{PROD.version} · {PROD.metadata.get('model')} · "
                   f"test PR-AUC {m.get('pr_auc', float('nan')):.3f} · "
                   f"threshold {PROD.threshold:.3f}")

tab_eda, tab_train, tab_predict, tab_outlier = st.tabs(
    ["📊 Explore", "🧠 Train & compare", "🔍 Predict", "🚨 Outliers"])

# ------------------------------------------------------------ EDA
with tab_eda:
    n_fraud = int(df.Class.sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", f"{len(df):,}")
    c2.metric("Frauds", f"{n_fraud:,}")
    c3.metric("Fraud rate", f"{n_fraud / len(df):.3%}")
    c4.metric("Missing values", int(df.isnull().sum().sum()))

    left, right = st.columns(2)
    left.plotly_chart(px.histogram(df, x="Amount", color=df.Class.map({0: "genuine", 1: "fraud"}),
                                   nbins=100, log_y=True, title="Amount by class",
                                   labels={"color": "class"}), width="stretch")
    corr = df.corr(numeric_only=True)["Class"].drop("Class").sort_values()
    right.plotly_chart(px.bar(corr, orientation="h", title="Correlation with fraud",
                              labels={"value": "correlation", "index": ""}),
                       width="stretch")

    feat = st.selectbox("Compare a feature between classes", FEATURES,
                        index=FEATURES.index(corr.abs().idxmax()))
    sample = pd.concat([df[df.Class == 1], df[df.Class == 0].sample(
        min(20000, (df.Class == 0).sum()), random_state=SEED)])
    st.plotly_chart(px.box(sample, x=sample.Class.map({0: "genuine", 1: "fraud"}), y=feat,
                           title=f"{feat} by class (genuine sampled to 20k)",
                           labels={"x": "class"}), width="stretch")
    q1, q3 = df[feat].quantile([0.25, 0.75])
    st.caption(f"Interquartile range of {feat}: {q3 - q1:.3f}")


# ------------------------------------------------------------ training
@st.cache_resource(show_spinner="Training models… (oversampling can take a few minutes)")
def train(df, sampling, chosen):
    X_tr, X_val, X_te, y_tr, y_val, y_te = split(df)
    X_s, y_s = resample(X_tr, y_tr, sampling)
    fitted, thresholds, probas = {}, {}, {}
    for name, m in models(sampling).items():
        if name in chosen:
            fitted[name] = pipeline(m, list(X_tr.columns)).fit(X_s, y_s)
            thresholds[name] = best_threshold(
                y_val, fitted[name].predict_proba(X_val)[:, 1], X_val["Amount"])
            probas[name] = fitted[name].predict_proba(X_te)[:, 1]
    return fitted, thresholds, probas, X_tr, X_te, y_te


with tab_train:
    if not chosen:
        st.warning("Pick at least one model in the sidebar.")
        st.stop()
    if st.button("Train models", type="primary") or "trained" in st.session_state:
        st.session_state.trained = True
        fitted, thresholds, probas, X_tr, X_te, y_te = train(df, sampling, tuple(chosen))
        used = {n: (thresholds[n] if auto_t else threshold) for n in probas}

        res = pd.DataFrame([{"model": n, **score(y_te, p, used[n], X_te["Amount"])}
                            for n, p in probas.items()]).sort_values("pr_auc", ascending=False)
        best = res.iloc[0]
        st.success(f"Best by PR-AUC: **{best.model}** — PR-AUC {best.pr_auc:.3f}, "
                   f"precision {best.precision:.3f}, recall {best.recall:.3f}, "
                   f"fraud cost ${best.cost:,.0f} on the test set")
        st.dataframe(res.style.format(precision=4).format({"cost": "${:,.0f}"})
                     .highlight_max(subset=["pr_auc", "precision", "recall"], color="#c8e6c9")
                     .highlight_min(subset=["cost"], color="#c8e6c9"),
                     hide_index=True, width="stretch")
        st.caption("Ranked by PR-AUC. Accuracy and ROC-AUC look excellent for almost any model "
                   "at a 0.17% fraud rate. Cost = missed fraud amount + "
                   f"${REVIEW_COST:.0f} per false alarm.")

        left, right = st.columns(2)
        pr = go.Figure()
        for name, p in probas.items():
            prec, rec, _ = precision_recall_curve(y_te, p)
            pr.add_scatter(x=rec, y=prec, name=name, mode="lines")
        pr.update_layout(title="Precision-recall curves (test set)", xaxis_title="Recall",
                         yaxis_title="Precision")
        left.plotly_chart(pr, width="stretch")

        names = list(res.model)
        pick = right.selectbox("Confusion matrix for", names)
        cm = confusion_matrix(y_te, (probas[pick] >= used[pick]).astype(int))
        right.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                                     x=["genuine", "fraud"], y=["genuine", "fraud"],
                                     labels=dict(x="Predicted", y="Actual"),
                                     title=f"{pick} @ threshold {used[pick]:.3f}"),
                           width="stretch")
        st.session_state.update(fitted=fitted, used=used, best=best.model, X_tr=X_tr,
                                X_te=X_te, y_te=y_te)
    else:
        st.info("Choose settings in the sidebar, then click **Train models**.")

# ------------------------------------------------------------ predict
@st.cache_data
def test_split(df):
    _, _, X_te, _, _, y_te = split(df, SEED)
    return X_te, y_te


with tab_predict:
    # name -> (score function returning fraud probabilities, threshold, features)
    candidates = {}
    if PROD is not None and set(PROD.features) <= set(df.columns):
        candidates[f"Production v{PROD.version} ({PROD.metadata.get('model')})"] = (
            PROD.predict_proba, PROD.threshold, PROD.features)
    for name, m in st.session_state.get("fitted", {}).items():
        candidates[f"{name} (this session)"] = (
            lambda X, m=m: m.predict_proba(X[FEATURES])[:, 1],
            st.session_state.used[name], FEATURES)
    if not candidates:
        st.info("No model yet: train one in the 🧠 tab, or run `python -m fraud.train` to "
                "create a production model.")
    else:
        model_name = st.selectbox("Model", list(candidates))
        predict_proba, t, feats = candidates[model_name]
        st.caption(f"Decision threshold: {t:.3f}")

        st.subheader("Single transaction (from the held-out test set)")
        X_te, y_te = test_split(df)
        if st.button("🎲 Load a random test transaction") or "row_idx" not in st.session_state:
            pool = y_te[y_te == 1] if np.random.rand() < 0.5 else y_te[y_te == 0]
            st.session_state.row_idx = pool.sample(1).index[0]
        row = X_te.loc[st.session_state.row_idx]
        c1, c2 = st.columns(2)
        amount = c1.number_input("Amount", value=float(row.Amount), min_value=0.0)
        extra = {}
        if "Time" in feats:
            extra["Time"] = c2.number_input("Time (seconds since first transaction)",
                                            value=float(row.Time))
        with st.expander("PCA features V1–V28"):
            cols = st.columns(4)
            vals = {f: cols[i % 4].number_input(f, value=float(row[f]), format="%.4f")
                    for i, f in enumerate(V_COLS)}
        p = float(predict_proba(pd.DataFrame([{**extra, **vals, "Amount": amount}]))[0])
        verdict = "🚨 FRAUD" if p >= t else "✅ Genuine"
        st.metric(f"Prediction ({model_name})", verdict, f"fraud probability {p:.1%}",
                  delta_color="inverse" if p >= t else "normal")
        st.caption(f"Actual label of the loaded transaction: "
                   f"{'fraud' if y_te.loc[st.session_state.row_idx] == 1 else 'genuine'} "
                   "(if you haven't edited it).")

        st.subheader("Batch scoring")
        batch = st.file_uploader("CSV of transactions (V1–V28, Amount"
                                 + (", Time" if "Time" in feats else "") + ")",
                                 type="csv", key="batch")
        if batch is not None:
            bdf = pd.read_csv(batch)
            missing = set(feats) - set(bdf.columns)
            if missing:
                st.error(f"CSV is missing columns: {sorted(missing)}")
            else:
                bdf["fraud_probability"] = predict_proba(bdf)
                bdf["prediction"] = np.where(bdf.fraud_probability >= t, "fraud", "genuine")
                st.write(f"{(bdf.prediction == 'fraud').sum():,} of {len(bdf):,} flagged as fraud")
                st.dataframe(bdf.sort_values("fraud_probability", ascending=False),
                             width="stretch")
                st.download_button("Download results", bdf.to_csv(index=False),
                                   "scored_transactions.csv", "text/csv")

# ------------------------------------------------------------ outliers
with tab_outlier:
    st.write("Treat fraud as an **anomaly**: Isolation Forest is fitted on the training split "
             "without labels, then its anomalies on the held-out test split are compared with "
             "the real fraud labels.")
    if "X_tr" not in st.session_state:
        st.info("Train models first (🧠 tab) so the same train/test split is used.")
    elif st.button("Run Isolation Forest"):
        X_tr, X_te, y_te = st.session_state.X_tr, st.session_state.X_te, st.session_state.y_te
        with st.spinner("Fitting…"):
            iso = IsolationForest(n_estimators=200, contamination=df.Class.mean(),
                                  random_state=SEED, n_jobs=-1).fit(X_tr)
            pred = (iso.predict(X_te) == -1).astype(int)
            ap = average_precision_score(y_te, -iso.score_samples(X_te))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Flagged as anomaly", f"{pred.sum():,}")
        c2.metric("Recall", f"{recall_score(y_te, pred):.3f}")
        c3.metric("Precision", f"{precision_score(y_te, pred, zero_division=0):.3f}")
        c4.metric("PR-AUC", f"{ap:.3f}")
        st.plotly_chart(px.imshow(confusion_matrix(y_te, pred), text_auto=True,
                                  x=["normal", "anomaly"], y=["genuine", "fraud"],
                                  color_continuous_scale="Reds",
                                  labels=dict(x="Isolation Forest", y="Actual")),
                        width="stretch")
