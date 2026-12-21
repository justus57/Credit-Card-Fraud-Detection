"""Streamlit UI for Credit Card Fraud Detection.

Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from fraud_detection import SEED, models, resample

st.set_page_config(page_title="Fraud Detection", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detection")
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


# ------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading data…")
def load(src):
    df = pd.read_csv(src)
    missing = set(FEATURES + ["Class"]) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    return df


with st.sidebar:
    st.header("Data")
    up = st.file_uploader("Upload creditcard.csv", type="csv")
    path = st.text_input("…or path on disk", "creditcard.csv")
    st.header("Training")
    sampling = st.radio("Class balancing", ["under", "over"],
                        format_func=lambda s: f"{s.title()}sampling",
                        help="Applied to the training split only; the test set keeps the real fraud rate.")
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    available = list(models(sampling == "over"))
    chosen = st.multiselect("Models", available, default=available)
    threshold = st.slider("Fraud probability threshold", 0.05, 0.95, 0.5, 0.05,
                          help="Lower = catch more fraud (recall) at the cost of more false alarms.")

try:
    df = load(up if up is not None else path)
except Exception as e:  # noqa: BLE001
    st.info("Upload the Kaggle **creditcard.csv** dataset (or give its path) in the sidebar to begin.")
    st.caption(f"({e})")
    st.stop()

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
def train(df, sampling, test_size, chosen):
    X, y = df[FEATURES].copy(), df["Class"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size,
                                              stratify=y, random_state=SEED)
    scaler = RobustScaler().fit(X_tr[["Time", "Amount"]])
    for part in (X_tr, X_te):
        part[["Time", "Amount"]] = scaler.transform(part[["Time", "Amount"]])
    X_s, y_s = resample(X_tr, y_tr, sampling)
    fitted, probas = {}, {}
    for name, m in models(sampling == "over").items():
        if name in chosen:
            fitted[name] = m.fit(X_s, y_s)
            probas[name] = m.predict_proba(X_te)[:, 1]
    return scaler, fitted, probas, X_te, y_te


def scale(scaler, X):
    X = X[FEATURES].copy()
    X[["Time", "Amount"]] = scaler.transform(X[["Time", "Amount"]])
    return X


with tab_train:
    if not chosen:
        st.warning("Pick at least one model in the sidebar.")
        st.stop()
    if st.button("Train models", type="primary") or "trained" in st.session_state:
        st.session_state.trained = True
        scaler, fitted, probas, X_te, y_te = train(df, sampling, test_size, tuple(chosen))

        rows = []
        for name, p in probas.items():
            pred = (p >= threshold).astype(int)
            rows.append({"model": name, "recall": recall_score(y_te, pred),
                         "precision": precision_score(y_te, pred, zero_division=0),
                         "accuracy": accuracy_score(y_te, pred),
                         "roc_auc": roc_auc_score(y_te, p)})
        res = pd.DataFrame(rows).sort_values(["recall", "precision"], ascending=False)
        best = res.iloc[0].model
        st.success(f"Best by recall: **{best}** — recall {res.iloc[0].recall:.3f}, "
                   f"precision {res.iloc[0].precision:.3f}")
        st.dataframe(res.style.format(precision=4).highlight_max(
            subset=["recall", "precision", "roc_auc"], color="#c8e6c9"),
            hide_index=True, width="stretch")
        st.caption("Accuracy is misleading here: always predicting 'genuine' scores ~99.8%. "
                   "Judge by recall and precision.")

        left, right = st.columns(2)
        roc = go.Figure()
        for name, p in probas.items():
            fpr, tpr, _ = roc_curve(y_te, p)
            roc.add_scatter(x=fpr, y=tpr, name=name, mode="lines")
        roc.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color="grey"), showlegend=False)
        roc.update_layout(title="ROC curves", xaxis_title="False positive rate",
                          yaxis_title="True positive rate")
        left.plotly_chart(roc, width="stretch")

        pick = right.selectbox("Confusion matrix for", list(probas), index=list(probas).index(best))
        cm = confusion_matrix(y_te, (probas[pick] >= threshold).astype(int))
        right.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                                     x=["genuine", "fraud"], y=["genuine", "fraud"],
                                     labels=dict(x="Predicted", y="Actual"),
                                     title=f"{pick} @ threshold {threshold}"),
                           width="stretch")
        st.session_state.update(scaler=scaler, fitted=fitted, best=best)
    else:
        st.info("Choose settings in the sidebar, then click **Train models**.")

# ------------------------------------------------------------ predict
with tab_predict:
    if "fitted" not in st.session_state:
        st.info("Train models first (🧠 tab).")
    else:
        fitted, scaler = st.session_state.fitted, st.session_state.scaler
        model_name = st.selectbox("Model", list(fitted),
                                  index=list(fitted).index(st.session_state.best))
        model = fitted[model_name]

        st.subheader("Single transaction")
        if st.button("🎲 Load a random transaction") or "row" not in st.session_state:
            fraud_bias = df[df.Class == 1] if np.random.rand() < 0.5 else df[df.Class == 0]
            st.session_state.row = fraud_bias.sample(1).iloc[0]
        row = st.session_state.row
        c1, c2 = st.columns(2)
        amount = c1.number_input("Amount", value=float(row.Amount), min_value=0.0)
        time = c2.number_input("Time (seconds since first transaction)", value=float(row.Time))
        with st.expander("PCA features V1–V28"):
            cols = st.columns(4)
            vals = {f"V{i}": cols[(i - 1) % 4].number_input(f"V{i}", value=float(row[f'V{i}']),
                                                             format="%.4f")
                    for i in range(1, 29)}
        tx = pd.DataFrame([{"Time": time, "Amount": amount, **vals}])
        p = model.predict_proba(scale(scaler, tx))[0, 1]
        verdict = "🚨 FRAUD" if p >= threshold else "✅ Genuine"
        st.metric(f"Prediction ({model_name})", verdict, f"fraud probability {p:.1%}",
                  delta_color="inverse" if p >= threshold else "normal")
        st.caption(f"Actual label of the loaded transaction: "
                   f"{'fraud' if row.Class == 1 else 'genuine'} (if you haven't edited it).")

        st.subheader("Batch scoring")
        batch = st.file_uploader("CSV of transactions (Time, V1–V28, Amount)", type="csv",
                                 key="batch")
        if batch is not None:
            bdf = pd.read_csv(batch)
            bdf["fraud_probability"] = model.predict_proba(scale(scaler, bdf))[:, 1]
            bdf["prediction"] = np.where(bdf.fraud_probability >= threshold, "fraud", "genuine")
            st.write(f"{(bdf.prediction == 'fraud').sum():,} of {len(bdf):,} flagged as fraud")
            st.dataframe(bdf.sort_values("fraud_probability", ascending=False),
                         width="stretch")
            st.download_button("Download results", bdf.to_csv(index=False),
                               "scored_transactions.csv", "text/csv")

# ------------------------------------------------------------ outliers
with tab_outlier:
    st.write("Treat fraud as an **anomaly**: Isolation Forest is trained without labels, "
             "and its anomalies are compared with the real fraud labels.")
    if st.button("Run Isolation Forest"):
        with st.spinner("Fitting…"):
            X = df[FEATURES]
            iso = IsolationForest(n_estimators=200, contamination=df.Class.mean(),
                                  random_state=SEED, n_jobs=-1).fit(X)
            pred = (iso.predict(X) == -1).astype(int)
        c1, c2, c3 = st.columns(3)
        c1.metric("Flagged as anomaly", f"{pred.sum():,}")
        c2.metric("Recall", f"{recall_score(df.Class, pred):.3f}")
        c3.metric("Precision", f"{precision_score(df.Class, pred, zero_division=0):.3f}")
        st.plotly_chart(px.imshow(confusion_matrix(df.Class, pred), text_auto=True,
                                  x=["normal", "anomaly"], y=["genuine", "fraud"],
                                  color_continuous_scale="Reds",
                                  labels=dict(x="Isolation Forest", y="Actual")),
                        width="stretch")
