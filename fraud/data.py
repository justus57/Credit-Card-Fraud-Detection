"""Dataset loading, schema validation and splitting."""
import hashlib
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)

V_COLS = [f"V{i}" for i in range(1, 29)]
REQUIRED = V_COLS + ["Amount", "Class"]
OPENML_ID = 1597  # same transactions as the Kaggle file, without the Time column


class SchemaError(ValueError):
    """The dataset does not match the expected schema."""


def feature_cols(columns):
    """V1..V28 + Amount, plus Time when present (the OpenML copy has no Time)."""
    return (["Time"] if "Time" in columns else []) + V_COLS + ["Amount"]


def scale_cols(features):
    return [c for c in ("Time", "Amount") if c in features]


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise SchemaError(f"missing columns: {sorted(missing)}")
    cols = feature_cols(df.columns) + ["Class"]
    bad = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise SchemaError(f"non-numeric columns: {bad}")
    if df[cols].isnull().any().any():
        raise SchemaError("null values in feature/label columns")
    if not set(df["Class"].unique()) <= {0, 1}:
        raise SchemaError("Class must contain only 0 and 1")
    if df["Class"].nunique() < 2:
        raise SchemaError("dataset must contain both classes")
    if (df["Amount"] < 0).any():
        raise SchemaError("Amount must be non-negative")
    return df


def fetch_openml() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml as _fetch
    df = _fetch(data_id=OPENML_ID, as_frame=True, parser="auto").frame
    df["Class"] = df["Class"].astype(str).str.strip("'").astype(int)
    return df


def load_dataset(path, allow_download=True) -> pd.DataFrame:
    path = Path(path)
    if path.exists():
        log.info("loading dataset from %s", path)
        df = pd.read_csv(path)
    elif allow_download:
        log.warning("%s not found; downloading OpenML dataset %d", path, OPENML_ID)
        df = fetch_openml()
    else:
        raise FileNotFoundError(path)
    validate(df)
    log.info("dataset: %d rows, %d frauds (%.3f%%)", len(df), df.Class.sum(), df.Class.mean() * 100)
    return df


def fingerprint(df: pd.DataFrame) -> str:
    """Content hash of the dataset, recorded with each trained model for lineage."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


def split(df, seed=42, test_size=0.2, val_size=0.2):
    """Stratified train / validation / test. Validation picks the threshold;
    test is used only for the final report."""
    X, y = df[feature_cols(df.columns)], df["Class"]
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=test_size,
                                                stratify=y, random_state=seed)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp,
                                                test_size=val_size / (1 - test_size),
                                                stratify=y_tmp, random_state=seed)
    return X_tr, X_val, X_te, y_tr, y_val, y_te
