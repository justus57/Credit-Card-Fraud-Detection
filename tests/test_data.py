import pytest

from fraud.data import SchemaError, feature_cols, fingerprint, load_dataset, split, validate


def test_feature_cols_with_and_without_time(df, df_no_time):
    assert feature_cols(df.columns)[0] == "Time"
    assert "Time" not in feature_cols(df_no_time.columns)
    assert len(feature_cols(df_no_time.columns)) == 29


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d.drop(columns="V5"), "missing columns"),
    (lambda d: d.assign(Class=2), "only 0 and 1"),
    (lambda d: d.assign(Class=0), "both classes"),
    (lambda d: d.assign(Amount=-1.0), "non-negative"),
    (lambda d: d.assign(V1=float("nan")), "null"),
    (lambda d: d.assign(V2="x"), "non-numeric"),
])
def test_validate_rejects_bad_data(df, mutate, msg):
    with pytest.raises(SchemaError, match=msg):
        validate(mutate(df.copy()))


def test_split_is_stratified_disjoint_and_reproducible(df):
    X_tr, X_val, X_te, y_tr, y_val, y_te = split(df, seed=1)
    assert len(X_tr) + len(X_val) + len(X_te) == len(df)
    assert not (set(X_tr.index) & set(X_te.index)) and not (set(X_val.index) & set(X_te.index))
    for y in (y_tr, y_val, y_te):
        assert abs(y.mean() - df.Class.mean()) < 0.01
    assert split(df, seed=1)[2].index.equals(X_te.index)


def test_load_dataset_from_csv(tmp_path, df):
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    assert len(load_dataset(path)) == len(df)
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv", allow_download=False)


def test_fingerprint_detects_changes(df):
    assert fingerprint(df) == fingerprint(df.copy())
    assert fingerprint(df) != fingerprint(df.assign(Amount=df.Amount + 1))
