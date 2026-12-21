import numpy as np
import pytest

from fraud.data import split
from fraud.modeling import best_threshold, cost, cross_val, models, pipeline, resample, score


def test_resample_balances_training_data(df):
    X, y = df.drop(columns="Class"), df.Class
    Xu, yu = resample(X, y, "under")
    assert yu.sum() == (yu == 0).sum() == y.sum()
    Xo, yo = resample(X, y, "over")
    assert yo.sum() == (yo == 0).sum() == (y == 0).sum()
    assert resample(X, y, "none")[1] is y
    with pytest.raises(ValueError):
        resample(X, y, "smote")


def test_cost_counts_missed_amount_and_reviews():
    y, pred, amount = [1, 1, 0, 0], [0, 1, 1, 0], [100, 50, 10, 10]
    assert cost(y, pred, amount, review_cost=5) == 100 + 5


def test_best_threshold_minimises_cost():
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    amount = np.array([10, 10, 10, 500, 500])
    t = best_threshold(y, proba, amount, review_cost=5)
    assert 0.3 < t <= 0.8
    assert cost(y, proba >= t, amount) == 0


@pytest.mark.parametrize("sampling", ["none", "under", "over"])
def test_models_learn_signal(df, sampling):
    X_tr, X_val, X_te, y_tr, y_val, y_te = split(df)
    for name in ("LogisticRegression", "GradientBoosting"):
        m = pipeline(models(sampling)[name], list(X_tr.columns)).fit(
            *resample(X_tr, y_tr, sampling))
        s = score(y_te, m.predict_proba(X_te)[:, 1], 0.5, X_te.Amount)
        assert s["pr_auc"] > 0.6, (name, sampling, s)


def test_cross_val_runs_without_leak(df):
    X, y = df.drop(columns="Class"), df.Class
    ap, rec = cross_val(models("over")["LogisticRegression"], list(X.columns), X, y, "over",
                        n_splits=3)
    assert 0.5 < ap <= 1 and 0 <= rec <= 1


def test_cross_val_never_sees_resampled_rows_in_validation(df, monkeypatch):
    """Resampling must only touch the training fold: the validation fold keeps its
    original rows (no duplicated frauds leaking from training)."""
    import fraud.modeling as fm
    seen = []
    real = fm.resample
    monkeypatch.setattr(fm, "resample", lambda X, y, m, s=42: (seen.append(set(X.index)),
                                                               real(X, y, m, s))[1])
    X, y = df.drop(columns="Class"), df.Class
    fm.cross_val(models("over")["LogisticRegression"], list(X.columns), X, y, "over", n_splits=3)
    assert len(seen) == 3
    for train_idx in seen:
        assert len(train_idx) < len(X)  # only the training fold was resampled
