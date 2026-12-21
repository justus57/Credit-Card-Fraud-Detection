import numpy as np
import pandas as pd
import pytest

from fraud.data import V_COLS


def make_df(n=3000, fraud_rate=0.05, with_time=True, seed=0):
    """Synthetic data with the real schema; fraud is shifted on a few V features."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, 28))
    X[:, [0, 3, 13]] += np.outer(y, [-3.0, 2.5, -3.5])
    df = pd.DataFrame(X, columns=V_COLS)
    df["Amount"] = rng.exponential(80, n).round(2)
    if with_time:
        df.insert(0, "Time", np.sort(rng.uniform(0, 172800, n)))
    df["Class"] = y
    return df


@pytest.fixture
def df():
    return make_df()


@pytest.fixture
def df_no_time():
    return make_df(with_time=False)


@pytest.fixture(scope="session")
def trained_bundle():
    from fraud.train import train
    return train(make_df(), model_name="LogisticRegression")
