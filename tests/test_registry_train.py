import json

import pytest

from fraud.registry import ArtifactError, load_bundle, save_bundle
from fraud.train import main, train
from tests.conftest import make_df


def test_bundle_metadata(trained_bundle):
    m = trained_bundle.metadata
    assert m["model"] == "LogisticRegression"
    assert set(m["metrics"]) == {"validation", "test"}
    assert len(m["data"]["sha256"]) == 64
    assert 0 < trained_bundle.threshold < 1


def test_save_load_roundtrip(tmp_path, trained_bundle, df):
    save_bundle(trained_bundle, tmp_path)
    loaded = load_bundle(tmp_path)
    X = df.drop(columns="Class")
    assert (loaded.predict_proba(X) == trained_bundle.predict_proba(X)).all()
    assert loaded.version == trained_bundle.version


def test_tampered_artifact_is_refused(tmp_path, trained_bundle):
    save_bundle(trained_bundle, tmp_path)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    meta["artifact_sha256"] = "0" * 64
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ArtifactError, match="checksum"):
        load_bundle(tmp_path)


def test_missing_artifact(tmp_path):
    with pytest.raises(ArtifactError):
        load_bundle(tmp_path)


def test_unknown_model_rejected(df):
    with pytest.raises(ValueError, match="not available"):
        train(df, model_name="SVM", sampling="none")


def test_cli_quality_gate(tmp_path):
    data = tmp_path / "d.csv"
    make_df(with_time=False).to_csv(data, index=False)
    out = tmp_path / "model"
    assert main(["--data", str(data), "--out", str(out), "--model", "LogisticRegression",
                 "--min-pr-auc", "1.01", "--no-download"]) == 2
    assert not (out / "model.joblib").exists()
    assert main(["--data", str(data), "--out", str(out), "--model", "LogisticRegression",
                 "--no-download"]) == 0
    assert load_bundle(out).features[0] == "V1"
