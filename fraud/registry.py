"""Versioned model artifacts: the fitted pipeline + threshold + metadata, with integrity check.

Artifacts are joblib (pickle) files: load only artifacts your own pipeline produced.
The SHA-256 in metadata.json detects corrupted or swapped model files.
"""
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
MODEL_FILE, META_FILE = "model.joblib", "metadata.json"


class ArtifactError(RuntimeError):
    """Model artifact is missing, corrupted or inconsistent."""


@dataclass
class ModelBundle:
    pipeline: object
    threshold: float
    features: list
    metadata: dict = field(default_factory=dict)

    @property
    def version(self):
        return self.metadata.get("version", "unknown")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        missing = set(self.features) - set(X.columns)
        if missing:
            raise ValueError(f"missing features: {sorted(missing)}")
        return self.pipeline.predict_proba(X[self.features])[:, 1]

    def predict(self, X: pd.DataFrame):
        p = self.predict_proba(X)
        return p, p >= self.threshold


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_bundle(bundle: ModelBundle, model_dir) -> Path:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / MODEL_FILE
    joblib.dump({"pipeline": bundle.pipeline, "threshold": bundle.threshold,
                 "features": list(bundle.features)}, path, compress=3)
    meta = {**bundle.metadata, "threshold": bundle.threshold,
            "features": list(bundle.features), "artifact_sha256": _sha256(path)}
    (model_dir / META_FILE).write_text(json.dumps(meta, indent=2, default=str))
    log.info("saved model %s to %s", bundle.version, path)
    return path


def load_metadata(model_dir) -> dict:
    meta_path = Path(model_dir) / META_FILE
    if not meta_path.exists():
        raise ArtifactError(f"no {META_FILE} in {model_dir}")
    return json.loads(meta_path.read_text())


def load_bundle(model_dir, verify=True) -> ModelBundle:
    model_dir = Path(model_dir)
    path = model_dir / MODEL_FILE
    if not path.exists():
        raise ArtifactError(f"no {MODEL_FILE} in {model_dir}; run `python -m fraud.train` first")
    meta = load_metadata(model_dir)
    if verify and _sha256(path) != meta.get("artifact_sha256"):
        raise ArtifactError(f"{path} checksum does not match metadata; refusing to load")
    obj = joblib.load(path)
    log.info("loaded model %s from %s", meta.get("version"), path)
    return ModelBundle(obj["pipeline"], float(obj["threshold"]), list(obj["features"]), meta)
