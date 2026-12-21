"""Train the production model and save a versioned artifact.

    python -m fraud.train --data creditcard.csv --out artifacts --min-pr-auc 0.75

Exits with code 2 if the model fails the quality gate, so CI/CD can block a bad release.
"""
import argparse
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone

import sklearn

from . import __version__
from .config import get_settings
from .data import fingerprint, load_dataset, split
from .logging_utils import setup_logging
from .modeling import SAMPLING, best_threshold, models, pipeline, resample, score
from .registry import ModelBundle, save_bundle

log = logging.getLogger("fraud.train")


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - lineage is best-effort
        return None


def train(df, model_name="GradientBoosting", sampling="none", seed=42, review_cost=5.0):
    available = models(sampling, seed)
    if model_name not in available:
        raise ValueError(f"model {model_name!r} not available with sampling={sampling!r}: "
                         f"{list(available)}")
    X_tr, X_val, X_te, y_tr, y_val, y_te = split(df, seed)
    features = list(X_tr.columns)
    log.info("training %s (sampling=%s) on %d rows", model_name, sampling, len(y_tr))
    pipe = pipeline(available[model_name], features).fit(*resample(X_tr, y_tr, sampling, seed))

    threshold = best_threshold(y_val, pipe.predict_proba(X_val)[:, 1], X_val["Amount"],
                               review_cost)
    val = score(y_val, pipe.predict_proba(X_val)[:, 1], threshold, X_val["Amount"], review_cost)
    test = score(y_te, pipe.predict_proba(X_te)[:, 1], threshold, X_te["Amount"], review_cost)
    now = datetime.now(timezone.utc)
    meta = {
        "version": now.strftime("%Y%m%d%H%M%S"),
        "trained_at": now.isoformat(),
        "model": model_name, "sampling": sampling, "seed": seed, "review_cost": review_cost,
        "data": {"rows": len(df), "frauds": int(df.Class.sum()), "sha256": fingerprint(df),
                 "train": len(y_tr), "validation": len(y_val), "test": len(y_te)},
        "metrics": {"validation": val, "test": test},
        "code": {"package": __version__, "git_commit": _git_commit()},
        "env": {"python": platform.python_version(), "sklearn": sklearn.__version__},
    }
    log.info("threshold=%.4f test PR-AUC=%.4f precision=%.4f recall=%.4f cost=$%.0f",
             threshold, test["pr_auc"], test["precision"], test["recall"], test["cost"])
    return ModelBundle(pipe, threshold, features, meta)


def main(argv=None):
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(s.data_path))
    ap.add_argument("--out", default=str(s.model_dir))
    ap.add_argument("--model", default="GradientBoosting")
    ap.add_argument("--sampling", default="none", choices=SAMPLING)
    ap.add_argument("--min-pr-auc", type=float, default=0.0,
                    help="quality gate on test PR-AUC; below it nothing is saved")
    ap.add_argument("--no-download", action="store_true",
                    help="fail instead of downloading the dataset from OpenML")
    args = ap.parse_args(argv)
    setup_logging(s.log_level, s.log_json)

    df = load_dataset(args.data, allow_download=not args.no_download)
    bundle = train(df, args.model, args.sampling, s.seed, s.review_cost)
    pr_auc = bundle.metadata["metrics"]["test"]["pr_auc"]
    if pr_auc < args.min_pr_auc:
        log.error("quality gate failed: test PR-AUC %.4f < %.4f; model not saved",
                  pr_auc, args.min_pr_auc)
        return 2
    save_bundle(bundle, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
