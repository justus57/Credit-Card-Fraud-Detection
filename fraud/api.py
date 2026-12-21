"""REST scoring API.

    uvicorn fraud.api:app --host 0.0.0.0 --port 8000
    docs at /docs; POST /v1/predict; GET /health, /ready, /v1/model
"""
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, create_model

from . import __version__
from .config import Settings, get_settings
from .data import V_COLS
from .logging_utils import setup_logging
from .registry import ArtifactError, ModelBundle, load_bundle

log = logging.getLogger("fraud.api")

Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    transaction_id=(str | None, Field(None, max_length=128,
                                      description="Your reference, echoed back")),
    Time=(float | None, Field(None, ge=0, description="Seconds since first transaction; "
                                                      "required only if the model uses it")),
    Amount=(float, Field(..., ge=0)),
    **{v: (float, ...) for v in V_COLS},
)


class PredictRequest(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1)  # type: ignore[valid-type]


class Prediction(BaseModel):
    transaction_id: str | None
    fraud_probability: float
    is_fraud: bool


class PredictResponse(BaseModel):
    model_version: str
    threshold: float
    predictions: list[Prediction]


def create_app(settings: Settings | None = None, bundle: ModelBundle | None = None) -> FastAPI:
    settings = settings or get_settings()
    state = {"bundle": bundle}

    @asynccontextmanager
    async def lifespan(_app):
        setup_logging(settings.log_level, settings.log_json)
        if state["bundle"] is None:
            try:
                state["bundle"] = load_bundle(settings.model_dir)
            except ArtifactError as e:
                log.error("model not loaded: %s", e)
        yield

    app = FastAPI(title="Fraud Detection API", version=__version__, lifespan=lifespan)
    key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_key(key: str | None = Security(key_header)):
        if settings.api_key and not (key and secrets.compare_digest(key, settings.api_key)):
            raise HTTPException(401, "invalid or missing X-API-Key")

    def require_model() -> ModelBundle:
        if state["bundle"] is None:
            raise HTTPException(503, "model not loaded")
        return state["bundle"]

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        start = time.perf_counter()
        response = await call_next(request)
        ms = round((time.perf_counter() - start) * 1000, 1)
        response.headers["X-Request-ID"] = rid
        log.info("%s %s -> %d (%.1f ms)", request.method, request.url.path,
                 response.status_code, ms, extra={"request_id": rid, "path": request.url.path,
                                                  "status": response.status_code,
                                                  "latency_ms": ms})
        return response

    @app.get("/health", tags=["ops"])
    def health():
        """Liveness: the process is up."""
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    def ready(bundle: ModelBundle = Depends(require_model)):
        """Readiness: a model is loaded and can score."""
        return {"status": "ready", "model_version": bundle.version}

    @app.get("/v1/model", tags=["model"], dependencies=[Depends(require_key)])
    def model_info(bundle: ModelBundle = Depends(require_model)):
        m = bundle.metadata
        return {k: m.get(k) for k in ("version", "trained_at", "model", "sampling", "threshold",
                                       "features", "metrics", "data", "code")}

    @app.post("/v1/predict", response_model=PredictResponse, tags=["model"],
              dependencies=[Depends(require_key)])
    def predict(req: PredictRequest, bundle: ModelBundle = Depends(require_model)):
        if len(req.transactions) > settings.max_batch:
            raise HTTPException(413, f"at most {settings.max_batch} transactions per request")
        rows = [t.model_dump() for t in req.transactions]
        if "Time" in bundle.features and any(r["Time"] is None for r in rows):
            raise HTTPException(422, "this model requires Time on every transaction")
        proba, flag = bundle.predict(pd.DataFrame(rows))
        log.info("scored %d transactions, %d flagged", len(rows), int(flag.sum()),
                 extra={"n": len(rows)})
        return PredictResponse(
            model_version=bundle.version, threshold=bundle.threshold,
            predictions=[Prediction(transaction_id=r["transaction_id"],
                                    fraud_probability=round(float(p), 6), is_fraud=bool(f))
                         for r, p, f in zip(rows, proba, flag)])

    return app


app = create_app()
