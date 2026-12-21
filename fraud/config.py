"""Runtime settings, read from environment variables (12-factor style)."""
import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name, default):
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    data_path: Path = field(default_factory=lambda: Path(_env("FRAUD_DATA_PATH", "creditcard.csv")))
    model_dir: Path = field(default_factory=lambda: Path(_env("FRAUD_MODEL_DIR", "artifacts")))
    review_cost: float = field(default_factory=lambda: float(_env("FRAUD_REVIEW_COST", "5")))
    seed: int = field(default_factory=lambda: int(_env("FRAUD_SEED", "42")))
    log_level: str = field(default_factory=lambda: _env("FRAUD_LOG_LEVEL", "INFO"))
    log_json: bool = field(
        default_factory=lambda: _env("FRAUD_LOG_JSON", "false").lower() == "true")
    api_key: str | None = field(default_factory=lambda: os.getenv("FRAUD_API_KEY") or None)
    max_batch: int = field(default_factory=lambda: int(_env("FRAUD_MAX_BATCH", "1000")))


def get_settings() -> Settings:
    return Settings()
