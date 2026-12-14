"""The only module that reads environment variables. No secret has a default."""
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _csv(name: str, default: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in os.getenv(name, default).split(",") if x.strip())


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = field(default=None, repr=False)
    openrouter_api_key: str | None = field(default=None, repr=False)
    llm_model: str = "openai/gpt-oss-20b"
    openrouter_model: str = "openrouter/free"
    enable_pollinations: bool = False
    llm_timeout_s: float = 7.0
    llm_budget_s: float = 14.0
    cors_origins: tuple[str, ...] = ()
    database_path: Path = ROOT / "data" / "leafwitness.db"
    model_path: Path = ROOT / "frontend" / "public" / "model" / "leafnet.onnx"
    serverless: bool = False
    rate_limit_per_minute: int = 20


def load_settings() -> Settings:
    timeout = float(os.getenv("LLM_TIMEOUT_S", "7"))
    if not 0 < timeout <= 15:
        raise RuntimeError("LLM_TIMEOUT_S must be between 0 and 15 seconds")
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        llm_model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
        openrouter_model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
        enable_pollinations=os.getenv("ENABLE_POLLINATIONS", "false").lower() == "true",
        llm_timeout_s=timeout,
        cors_origins=_csv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"),
        database_path=Path(os.getenv("DATABASE_PATH", str(ROOT / "data" / "leafwitness.db"))),
        serverless=bool(os.getenv("VERCEL")),
        rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "20")),
    )


@lru_cache
def thresholds() -> dict:
    return yaml.safe_load((ROOT / "configs" / "thresholds.yaml").read_text())
