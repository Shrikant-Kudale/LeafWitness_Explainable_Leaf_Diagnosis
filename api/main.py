import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from api import _deps, _errors as errors  # noqa: E402
from api._routers import diagnose, explain, health, history  # noqa: E402


def create_app() -> FastAPI:
    app = FastAPI(title="LeafWitness API", version="1.0.0", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.add_middleware(CORSMiddleware, allow_origins=list(_deps.settings().cors_origins),
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])
    errors.install(app)
    for r in (health, diagnose, explain, history):
        app.include_router(r.router, prefix="/api")
    return app


app = create_app()
