from fastapi import APIRouter, Depends

from leafwitness.adapters.llm_client import providers_from

from .. import _deps as deps, _errors as errors

router = APIRouter()


@router.get("/health")
def health(s=Depends(deps.settings)):
    return {"status": "ok", "mode": "vercel" if s.serverless else "local", "server_inference": not s.serverless,
            "llm_providers": [p.name for p in providers_from(s)]}


@router.get("/ready")
def ready(s=Depends(deps.settings)):
    try:
        deps.explain_service()
        if not s.serverless:
            deps.diagnosis_service()
            deps.history().list()
    except Exception as exc:  # any dependency failure must flip readiness, not crash it
        return errors.envelope(503, "not_ready", type(exc).__name__)
    return {"status": "ready"}
