from fastapi import APIRouter, Depends, HTTPException, Request

from leafwitness.observability.logging import event
from leafwitness.schemas.domain import ExplainRequest, Explanation

from .. import _deps as deps

router = APIRouter()


@router.post("/explain", response_model=Explanation)
def explain(body: ExplainRequest, request: Request, svc=Depends(deps.explain_service), lim=Depends(deps.limiter)):
    client = request.headers.get("x-real-ip") or (request.client.host if request.client else "unknown")
    if not lim.allow(client):
        raise HTTPException(429, "Too many requests. Wait a minute and try again.")
    try:
        result = svc.explain(body.class_name, body.confidence, body.question)
    except KeyError:
        raise HTTPException(404, "Unknown class name.")
    event("explain", source=result.source, status=result.status)
    return result
