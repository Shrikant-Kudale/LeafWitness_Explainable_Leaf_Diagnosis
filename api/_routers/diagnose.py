from fastapi import APIRouter, Depends, HTTPException, UploadFile

from leafwitness.observability.logging import event
from leafwitness.schemas.domain import Diagnosis
from leafwitness.security.limits import MAX_BYTES, decode_image

from .. import _deps as deps

router = APIRouter()


@router.post("/diagnose", response_model=Diagnosis)
def diagnose(file: UploadFile, s=Depends(deps.settings)):
    if s.serverless:
        raise HTTPException(501, "On Vercel the model runs in your browser.")
    result = deps.diagnosis_service().diagnose(decode_image(file.file.read(MAX_BYTES + 1)))
    event("diagnosis", status=result.status, **result.timings_ms)
    return result
