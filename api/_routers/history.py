"""Local-mode history. On Vercel the browser keeps its own in IndexedDB."""
from fastapi import APIRouter, Depends, HTTPException

from leafwitness.schemas.domain import HistoryItem

from .. import _deps as deps

router = APIRouter()


def store(s=Depends(deps.settings)):
    if s.serverless:
        raise HTTPException(501, "History is stored in your browser on this deployment.")
    return deps.history()


@router.get("/history", response_model=list[HistoryItem])
def list_history(db=Depends(store)):
    return db.list()


@router.post("/history", status_code=201)
def add_history(item: HistoryItem, db=Depends(store)):
    db.add(item.model_dump())
    return {"saved": item.id}


@router.delete("/history", status_code=204)
def clear_history(db=Depends(store)):
    db.clear()
