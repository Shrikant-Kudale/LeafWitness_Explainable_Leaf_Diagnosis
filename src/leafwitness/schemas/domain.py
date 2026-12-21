"""Typed contracts shared by the API, services and tests (mirrored in frontend/src/types.ts)."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["confident", "abstain", "rejected"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Prediction(Strict):
    class_name: str
    probability: float = Field(ge=0, le=1)


class Diagnosis(Strict):
    status: Status
    issues: list[str]
    top: list[Prediction]
    cam: list[list[float]]
    quality: dict[str, float]
    tau: float
    timings_ms: dict[str, float]


class ExplainRequest(Strict):
    class_name: str = Field(max_length=120)
    confidence: float = Field(ge=0, le=1)
    question: str = Field(default="", max_length=300)


class Passage(Strict):
    id: str
    title: str
    text: str
    bm25: float
    dense: float
    fused: float


class Claim(Strict):
    text: str
    citations: list[str]
    overlap: float
    supported: bool


class AgentStep(Strict):
    agent: Literal["retriever", "explainer", "critic", "citation_check"]
    status: Literal["ok", "fallback", "skipped"]
    detail: str
    ms: float


class Explanation(Strict):
    status: Literal["answered", "withheld"]
    source: str
    claims: list[Claim]
    passages: list[Passage]
    trace: list[AgentStep]
    notice: str


class HistoryItem(Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9-]{8,64}$")
    created_at: str = Field(max_length=40)
    class_name: str = Field(max_length=120)
    confidence: float = Field(ge=0, le=1)
    status: Status
    mode: Literal["local", "browser"]
