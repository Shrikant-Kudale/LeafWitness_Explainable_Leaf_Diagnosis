"""Composition root: shared instances are built once, and tests override these providers."""
import json
from functools import lru_cache

from configs.settings import ROOT, load_settings, thresholds
from leafwitness.adapters.knowledge import load_notes
from leafwitness.adapters.llm_client import LLMClient, providers_from
from leafwitness.services.explain import ExplainService
from leafwitness.services.retriever import Retriever


@lru_cache
def settings():
    return load_settings()


@lru_cache
def explain_service() -> ExplainService:
    s, t = settings(), thresholds()
    retriever = Retriever(load_notes(ROOT / "data" / "knowledge.json"), t["retrieval"]["lsa_dim"])
    return ExplainService(retriever, LLMClient(providers_from(s), s.llm_timeout_s),
                          tau=t["decision"]["abstain_below"], min_overlap=t["grounding"]["min_overlap"],
                          budget_s=s.llm_budget_s)


@lru_cache
def diagnosis_service():
    from leafwitness.adapters.classifier import OnnxClassifier
    from leafwitness.services.diagnosis import DiagnosisService
    classes = json.loads((ROOT / "data" / "classes.json").read_text())
    return DiagnosisService(OnnxClassifier(settings().model_path), classes, thresholds())


@lru_cache
def history():
    from leafwitness.storage.database import History
    return History(settings().database_path)


@lru_cache
def limiter():
    from leafwitness.security.limits import RateLimiter
    return RateLimiter(settings().rate_limit_per_minute)
