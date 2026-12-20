"""Deterministic grounding check: every sentence must cite a retrieved note and share wording with it."""
from .retrieval import tokenize


def check_claims(claims: list[dict], passages: dict[str, str], min_overlap: float) -> list[dict]:
    out = []
    for c in claims:
        ids = [i for i in c.get("citations", []) if i in passages]
        words = set(tokenize(c.get("text", "")))
        source = set(tokenize(" ".join(passages[i] for i in ids)))
        overlap = len(words & source) / len(words) if words else 0.0
        unknown = len(ids) != len(c.get("citations", []))
        out.append({**c, "citations": ids, "overlap": round(overlap, 3),
                    "supported": bool(ids) and not unknown and overlap >= min_overlap})
    return out
