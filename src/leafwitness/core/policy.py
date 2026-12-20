"""The decision gate. A language model never sets or overrides anything here."""
import math

import numpy as np


def softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a positive finite number")
    if not np.isfinite(logits).all():
        raise ValueError("model produced non-finite logits")
    z = logits / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def decide(confidence: float, issues: list[str], tau: float) -> str:
    """'rejected' (bad photo), 'abstain' (unsure) or 'confident'."""
    if issues:
        return "rejected"
    if not math.isfinite(confidence) or not 0 <= confidence <= 1 or confidence < tau:
        return "abstain"
    return "confident"
