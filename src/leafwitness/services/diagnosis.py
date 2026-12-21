import time

import numpy as np

from ..core.policy import decide, softmax
from ..core.preprocess import square_resize, to_tensor
from ..core.validation import check_dimensions, quality_issues, quality_metrics
from ..schemas.domain import Diagnosis, Prediction


class DiagnosisService:
    def __init__(self, model, classes: list[str], cfg: dict):
        self.model, self.classes, self.cfg = model, classes, cfg

    def diagnose(self, rgb: np.ndarray) -> Diagnosis:
        t0 = time.perf_counter()
        check_dimensions(rgb.shape[1], rgb.shape[0])
        small = square_resize(rgb)
        quality = quality_metrics(small)
        issues = quality_issues(quality, self.cfg["quality"])
        t1 = time.perf_counter()
        logits, cam = self.model(to_tensor(small))
        t2 = time.perf_counter()
        probs = softmax(logits, self.cfg["model"]["temperature"])
        if not np.isfinite(cam).all():
            raise ValueError("model produced a non-finite attribution map")
        order = np.argsort(-probs)[:3]
        tau = self.cfg["decision"]["abstain_below"]
        return Diagnosis(
            status=decide(float(probs[order[0]]), issues, tau), issues=issues, tau=tau,
            top=[Prediction(class_name=self.classes[i], probability=float(probs[i])) for i in order],
            cam=(cam / max(float(cam.max()), 1e-9)).round(4).tolist(), quality=quality,
            timings_ms={"preprocess": round((t1 - t0) * 1000, 2), "inference": round((t2 - t1) * 1000, 2)})
