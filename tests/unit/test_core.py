import math

import numpy as np
import pytest

from configs.settings import thresholds
from leafwitness.core import citations, policy, preprocess, validation
from leafwitness.core.retrieval import LsaIndex, bm25_scores, rrf, tokenize

LIMITS = thresholds()["quality"]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_pixels_fail_closed(leaf, bad):
    x = leaf.astype(float)
    x[0, 0, 0] = bad
    with pytest.raises(validation.InvalidInput):
        validation.quality_metrics(x)


@pytest.mark.parametrize("w,h", [(63, 300), (300, 8001), (0, 0), (True, 300), (300.0, 300)])
def test_impossible_dimensions_are_rejected(w, h):
    with pytest.raises(validation.InvalidInput):
        validation.check_dimensions(w, h)


@pytest.mark.parametrize("fill,word", [(0, "dark"), (255, "bright"), (128, "blurry")])
def test_unusable_photos_get_a_reason(fill, word):
    m = validation.quality_metrics(np.full((224, 224, 3), float(fill)))
    assert any(word in i.lower() for i in validation.quality_issues(m, LIMITS))


def test_non_finite_metric_is_an_issue():
    assert validation.quality_issues({"brightness": math.nan, "sharpness": 1.0, "leaf_fraction": 1.0}, LIMITS)


def test_resize_preserves_constants_and_mean():
    x = np.random.default_rng(1).integers(0, 256, (448, 448, 3)).astype(float)
    assert np.allclose(preprocess.square_resize(np.full((300, 500, 3), 7.0)), 7.0)
    assert preprocess.square_resize(x).mean() == pytest.approx(x.mean())


@pytest.mark.parametrize("logits", [[math.nan, 1], [math.inf, 1]])
def test_softmax_rejects_non_finite(logits):
    with pytest.raises(ValueError):
        policy.softmax(np.array(logits), 1.0)


def test_gate():
    assert policy.decide(0.99, [], 0.7) == "confident"
    assert policy.decide(0.69, [], 0.7) == "abstain"
    assert policy.decide(math.nan, [], 0.7) == "abstain"
    assert policy.decide(1.5, [], 0.7) == "abstain"
    assert policy.decide(0.99, ["Too blurry"], 0.7) == "rejected"


def test_ranking_direction_nearest_first():
    docs = [tokenize(t) for t in ["rust pustules on maize", "powdery white mildew", "black mummy berries"]]
    for i, q in enumerate(["rust pustules on maize", "powdery white mildew", "black mummy berries"]):
        assert int(np.argmax(bm25_scores(q, docs))) == i
        index = LsaIndex(docs, 8)
        assert int(np.argmax(index.scores(q))) == i and index.scores(q)[i] == pytest.approx(1.0)


def test_rrf_gives_nothing_to_non_matches():
    assert rrf([np.array([0.0, 2.0])])[0] == 0


def test_citation_check():
    notes = {"N1": "rust pustules rub off on fingers"}
    ok, fake, invented = citations.check_claims(
        [{"text": "Rust pustules rub off.", "citations": ["N1"]},
         {"text": "Spray two litres of chlorothalonil weekly.", "citations": ["N1"]},
         {"text": "Rust pustules rub off.", "citations": ["N1", "N999"]}], notes, 0.5)
    assert ok["supported"] and not fake["supported"] and not invented["supported"]
