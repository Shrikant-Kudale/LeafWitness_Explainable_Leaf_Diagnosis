"""Recall@k and MRR over ALL notes (no class filter, so ranking quality is actually tested)."""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from api._deps import explain_service  # noqa: E402
from eval.golden_sets.retrieval import Q  # noqa: E402

r = explain_service().retriever
want = [next(i for i, n in enumerate(r.notes) if n["class"] == c and n["kind"] == k) for _, c, k in Q]
out = {"n_queries": len(Q), "n_notes": len(r.notes), "methods": {}}
rng = np.random.default_rng(42)
for m in ("random", "bm25", "lsa", "hybrid"):
    ranks = []
    for (q, _, _), w in zip(Q, want):
        order = list(rng.permutation(len(r.notes))) if m == "random" else [x[0] for x in r.rank(q, m)]
        ranks.append(order.index(w) + 1)
    ranks = np.array(ranks)
    out["methods"][m] = {"recall@1": float((ranks <= 1).mean()), "recall@3": float((ranks <= 3).mean()), "mrr": float((1 / ranks).mean())}
(ROOT / "eval/results/retrieval.json").write_text(json.dumps(out, indent=2))
print(out["methods"])
