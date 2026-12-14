"""Expected values from the Python implementation, asserted by the TypeScript tests."""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from leafwitness.core.policy import softmax  # noqa: E402
from leafwitness.core.preprocess import square_resize  # noqa: E402
from leafwitness.core.validation import quality_metrics  # noqa: E402

w, h = 311, 257
pix = np.array([(i * 7919 + (i % 3) * 101) % 256 for i in range(w * h * 3)], dtype=np.uint8).reshape(h, w, 3)
small = square_resize(pix)
logits = [2.0, -1.0, 0.5]
(ROOT / "frontend/tests/parity.json").write_text(json.dumps({
    "width": w, "height": h, "probe": small.reshape(-1)[::4999].tolist(), "quality": quality_metrics(small),
    "logits": logits, "softmax": softmax(np.array(logits), 0.8).tolist()}))
