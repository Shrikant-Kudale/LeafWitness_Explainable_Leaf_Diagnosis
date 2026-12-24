import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


@pytest.fixture
def leaf():
    """A synthetic textured green square: passes the quality checks."""
    rng = np.random.default_rng(0)
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[..., 1] = rng.integers(90, 200, (256, 256))
    img[..., 0] = img[..., 1] // 3
    img[..., 2] = img[..., 1] // 4
    return img
