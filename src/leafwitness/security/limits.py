"""Upload decoding limits and a per-process rate limiter."""
import io
import time
from collections import defaultdict, deque

import numpy as np
from PIL import Image, ImageOps

from ..core.validation import InvalidInput, check_dimensions

MAX_BYTES = 8 * 1024 * 1024


def decode_image(data: bytes) -> np.ndarray:
    if not data or len(data) > MAX_BYTES:
        raise InvalidInput(f"file must be between 1 byte and {MAX_BYTES // (1024 * 1024)} MB")
    try:
        im = Image.open(io.BytesIO(data))
        if im.format not in {"JPEG", "PNG", "WEBP"}:
            raise InvalidInput("only JPEG, PNG and WebP images are accepted")
        check_dimensions(*im.size)  # read from the header, before decoding the pixels
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    except (OSError, Image.DecompressionBombError) as exc:
        raise InvalidInput("the file is not a readable image") from exc


class RateLimiter:
    """In-memory sliding window. Per instance only: serverless deployments need a shared store (see README)."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self.clock, self.hits = per_minute, clock, defaultdict(deque)

    def allow(self, key: str) -> bool:
        now, q = self.clock(), self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return False
        q.append(now)
        return True
