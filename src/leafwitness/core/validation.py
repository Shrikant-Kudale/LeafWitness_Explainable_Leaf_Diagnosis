"""Fail-closed input and output checks. No I/O. Mirrored in frontend/src/lib/image.ts."""
import math

import numpy as np

MIN_SIDE, MAX_SIDE = 64, 8000


class InvalidInput(ValueError):
    pass


def check_dimensions(width: int, height: int) -> None:
    for name, v in (("width", width), ("height", height)):
        if not isinstance(v, int) or isinstance(v, bool) or not MIN_SIDE <= v <= MAX_SIDE:
            raise InvalidInput(f"{name}={v} is outside {MIN_SIDE}..{MAX_SIDE} pixels")


def quality_metrics(resized: np.ndarray) -> dict[str, float]:
    """Brightness, sharpness and leaf-coloured share of a 224x224x3 (0..255) image."""
    if not np.isfinite(resized).all():
        raise InvalidInput("image contains non-finite pixel values")
    r, g, b = resized[..., 0], resized[..., 1], resized[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
    mx, mn = resized.max(-1), resized.min(-1)
    # Leaf-coloured: saturated, and either green or red dominant over blue (covers yellow and brown lesions).
    leaf = (mx - mn > 0.12 * mx) & (mx > 30) & (g >= b) & ((g >= r) | (r >= b))
    return {"brightness": float(gray.mean()), "sharpness": float(lap.var()), "leaf_fraction": float(leaf.mean())}


def quality_issues(m: dict[str, float], limits: dict[str, float]) -> list[str]:
    for k, v in m.items():
        if not math.isfinite(v):
            return [f"{k} is not a finite number"]
    out = []
    if m["brightness"] < limits["min_brightness"]:
        out.append(f"Too dark: brightness {m['brightness']:.0f}, needs at least {limits['min_brightness']:.0f}")
    if m["brightness"] > limits["max_brightness"]:
        out.append(f"Too bright: brightness {m['brightness']:.0f}, needs at most {limits['max_brightness']:.0f}")
    if m["sharpness"] < limits["min_sharpness"]:
        out.append(f"Too blurry: sharpness {m['sharpness']:.0f}, needs at least {limits['min_sharpness']:.0f}")
    if m["leaf_fraction"] < limits["min_leaf_fraction"]:
        out.append(f"No leaf found: {m['leaf_fraction']:.0%} leaf-coloured pixels, needs {limits['min_leaf_fraction']:.0%}")
    return out
