"""Deterministic image preprocessing. Mirrored line for line in frontend/src/lib/image.ts."""
import numpy as np

SIZE = 224


def area_weights(n_in: int, n_out: int) -> np.ndarray:
    """(n_out, n_in) area-averaging matrix: antialiased and identical in Python and TypeScript."""
    scale = n_in / n_out
    w = np.zeros((n_out, n_in), dtype=np.float64)
    for o in range(n_out):
        lo, hi = o * scale, (o + 1) * scale
        for i in range(int(lo), min(n_in, int(np.ceil(hi)))):
            w[o, i] = max(0.0, min(hi, i + 1) - max(lo, i)) / scale
    return w


def square_resize(rgb: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Centre-crop an HxWx3 array to a square, then resize to size x size (float, 0..255)."""
    h, w = rgb.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    crop = rgb[top:top + s, left:left + s].astype(np.float64)
    a = area_weights(s, size)
    rows = np.tensordot(a, crop, axes=(1, 0))
    return np.tensordot(a, rows, axes=(1, 1)).transpose(1, 0, 2)


def to_tensor(resized: np.ndarray) -> np.ndarray:
    """1x3xHxW float32 in 0..1. Channel normalisation lives inside the ONNX graph."""
    return (resized / 255.0).transpose(2, 0, 1)[None].astype(np.float32)
