"""ONNX Runtime wrapper. The same model file runs in the browser."""
import numpy as np
import onnxruntime as ort


class OnnxClassifier:
    def __init__(self, path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self._s = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def __call__(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, cam = self._s.run(["logits", "cam"], {"image": tensor})
        return logits[0], cam[0]
