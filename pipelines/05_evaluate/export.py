"""Export LeafNet to ONNX and prove parity (ONNX vs PyTorch, closed-form Grad-CAM vs autograd)."""
import json, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pipelines/04_train")]
from model import LeafNet  # noqa: E402

classes = json.loads((ROOT / "models/split.json").read_text())["classes"]
model = LeafNet(len(classes))
model.load_state_dict(torch.load(ROOT / "models/leafnet.pt", map_location="cpu"))
model.eval()
out = ROOT / "frontend/public/model/leafnet.onnx"
out.parent.mkdir(parents=True, exist_ok=True)
torch.onnx.export(model, torch.rand(1, 3, 224, 224), str(out), input_names=["image"], output_names=["logits", "cam"],
                  opset_version=17, dynamo=False)
(ROOT / "data/classes.json").write_text(json.dumps(classes))

torch.manual_seed(0)
x = torch.rand(1, 3, 224, 224)
sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
ol, oc = sess.run(None, {"image": x.numpy()})
fmap = model.features(x).detach().requires_grad_(True)
_, logits = model.head(fmap)
top = logits.argmax(1).item()
(grad,) = torch.autograd.grad(logits[0, top], fmap)
auto = torch.relu((grad.sum((2, 3), keepdim=True) * fmap).sum(1)).detach().numpy()
parity = {"onnx_vs_torch_logits_max_abs": float(np.abs(ol - logits.detach().numpy()).max()),
          "closed_form_vs_autograd_cam_max_rel": float(np.abs(oc - auto).max() / max(auto.max(), 1e-9)),
          "onnx_bytes": out.stat().st_size}
assert parity["onnx_vs_torch_logits_max_abs"] < 1e-3 and parity["closed_form_vs_autograd_cam_max_rel"] < 1e-3, parity
(ROOT / "eval/results/parity.json").write_text(json.dumps(parity, indent=2))
print(parity)
