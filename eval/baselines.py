"""Baseline ladder below the fine-tuned network: majority class, colour histogram + LR, frozen backbone + LR."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from leafwitness.core.preprocess import square_resize, to_tensor  # noqa: E402

torch.set_num_threads(2)


def tensors(data, items):
    def one(it):
        return to_tensor(square_resize(np.asarray(Image.open(data / it["path"]).convert("RGB"))))[0]
    with ThreadPoolExecutor(2) as ex:
        for i in range(0, len(items), 64):  # map() submits everything at once, so feed it in chunks
            yield from ex.map(one, items[i:i + 64])


def featurise(data, items, net):
    hist, deep, batch = [], [], []
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def flush():
        with torch.no_grad():
            deep.append(net((torch.from_numpy(np.stack(batch)) - mean) / std).numpy())
        batch.clear()
    for t in tensors(data, items):
        hist.append(np.concatenate([np.histogram(c, bins=16, range=(0, 1))[0] / c.size for c in t]))
        batch.append(t)
        if len(batch) == 64:
            flush()
    if batch:
        flush()
    return np.stack(hist), np.concatenate(deep)


def main(data: Path):
    split = json.loads((ROOT / "models/split.json").read_text())
    net = timm.create_model("mobilenetv3_large_100", pretrained=False)
    net.load_state_dict(torch.load(data / "mnv3.pth", map_location="cpu"))
    net.reset_classifier(0)
    net.eval()
    sets = {k: split[k] for k in ("train", "test", "field")}
    feats = {k: featurise(data, v, net) for k, v in sets.items()}
    y = {k: np.array([i["label"] for i in v]) for k, v in sets.items()}
    preds = {}
    major = np.bincount(y["train"]).argmax()
    preds["majority_class"] = {k: np.full(len(y[k]), major) for k in ("test", "field")}
    for name, col, c in (("colour_histogram_lr", 0, 10.0), ("frozen_backbone_lr", 1, 0.05)):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=600))
        clf.fit(feats["train"][col], y["train"])
        preds[name] = {k: clf.predict(feats[k][col]) for k in ("test", "field")}
        print(name, "done", flush=True)
    np.savez(ROOT / "eval/results/baseline_preds.npz", **{f"{n}__{k}": v for n, d in preds.items() for k, v in d.items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
