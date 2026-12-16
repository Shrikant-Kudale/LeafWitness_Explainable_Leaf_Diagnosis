"""Re-scores the SAVED ONNX model (not the training objects) and writes eval/results/*.json plus plots."""
import io, json, platform, sys, time, datetime
from pathlib import Path

import numpy as np
import onnxruntime
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from configs.settings import thresholds  # noqa: E402
from leafwitness.adapters.classifier import OnnxClassifier  # noqa: E402
from leafwitness.core.policy import softmax  # noqa: E402
from leafwitness.core.preprocess import square_resize, to_tensor  # noqa: E402
from leafwitness.core.validation import quality_issues, quality_metrics  # noqa: E402

RES = ROOT / "eval/results"


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def run(model, data, items):
    logits, cams, quality = [], [], []
    for it in items:
        small = square_resize(rgb(data / it["path"]))
        quality.append(quality_metrics(small))
        l, c = model(to_tensor(small))
        logits.append(l); cams.append(c)
    return np.stack(logits), np.stack(cams), quality


def probs_of(logits, t):
    return np.stack([softmax(l, t) for l in logits])


def macro_f1(y, p):
    out = []
    for c in np.unique(y):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        out.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(out))


def score(y, p, groups, reps=2000):
    """Accuracy and macro-F1 with a 95% CI from a bootstrap over leaf groups (not single photos)."""
    rng = np.random.default_rng(42)
    ids = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    g = np.array([ids[x] for x in groups])
    right = np.bincount(g, weights=(y == p)); n = np.bincount(g)
    pick = rng.integers(0, len(n), (reps, len(n)))
    acc = right[pick].sum(1) / n[pick].sum(1)
    return {"accuracy": float((y == p).mean()), "ci95": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))],
            "macro_f1": macro_f1(y, p), "n": len(y)}


def selective(conf, correct, tau):
    m = conf >= tau
    return {"tau": round(float(tau), 3), "coverage": float(m.mean()), "accuracy_when_answered": float(correct[m].mean()) if m.any() else None}


def ece(conf, correct, bins=10):
    e, rows = 0.0, []
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
            rows.append([float(conf[m].mean()), float(correct[m].mean()), int(m.sum())])
    return float(e), rows


def patch_yaml(updates):
    p = ROOT / "configs/thresholds.yaml"
    lines = p.read_text().splitlines()
    for i, line in enumerate(lines):
        key = line.strip().split(":")[0]
        if key in updates:
            comment = line[line.index("#"):] if "#" in line else ""
            lines[i] = f"  {key}: {updates[key]}".ljust(26) + comment
    p.write_text("\n".join(lines) + "\n")
    thresholds.cache_clear()


def main(data: Path):
    split = json.loads((ROOT / "models/split.json").read_text())
    model = OnnxClassifier(ROOT / "frontend/public/model/leafnet.onnx")
    ys = {k: np.array([i["label"] for i in split[k]]) for k in ("val", "test", "field")}
    out = {k: run(model, data, split[k]) for k in ys}

    # --- choose temperature and cutoffs on VALIDATION only ---
    grid = np.arange(0.3, 3.01, 0.02)
    nll = [-np.log(probs_of(out["val"][0], t)[np.arange(len(ys["val"])), ys["val"]] + 1e-12).mean() for t in grid]
    temp = round(float(grid[int(np.argmin(nll))]), 2)
    pv = probs_of(out["val"][0], temp)
    cv, ok = pv.max(1), pv.argmax(1) == ys["val"]
    tau = next((float(t) for t in np.arange(0.70, 0.999, 0.01) if (cv >= t).any() and ok[cv >= t].mean() >= 0.99), 0.99)
    q = {k: np.array([m[k] for m in out["val"][2]]) for k in out["val"][2][0]}
    limits = {"min_brightness": round(float(np.percentile(q["brightness"], 0.5)) * 0.8),
              "max_brightness": round(min(250.0, float(np.percentile(q["brightness"], 99.5)) * 1.1)),
              "min_sharpness": round(float(np.percentile(q["sharpness"], 0.5))),
              "min_leaf_fraction": round(float(np.percentile(q["leaf_fraction"], 0.5)), 2)}
    patch_yaml({"temperature": temp, "abstain_below": round(tau, 2), **limits})
    tau = round(tau, 2)

    # --- report on test and field ---
    base = np.load(RES / "baseline_preds.npz")
    metrics = {"temperature": temp, "tau": tau, "quality_limits": limits, "sets": {}}
    for k in ("test", "field"):
        p = probs_of(out[k][0], temp); conf, pred = p.max(1), p.argmax(1); correct = pred == ys[k]
        groups = [i["group"] for i in split[k]]
        ladder = {n: score(ys[k], base[f"{n}__{k}"], groups) for n in ("majority_class", "colour_histogram_lr", "frozen_backbone_lr")}
        ladder["fine_tuned"] = score(ys[k], pred, groups)
        e, rows = ece(conf, correct)
        e1, _ = ece(probs_of(out[k][0], 1.0).max(1), correct)
        rejected = np.array([bool(quality_issues(m, limits)) for m in out[k][2]])
        answered = (conf >= tau) & ~rejected
        metrics["sets"][k] = {
            "ladder": ladder, "ece": e, "ece_uncalibrated": e1, "reliability": rows,
            "rejected_by_quality_gate": float(rejected.mean()),
            "gate": {"coverage": float(answered.mean()), "accuracy_when_answered": float(correct[answered].mean()) if answered.any() else None},
            "selective_curve": [selective(conf, correct, t) for t in np.arange(0.0, 0.991, 0.03)],
            "per_class": {split["classes"][c]: {"n": int((ys[k] == c).sum()), "recall": float(correct[ys[k] == c].mean())}
                          for c in np.unique(ys[k])}}

    # --- faithfulness: does removing the highlighted pixels hurt more than removing random ones? ---
    rng = np.random.default_rng(42)
    pick = rng.choice(len(ys["test"]), 500, replace=False)
    drops = {"highlighted": [], "random": []}
    for i in pick:
        small = square_resize(rgb(data / split["test"][i]["path"]))
        cam = out["test"][1][i]; top = int(out["test"][0][i].argmax())
        p0 = softmax(out["test"][0][i], temp)[top]
        k = 10  # 10 of 49 cells, about 20% of the image
        for name, cells in (("highlighted", np.argsort(-cam.ravel())[:k]), ("random", rng.choice(49, k, replace=False))):
            img = small.copy(); fill = small.reshape(-1, 3).mean(0)
            for c in cells:
                r, col = divmod(int(c), 7); img[r * 32:(r + 1) * 32, col * 32:(col + 1) * 32] = fill
            drops[name].append(p0 - softmax(model(to_tensor(img))[0], temp)[top])
    diff = np.array(drops["highlighted"]) - np.array(drops["random"])
    boot = diff[rng.integers(0, len(diff), (2000, len(diff)))].mean(1)
    metrics["faithfulness"] = {"n": len(pick), "masked_share": 10 / 49,
                               "mean_drop_highlighted": float(np.mean(drops["highlighted"])),
                               "mean_drop_random": float(np.mean(drops["random"])),
                               "difference_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}

    # --- fault injection ---
    faults = {"clean": lambda im: im, "blur r=2": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
              "blur r=5": lambda im: im.filter(ImageFilter.GaussianBlur(5)),
              "brightness x0.4": lambda im: ImageEnhance.Brightness(im).enhance(0.4),
              "brightness x1.6": lambda im: ImageEnhance.Brightness(im).enhance(1.6)}
    def jpeg(im):
        b = io.BytesIO(); im.save(b, "JPEG", quality=10); return Image.open(b).convert("RGB")
    faults["jpeg q=10"] = jpeg
    metrics["faults"] = {}
    for name, fn in faults.items():
        acc, rej, ans, right = [], [], 0, 0
        for i in pick:
            small = square_resize(np.asarray(fn(Image.open(data / split["test"][i]["path"]).convert("RGB"))))
            bad = bool(quality_issues(quality_metrics(small), limits))
            p = softmax(model(to_tensor(small))[0], temp); good = p.argmax() == ys["test"][i]
            acc.append(good); rej.append(bad)
            if not bad and p.max() >= tau:
                ans += 1; right += good
        metrics["faults"][name] = {"accuracy": float(np.mean(acc)), "rejected": float(np.mean(rej)),
                                   "coverage": ans / len(pick), "accuracy_when_answered": right / ans if ans else None}

    # --- latency ---
    times = {"preprocess": [], "inference": []}
    sample = rgb(data / split["test"][0]["path"])
    for _ in range(200):
        t0 = time.perf_counter(); x = to_tensor(square_resize(sample)); t1 = time.perf_counter(); model(x); t2 = time.perf_counter()
        times["preprocess"].append((t1 - t0) * 1000); times["inference"].append((t2 - t1) * 1000)
    metrics["latency_ms"] = {k: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))} for k, v in times.items()}
    metrics["environment"] = {"measured": datetime.date.today().isoformat(), "cpu_threads": 2, "python": platform.python_version(),
                              "onnxruntime": onnxruntime.__version__, "input": "256x256 JPEG"}
    (RES / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: {n: round(v["accuracy"], 4) for n, v in s["ladder"].items()} for k, s in metrics["sets"].items()}))
    print("temp", temp, "tau", tau, limits, metrics["faithfulness"], metrics["latency_ms"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
