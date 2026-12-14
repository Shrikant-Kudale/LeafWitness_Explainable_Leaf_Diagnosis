"""Single source of truth -> frontend/src/generated/config.json and the sample photos."""
import json, sys
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from configs.settings import thresholds  # noqa: E402

SAMPLES = [("test", "Apple___Cedar_apple_rust"), ("test", "Tomato___Late_blight"), ("test", "Corn_(maize)___Common_rust_"),
           ("test", "Grape___Black_rot"), ("test", "Potato___healthy"), ("field", "Tomato___Septoria_leaf_spot"),
           ("field", "Apple___Apple_scab")]


def load(p):
    return json.loads((ROOT / p).read_text())


def main(data: Path | None):
    split = load("models/split.json")
    classes = split["classes"]
    out = ROOT / "frontend/public/samples"
    if data:
        samples = []
        for n, (part, cls) in enumerate(SAMPLES):
            item = next(i for i in split[part] if classes[i["label"]] == cls)  # first by hash: not hand-picked
            im = Image.open(data / item["path"]).convert("RGB")
            im.thumbnail((512, 512))
            im.save(out / f"{n}.jpg", quality=92)
            crop, cond = cls.split("___")
            kind = "lab" if part == "test" else "field"
            samples.append({"file": f"/samples/{n}.jpg", "class_name": cls, "source": item["path"],
                            "title": f"{crop.split('_(')[0]} {cond.replace('_', ' ').strip().lower()} ({kind})"})
        (out / "manifest.json").write_text(json.dumps(samples, indent=1))
    available = None
    counts_file = ROOT / "data/class_counts.json"
    if data:
        counts_file.write_text(json.dumps({c: len(list((data / "pv/raw/color" / c).iterdir())) for c in classes}))
    available = json.loads(counts_file.read_text())
    train = Counter(i["label"] for i in split["train"])
    g = split["grouping"]
    cfg = {"classes": classes, "thresholds": thresholds(), "notes": load("data/knowledge.json"),
           "metrics": load("eval/results/metrics.json"), "retrieval": load("eval/results/retrieval.json"),
           "samples": load("frontend/public/samples/manifest.json"),
           "dataset": {"seed": split["seed"], "leaf_map_share": g["leaf_map"] / sum(g.values()),
                       "counts": [{"class_name": c, "train": train[i], "available": available[c]} for i, c in enumerate(classes)]}}
    (ROOT / "frontend/src/generated/config.json").write_text(json.dumps(cfg, separators=(",", ":")))
    print("config written")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
