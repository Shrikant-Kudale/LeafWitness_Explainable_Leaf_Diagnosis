"""Leaf-grouped train/val/test split of PlantVillage, plus the PlantDoc field set."""
import hashlib, json, os, re, sys
from pathlib import Path

SEED = 42
CAPS = {"train": 260, "val": 50, "test": 100}
FIELD_MAP = {
    "Apple Scab Leaf": "Apple___Apple_scab", "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust", "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot", "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight", "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy", "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight", "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy", "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy", "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot", "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot", "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato mold leaf": "Tomato___Leaf_Mold",
    "grape leaf": "Grape___healthy", "grape leaf black rot": "Grape___Black_rot",
}


def h(s: str) -> int:
    return int(hashlib.sha256(f"{SEED}:{s}".encode()).hexdigest(), 16)


def group_of(path: Path, leaf_map: dict) -> tuple[str, str]:
    cls, name = path.parent.name, path.name
    stem = os.path.splitext(name.split("___", 1)[-1])[0].strip()
    for value in leaf_map.get(stem.lower(), []):
        if value.startswith(cls + ":::"):
            return f"{cls}/leaf/{value}", "leaf_map"
    # Fallback: consecutive shot numbers are usually the same leaf, so keep blocks of 10 together.
    m = re.match(r"(.*?)(\d+)\D*$", stem)
    if m:
        return f"{cls}/block/{m.group(1)}{int(m.group(2)) // 10}", "shot_block"
    return f"{cls}/file/{stem}", "file"


def main(data: Path, out: Path) -> None:
    leaf_map = json.loads((data / "pv/leaf-map.json").read_text())
    classes = sorted(p.name for p in (data / "pv/raw/color").iterdir())
    splits = {"train": [], "val": [], "test": []}
    how = {"leaf_map": 0, "shot_block": 0, "file": 0}
    groups = {k: set() for k in splits}
    for ci, cls in enumerate(classes):
        buckets: dict[str, list] = {k: [] for k in splits}
        for f in (data / "pv/raw/color" / cls).iterdir():
            g, method = group_of(f, leaf_map)
            how[method] += 1
            r = h(g) % 100
            buckets["train" if r < 70 else "val" if r < 80 else "test"].append((h(f.name), str(f.relative_to(data)), g))
        for split, items in buckets.items():
            for _, rel, g in sorted(items)[: CAPS[split]]:
                splits[split].append({"path": rel, "label": ci, "group": g})
                groups[split].add(g)
    assert not (groups["train"] & groups["test"]) and not (groups["train"] & groups["val"])
    field = []
    for folder, cls in FIELD_MAP.items():
        for part in ("train", "test"):
            d = data / "pd" / part / folder
            if d.is_dir():
                field += [{"path": str(f.relative_to(data)), "label": classes.index(cls), "group": f.name}
                          for f in sorted(d.iterdir())]
    out.write_text(json.dumps({"seed": SEED, "classes": classes, "grouping": how, "field": field, **splits}))
    print({k: len(v) for k, v in splits.items()}, "field", len(field), how)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
