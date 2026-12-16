"""Fine-tune LeafNet on CPU. Writes models/leafnet.pt and eval/results/training.json."""
import json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent)]
from model import LeafNet  # noqa: E402

EPOCHS, BATCH, SEED = 4, 48, 42


def load(data: Path, items, size=256) -> torch.Tensor:
    def one(it):
        im = Image.open(data / it["path"]).convert("RGB").resize((size, size), Image.BOX)
        return np.asarray(im, dtype=np.uint8).copy()
    with ThreadPoolExecutor(4) as ex:
        return torch.from_numpy(np.stack(list(ex.map(one, items)))).permute(0, 3, 1, 2)


def main(data: Path, split_file: Path, weights: str) -> None:
    torch.manual_seed(SEED); random.seed(SEED); torch.set_num_threads(2)
    split = json.loads(split_file.read_text())
    xtr, xva = load(data, split["train"]), load(data, split["val"])
    ytr = torch.tensor([i["label"] for i in split["train"]]); yva = torch.tensor([i["label"] for i in split["val"]])
    # Aggressive geometry/colour jitter: the field photos differ mostly in framing and light.
    augment = v2.Compose([
        v2.RandomResizedCrop(224, scale=(0.5, 1.0), antialias=True), v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
        v2.RandomRotation(30, fill=110), v2.ColorJitter(0.35, 0.35, 0.3, 0.02),
        v2.RandomApply([v2.GaussianBlur(5, (0.1, 1.5))], p=0.2), v2.ToDtype(torch.float32, scale=True)])
    val_tf = v2.Compose([v2.Resize(224, antialias=True), v2.ToDtype(torch.float32, scale=True)])
    model = LeafNet(len(split["classes"]), weights)
    opt = torch.optim.AdamW(model.net.parameters(), lr=6e-4, weight_decay=0.05)
    steps = len(xtr) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=steps * EPOCHS, pct_start=0.2)
    history, best, start = [], 0.0, 0
    state_file = ROOT / "models/train_state.pt"
    if state_file.exists():  # resume after an interruption; delete the file to start over
        st = torch.load(state_file, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["rng"]); history, best, start = st["history"], st["best"], len(st["history"])
    for epoch in range(start, EPOCHS):
        model.train(); perm = torch.randperm(len(xtr)); total = 0.0; t = time.time()
        for s in range(steps):
            idx = perm[s * BATCH:(s + 1) * BATCH]
            x = torch.stack([augment(xtr[i]) for i in idx])
            _, logits = model.head(model.features(x))
            loss = F.cross_entropy(logits, ytr[idx], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); total += loss.item()
            if s % 40 == 0:
                print(f"epoch {epoch} step {s}/{steps} loss {loss.item():.3f} {time.time() - t:.0f}s", flush=True)
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(val_tf(xva[i:i + 64]))[0].argmax(1) for i in range(0, len(xva), 64)])
        acc = (pred == yva).float().mean().item()
        history.append({"epoch": epoch, "train_loss": total / steps, "val_accuracy": acc, "seconds": round(time.time() - t)})
        print(history[-1], flush=True)
        if acc >= best:
            best = acc; torch.save(model.state_dict(), ROOT / "models/leafnet.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": torch.get_rng_state(), "history": history, "best": best}, state_file.with_suffix(".tmp"))
        os.replace(state_file.with_suffix(".tmp"), state_file)
    (ROOT / "eval/results/training.json").write_text(json.dumps({"seed": SEED, "epochs": history, "batch": BATCH, "n_train": len(xtr)}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
