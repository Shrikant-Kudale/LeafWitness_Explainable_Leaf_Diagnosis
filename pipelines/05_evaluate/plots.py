"""Figures for the README, drawn only from eval/results/*.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/assets"
INK, LEAF, LESION = "#13241b", "#27633b", "#a53f17"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 180, "figure.facecolor": "white"})
m = json.loads((ROOT / "eval/results/metrics.json").read_text())
names = {"majority_class": "Majority class", "colour_histogram_lr": "Colour histogram + LR",
         "frozen_backbone_lr": "Frozen backbone + LR", "fine_tuned": "Fine-tuned network"}


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name); plt.close(fig)


fig, ax = plt.subplots(figsize=(8, 4))
y = np.arange(len(names))
for off, key, colour, lab in ((-0.19, "test", LEAF, "Lab photos (PlantVillage)"), (0.19, "field", LESION, "Field photos (PlantDoc)")):
    rows = [m["sets"][key]["ladder"][n] for n in names]
    acc = np.array([r["accuracy"] for r in rows])
    err = np.abs(np.array([r["ci95"] for r in rows]).T - acc)
    ax.barh(y + off, acc, 0.36, color=colour, label=lab, xerr=err, capsize=3)
    for i, a in enumerate(acc):
        ax.text(a + 0.025, y[i] + off, f"{a:.1%}", va="center", fontsize=9)
ax.set_yticks(y, names.values()); ax.invert_yaxis(); ax.set_xlim(0, 1.12); ax.set_xlabel("Accuracy (95% CI)")
ax.set_title("Baseline ladder"); ax.legend(frameon=False, loc="lower right")
save(fig, "baseline_ladder.png")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, key, title in zip(axes, ("test", "field"), ("Lab photos", "Field photos")):
    c = m["sets"][key]["selective_curve"]
    ax.plot([p["tau"] for p in c], [p["coverage"] for p in c], color=INK, label="Share answered")
    ax.plot([p["tau"] for p in c if p["accuracy_when_answered"] is not None],
            [p["accuracy_when_answered"] for p in c if p["accuracy_when_answered"] is not None], color=LEAF, label="Accuracy when answered")
    ax.axvline(m["tau"], color=LESION, ls="--", label=f"Cutoff {m['tau']}")
    ax.set_title(title); ax.set_xlabel("Confidence cutoff"); ax.set_ylim(0, 1.02)
axes[1].legend(frameon=False, fontsize=9)
save(fig, "threshold_sensitivity.png")

fig, ax = plt.subplots(figsize=(7, 2.8))
stages = list(m["latency_ms"])
ax.barh(stages, [m["latency_ms"][s]["p50"] for s in stages], color=LEAF, label="p50")
ax.scatter([m["latency_ms"][s]["p95"] for s in stages], stages, color=LESION, zorder=3, label="p95")
ax.set_xlabel("ms (Python engine, 2 CPU threads)"); ax.set_title("Latency by stage"); ax.legend(frameon=False)
save(fig, "latency.png")

fig, ax = plt.subplots(figsize=(8, 3.6))
f = m["faults"]
x = np.arange(len(f))
ax.bar(x - 0.2, [v["accuracy"] for v in f.values()], 0.4, color="#9db3a4", label="Accuracy if forced to answer")
ax.bar(x + 0.2, [v["coverage"] for v in f.values()], 0.4, color=INK, label="Share actually answered")
ax.scatter(x + 0.2, [v["accuracy_when_answered"] or 0 for v in f.values()], color=LESION, zorder=3, label="Accuracy when answered")
ax.set_xticks(x, f.keys(), fontsize=9); ax.set_ylim(0, 1.3); ax.set_title("Fault injection (500 lab photos)")
ax.legend(frameon=False, fontsize=9, ncols=3, loc="upper center")
save(fig, "fault_injection.png")
print("plots written")
