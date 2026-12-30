"""Draw docs/results.png from the saved test scores (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ROWS = [("Untrained model", "base"), ("TF-IDF baseline", "tfidf"), ("SFT", "sft"),
        ("SFT, then DPO", "dpo"), ("SFT, then GRPO", "grpo")]
INK, MUTED, BLUE, GRAY = "#0b0b0b", "#52514e", "#2a78d6", "#8a8984"


def load(arm: str) -> dict:
    if arm == "tfidf":
        return json.loads((ROOT / "results/tfidf.json").read_text(encoding="utf-8"))["test"]
    return json.loads((ROOT / f"results/{arm}_test.json").read_text(encoding="utf-8"))


plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
fig, ax = plt.subplots(figsize=(8, 3.5), dpi=200, facecolor="#fcfcfb")
ax.set_facecolor("#fcfcfb")
for y, (_, arm) in enumerate(ROWS):
    row = load(arm)
    value = 100 * row["balanced_accuracy"]
    low, high = (100 * edge for edge in row["balanced_accuracy_ci95"])
    color = GRAY if arm in ("base", "tfidf") else BLUE
    ax.plot([low, high], [y, y], color=color, lw=2, alpha=0.55, solid_capstyle="round")
    ax.plot(value, y, "o", ms=9, color=color, mec="#fcfcfb", mew=1.5)
    ax.text(high + 1.2, y, f"{value:.1f}%", va="center", color=INK, fontsize=10,
            bbox={"fc": "#fcfcfb", "ec": "none", "pad": 1})
ax.axvline(50, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
ax.text(50.6, -0.62, "guessing", color=MUTED, fontsize=9, va="center")
ax.set(xlim=(45, 95), ylim=(len(ROWS) - 0.5, -0.9), xticks=range(50, 100, 10))
ax.set_xticklabels([f"{tick}%" for tick in range(50, 100, 10)], color=MUTED, fontsize=9)
ax.set_yticks(range(len(ROWS)), [name for name, _ in ROWS], color=INK, fontsize=10)
ax.tick_params(length=0)
ax.grid(axis="x", color="#e4e3df", lw=0.8)
ax.set_axisbelow(True)
for side in ax.spines.values():
    side.set_visible(False)
ax.set_title("Balanced accuracy on 1,106 unseen test cases (line = 95% interval)", loc="left",
             color=INK, fontsize=11, pad=8)
fig.tight_layout()
fig.savefig(ROOT / "docs/results.png")
