"""Fig. 2: per-class test IoU on EarthMiss, means over seeds from results/earthmiss (hollow circles: the same model
trained and tested on optical images, an upper reference for the SAR models).

    python figures/fig2_perclass.py    # -> figures/fig2_perclass.pdf

Fonts are embedded as TrueType (pdf.fonttype 42), as the IGARSS kit asks; marker shapes keep series apart in print.
"""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "earthmiss"
CLASSES = ["Background", "Building", "Road", "Water", "Barren", "Forest", "Agricultural", "Playground"]
SERIES = [  # label, run, marker, colour, filled
    ("ResNet-50, SAR only (retrained)", "metars_r1_baseline", "s", "#E69F00", True),
    ("DINOv3 + LoRA", "metars_r1_vit_web", "o", "#0072B2", True),
    ("+ optical prototypes", "metars_r1_vit_web_proto_nce", "D", "#D55E00", True),
    ("Optical input (reference)", "metars_r1_vit_web_optical", "o", "#222222", False),
]


def per_class(run):
    files = sorted(RESULTS.glob(f"{run}_s[0-9].json"))
    return [round(statistics.mean(json.loads(f.read_text())["iou"][c] for f in files), 1) for c in CLASSES]


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 7})
    series = [(label, per_class(run), m, c, f) for label, run, m, c, f in SERIES]
    order = sorted(range(len(CLASSES)), key=lambda i: series[1][1][i])   # weakest class at the bottom
    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    for row, i in enumerate(order):
        vals = [s[1][i] for s in series]
        ax.plot([min(vals), max(vals)], [row, row], color="#d0d0d0", lw=1.0, zorder=1)
    for label, vals, marker, colour, filled in series:
        ax.scatter([vals[i] for i in order], range(len(order)), marker=marker, s=22 if marker != "D" else 18,
                   facecolor=colour if filled else "white", edgecolor=colour, linewidth=1.0, zorder=3, label=label)
    ax.set_yticks(range(len(order)), [CLASSES[i] for i in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Test IoU (%)")
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, 1.30), ncol=2, frameon=False, fontsize=6.5,
              handletextpad=0.3, columnspacing=0.8)
    fig.savefig(HERE / "fig2_perclass.pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
