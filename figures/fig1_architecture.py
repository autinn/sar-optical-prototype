"""Fig. 1: (a) MetaRS co-training, whose shared encoder our variant replaces with DINOv3 + LoRA; (b) our model,
DINOv3 + LoRA on SAR with class-prototype alignment. Thumbnails are a real EarthMiss test tile (index TILE).

    EM_DATA=data/earthmiss python figures/fig1_architecture.py    # -> figures/fig1_architecture.pdf / .png"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle, Circle

HERE = Path(__file__).resolve().parent
import os
DATA = Path(os.environ.get("EM_DATA", HERE.parent / "data" / "earthmiss"))
OUT = HERE / "fig1_architecture"
TILE, ROW, COL = 165, 512, 256
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 4.8, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})

INK = "#1f2937"
TB, TBF = "#3567b0", "#dbe8fb"        # test-time: border, fill
TR, TRF = "#d9822b", "#fdebd7"        # training-only
LS, LSF = "#c94a4a", "#fbdcdc"        # losses
NAVY = "#1e2a44"
PAL = np.array([[128, 128, 128], [220, 20, 60], [255, 215, 0], [30, 144, 255], [160, 82, 45], [34, 139, 34],
                [154, 205, 50], [255, 105, 180]], np.uint8)
CLASS_COLORS = [tuple(c / 255) for c in PAL]

# ---------- data thumbnails ----------
sar = np.asarray(np.load(DATA / "test_sar.npy", mmap_mode="r")[TILE, ROW:ROW + 512:2, COL:COL + 512:2], np.float32)
rgb = np.asarray(np.load(DATA / "test_rgb.npy", mmap_mode="r")[TILE, ROW:ROW + 512:2, COL:COL + 512:2])
msk = np.asarray(np.load(DATA / "test_mask.npy", mmap_mode="r")[TILE, ROW:ROW + 512:2, COL:COL + 512:2])
lab = PAL[np.clip(msk, 0, 7)]
sar = np.log1p(sar); sar = np.clip((sar - np.percentile(sar, 2)) / (np.percentile(sar, 99) - np.percentile(sar, 2)), 0, 1)

fig = plt.figure(figsize=(7.16, 2.75))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 38.4); ax.axis("off"); ax.set_aspect("equal")


def rbox(x, y, w, h, fc, ec, lw=0.7, ls="-", r=0.6, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def label(x, y, s, size=None, bold=False, color=INK, ha="center", va="center", z=5, **kw):
    ax.text(x, y, s, ha=ha, va=va, color=color, fontsize=size or plt.rcParams["font.size"],
            fontweight="bold" if bold else "normal", zorder=z, linespacing=1.1, **kw)


def module(x, y, w, h, s, test=True, bold=True, size=None):
    rbox(x, y, w, h, TBF if test else TRF, TB if test else TR, lw=0.8)
    label(x + w / 2, y + h / 2, s, bold=bold, size=size)


def trap(x, y, w, h, s, test=True, frozen=False, inset=0.22, fc=None):
    """Encoder trapezoid, wide side on the left; centre (x + w/2, y)."""
    d = h * inset
    pts = [(x, y - h / 2), (x + w, y - h / 2 + d), (x + w, y + h / 2 - d), (x, y + h / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc or (TBF if test else TRF), ec=TB if test else TR, lw=0.8, zorder=2,
                         joinstyle="round"))
    label(x + w / 2 + (0.5 if frozen else 0), y, s, bold=True)
    if frozen:
        label(x + 1.1, y + h / 2 - 1.3, "❄", size=6.5, color=TB)


def thumb(img, x, y, s, cmap=None, ec=INK):
    ax.imshow(img, extent=(x, x + s, y, y + s), cmap=cmap, zorder=3, interpolation="nearest")
    ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=ec, lw=0.5, zorder=4))


def arr(p, q, test=True, color=None, lw=None, rad=0.0, both=False):
    c = color or (INK if test else INK)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=4.5, color=c,
                                 lw=lw or (0.8 if test else 0.7), ls="-" if test else (0, (3, 2)),
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=6))


def cube(x, y, s, color):
    """Small isometric feature cube, front face lower-left corner at (x, y)."""
    o = s * 0.35
    ax.add_patch(Polygon([(x, y), (x + s, y), (x + s, y + s), (x, y + s)], fc=color, ec=INK, lw=0.35, zorder=4))
    ax.add_patch(Polygon([(x, y + s), (x + o, y + s + o), (x + s + o, y + s + o), (x + s, y + s)], fc=color, ec=INK,
                         lw=0.35, zorder=4, alpha=0.75))
    ax.add_patch(Polygon([(x + s, y), (x + s + o, y + o), (x + s + o, y + s + o), (x + s, y + s)], fc=color, ec=INK,
                         lw=0.35, zorder=4, alpha=0.55))
    for k in (1, 2):
        ax.plot([x + k * s / 3] * 2, [y, y + s], color=INK, lw=0.2, zorder=5)
        ax.plot([x, x + s], [y + k * s / 3] * 2, color=INK, lw=0.2, zorder=5)


def tab(x, y, s):
    rbox(x, y, len(s) * 0.98 + 1.6, 2.4, NAVY, NAVY, r=0.5, z=6)
    label(x + 0.8, y + 1.2, s, size=7, bold=True, color="white", ha="left", z=7)


# ---------- legend ----------
rbox(13, 35.4, 74, 2.5, "white", "#9aa3af", lw=0.5, r=0.5)
lx, ly = 14.5, 36.65
ax.add_patch(FancyArrowPatch((lx, ly), (lx + 4, ly), arrowstyle="-|>", mutation_scale=4.5, color=INK, lw=0.8))
label(lx + 4.6, ly, "Data flow (also at test)", ha="left")
lx += 19
ax.add_patch(FancyArrowPatch((lx, ly), (lx + 4, ly), arrowstyle="-|>", mutation_scale=4.5, color=INK, lw=0.7, ls=(0, (3, 2))))
label(lx + 4.6, ly, "Training-only flow", ha="left")
lx += 16
rbox(lx, ly - 0.6, 2.4, 1.2, TBF, TB, r=0.3); label(lx + 3, ly, "Test-time components", ha="left")
lx += 16
rbox(lx, ly - 0.6, 2.4, 1.2, TRF, TR, r=0.3); label(lx + 3, ly, "Training only", ha="left")
lx += 11.5
label(lx, ly, "❄", size=6.5, color=TB); label(lx + 0.9, ly, "Frozen (+ LoRA)", ha="left")

# =================== (a) MetaRS co-training ===================
rbox(0.5, 0.6, 49.3, 33.6, "white", "#4b5563", lw=0.8, r=0.8)
tab(1.3, 32.0, "(a) MetaRS Co-training")

yo, ym, ys = 25.5, 18.3, 11.1          # optical, shared, SAR rows
label(5.0, 29.4, "Optical (train only)", bold=True, size=4.4)
thumb(rgb, 2.0, yo - 3.2, 6.0)
label(5.0, ys + 3.6, "SAR (train + test)", bold=True, size=4.4)
thumb(sar, 2.0, ys - 3.2, 6.0, cmap="gray")

trap(10.5, yo, 6.6, 5.4, "Optical\nEncoder", test=False)
trap(10.5, ys, 6.6, 5.4, "SAR\nEncoder")
trap(10.5, ym, 6.6, 6.0, "Shared\nEncoder", fc="#fff7c2")
label(10.6, ym - 3.6, "ResNet-50, or DINOv3+LoRA in E4", size=3.5, color=TB, ha="left")

# inputs: each image -> its own encoder AND the shared encoder (parallel)
arr((8.0, yo), (10.5, yo), test=False)
arr((8.0, ys), (10.5, ys))
arr((8.0, yo - 1.2), (10.5, ym + 1.2), test=False)
arr((8.0, ys + 1.2), (10.5, ym - 1.2))

# shared features of each modality + alignment losses between them
cube(19.3, ym + 1.0, 1.9, "#f7c99a")    # shared(optical)
cube(19.3, ym - 3.0, 1.9, "#9cc1ef")    # shared(SAR)
arr((17.1, ym + 0.6), (19.2, ym + 1.9), test=False)
arr((17.1, ym - 0.6), (19.2, ym - 2.0))
rbox(22.3, ym - 3.0, 8.0, 6.0, LSF, LS, lw=0.7, ls=(0, (3, 2)))
label(26.3, ym + 1.9, "Alignment losses", size=4.2, bold=True, color=LS)
label(26.3, ym - 0.6, "$\\mathcal{L}_{early}$: covariance\n$\\mathcal{L}_{deep}$: MSE\nshared SAR vs optical", size=3.7)
arr((21.9, ym + 2.0), (22.3, ym + 1.0), test=False, color=LS)
arr((21.9, ym - 2.1), (22.3, ym - 1.4), test=False, color=LS)

# fusion per modality + fused-shared
module(31.0, yo - 1.6, 4.4, 3.2, "Fusion", test=False)
module(31.0, ym - 1.6, 4.4, 3.2, "Fuse\nshared", test=False)
module(31.0, ys - 1.6, 4.4, 3.2, "Fusion")
arr((17.1, yo), (31.0, yo), test=False)                     # optical specific -> optical fusion
arr((17.1, ys), (31.0, ys))                                 # SAR specific -> SAR fusion
arr((21.6, ym + 2.9), (31.0, yo - 0.9), test=False, rad=-0.15)    # shared(opt) -> optical fusion
arr((21.6, ym - 2.4), (31.0, ys + 0.9), rad=0.15)                 # shared(SAR) -> SAR fusion
arr((30.3, ym), (31.0, ym), test=False)                     # both shared -> fused-shared (via loss box region)

# decoders + outputs
for y, name, t in [(yo, "Optical\nDecoder", False), (ym, "Fused\nDecoder", False), (ys, "SAR\nDecoder", True)]:
    module(37.2, y - 1.8, 5.6, 3.6, name, test=t)
    arr((35.4, y), (37.2, y), test=t)
    thumb(lab, 44.6, y - 2.4, 4.8, ec=TB if t else TR)
    arr((42.8, y), (44.6, y), test=t)
label(40.0, yo + 3.0, "3 × cross-entropy (training)", size=3.9, color=TR)

# test-time strip
rbox(1.3, 1.3, 47.8, 5.6, "#f3f7fd", TB, lw=0.7, ls=(0, (3, 2)))
label(2.0, 6.2, "Test time (SAR only)", size=4.8, bold=True, color=TB, ha="left")
thumb(sar, 2.2, 1.8, 3.6, cmap="gray")
module(8.0, 3.4, 7.0, 1.8, "SAR Encoder", bold=False, size=4.0)
module(8.0, 1.5, 7.0, 1.6, "Shared Encoder", bold=False, size=4.0)
arr((5.8, 3.9), (8.0, 4.3)); arr((5.8, 3.0), (8.0, 2.3))
module(17.5, 2.3, 5.0, 2.6, "Fusion", bold=False, size=4.2)
arr((15.0, 4.3), (17.5, 4.0)); arr((15.0, 2.3), (17.5, 3.2))
module(25.5, 2.3, 7.0, 2.6, "SAR Decoder", bold=False, size=4.2)
arr((22.5, 3.6), (25.5, 3.6))
thumb(lab, 36.0, 1.8, 3.6, ec=TB)
arr((32.5, 3.6), (36.0, 3.6))
label(41.0, 3.6, "parallel encoders;\noptical never used", size=4.3, color=TB, ha="left")

# =================== (b) Our method ===================
rbox(50.6, 0.6, 48.9, 33.6, "white", "#4b5563", lw=0.8, r=0.8)
tab(51.4, 32.0, "(b) Our Method")

# training-only prototype branch (top)
rbox(51.6, 19.6, 25.0, 11.4, "#fff7ef", TR, lw=0.6, ls=(0, (3, 2)))
label(52.5, 29.4, "Optical images (train only, unpaired)", bold=True, size=4.2, ha="left")
thumb(rgb, 52.6, 21.0, 5.6)
trap(60.0, 24.0, 6.4, 5.2, "DINOv3\n(web)", test=False, frozen=True)
module(68.6, 22.3, 7.0, 3.4, "Class\naveraging", test=False)
arr((58.2, 24.0), (60.0, 24.0), test=False)
arr((66.4, 24.0), (68.6, 24.0), test=False)
label(64.0, 20.4, "computed once, before training", size=4.3, color=TR)

# 8 class prototypes
rbox(78.0, 27.6, 21.0, 4.3, TRF, TR, lw=0.7, ls=(0, (3, 2)))
label(88.5, 30.9, "8 Class Prototypes (block 23)", bold=True, size=5.0)
for k, c in enumerate(CLASS_COLORS):
    ax.add_patch(Circle((79.9 + k * 2.45, 28.75), 0.75, fc=c, ec=INK, lw=0.35, zorder=5))
arr((75.6, 24.0), (78.4, 27.6), test=False, rad=-0.2)

# pull / push sketch
rbox(78.0, 13.0, 21.0, 13.8, "#fff7ef", LS, lw=0.7, ls=(0, (3, 2)))
label(88.5, 25.6, "$\\mathcal{L}_{proto}$: pull to own class, push from others", size=4.1, bold=True, color=LS)
cx, cy, R = 83.6, 18.6, 4.4
own = 6                                 # Agricultural
for k, c in enumerate(CLASS_COLORS):
    a = np.pi / 2 + 2 * np.pi * k / 8
    r = 2.6 if k == own else R
    px, py = cx + r * np.cos(a), cy + r * np.sin(a)
    ax.add_patch(Circle((px, py), 0.7, fc=c, ec=INK, lw=0.35, zorder=6))
    if k == own:
        arr((cx + 0.8 * np.cos(a), cy + 0.8 * np.sin(a)), (px - 0.8 * np.cos(a), py - 0.8 * np.sin(a)),
            color="#111111", lw=1.0)
    else:
        ax.add_patch(FancyArrowPatch((cx + 0.9 * np.cos(a), cy + 0.9 * np.sin(a)), (px - 0.8 * np.cos(a), py - 0.8 * np.sin(a)),
                                     arrowstyle="<|-|>", mutation_scale=4.5, color=LS, lw=0.55, ls=(0, (2, 1.4)), zorder=5))
ax.add_patch(Rectangle((cx - 0.65, cy - 0.65), 1.3, 1.3, fc=CLASS_COLORS[own], ec=INK, lw=0.6, zorder=7))
lgx = 90.6
ax.add_patch(Rectangle((lgx - 0.5, 21.6), 1.0, 1.0, fc="#cccccc", ec=INK, lw=0.4)); label(lgx + 1.0, 22.1, "SAR token", ha="left", size=4.2)
ax.add_patch(Circle((lgx, 19.9), 0.55, fc="#cccccc", ec=INK, lw=0.4)); label(lgx + 1.0, 19.9, "class prototype", ha="left", size=4.2)
ax.add_patch(FancyArrowPatch((lgx - 1.2, 17.7), (lgx + 0.7, 17.7), arrowstyle="-|>", mutation_scale=4.5, color="#111111", lw=1.0))
label(lgx + 1.0, 17.7, "pull: own class", ha="left", size=4.2)
ax.add_patch(FancyArrowPatch((lgx - 1.2, 15.6), (lgx + 0.7, 15.6), arrowstyle="<|-|>", mutation_scale=4.5, color=LS, lw=0.55, ls=(0, (2, 1.4))))
label(lgx + 1.0, 15.6, "push: other 7", ha="left", size=4.2)
arr((88.5, 26.6), (88.5, 27.6), test=False, color=LS, both=True)

# SAR path (bottom)
by = 9.6
label(55.4, by + 5.3, "SAR (train + test)", bold=True, size=4.9)
thumb(sar, 52.6, by - 2.8, 5.6, cmap="gray")
module(59.3, by - 1.6, 5.4, 3.2, "1→3\nAdapter", size=4.4)
trap(65.4, by, 8.0, 7.2, "DINOv3\n(web)\n+ LoRA", frozen=True)
cols = ["#9cc1ef", "#a7d7a0", "#c8b6e2", "#f3c9a0"]
for k, c in enumerate(cols):
    cube(74.2, by - 4.0 + k * 2.15, 1.5, c)
label(75.3, by - 5.3, "blocks 4, 11, 17, 23", size=4.2)
module(79.6, by - 2.2, 8.6, 4.4, "Segmentation\nDecoder", size=4.4)
thumb(lab, 90.6, by - 2.8, 5.6, ec=TB)
arr((58.2, by), (59.3, by)); arr((64.7, by), (65.4, by)); arr((73.4, by), (74.1, by))
arr((76.4, by), (79.6, by)); arr((88.2, by), (90.6, by))
label(93.4, by - 3.8, "cross-entropy", size=4.0, color=TR)
# block-23 tokens feed the prototype loss
arr((75.8, by + 4.8), (80.2, 13.0), test=False, color=LS, rad=-0.15)
label(73.0, 14.6, "block-23 tokens", size=4.0, color=LS, ha="right")

# test-time bracket
ax.plot([59.6, 59.6, 96.2, 96.2], [2.6, 2.0, 2.0, 2.6], color=TB, lw=0.6)
label(77.9, 1.25, "Test time: prototype branch removed; a plain SAR-only segmenter", size=4.5, color=TB)

fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT.with_suffix(".pdf"))
