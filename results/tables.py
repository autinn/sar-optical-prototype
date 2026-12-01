"""Rebuild the retrained rows of Table 1 and the top of Table 2 from the per-seed test results in this folder.

    python results/tables.py

Each cell is the mean (and s.d. over seeds where there are several) of test mIoU, or of one class's IoU, of the
final checkpoint; the files are written by scripts/train.py (one per run and seed).
"""

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent

TABLE1 = [  # row, EarthMiss run, WHU-OPT-SAR run
    ("ResNet-50, SAR only", "metars_r1_baseline", "metars_whu_r1_baseline"),
    ("MetaRS", "metars_r6_full", "metars_whu_r6_full"),
    ("MetaRS, DINOv3-sat. shared", "metars_e4_lora_shared_mbn", "metars_whu_e4_lora_shared_mbn"),
    ("  without alignment losses (text)", "metars_e4_noalign", None),
    ("DINOv3-sat. + LoRA", "metars_r1_vit", "metars_whu_r1_vit"),
    ("DINOv3-web, frozen", "metars_r1_vit_web_frozen", "metars_whu_r1_vit_web_frozen"),
    ("DINOv3-web + LoRA", "metars_r1_vit_web", "metars_whu_r1_vit_web"),
    ("  + pixel distillation", "metars_r1_vit_web_kd", None),
    ("  + class prototypes", "metars_r1_vit_web_proto_nce", "metars_whu_r1_vit_web_proto_nce"),
    ("  optical input (Fig. 2 reference)", "metars_r1_vit_web_optical", None),
]
TABLE2 = [  # setting, dataset folder, plain, SAR prototypes, optical prototypes, class (None = mIoU)
    ("EarthMiss", "earthmiss", "metars_r1_vit_web", "metars_r1_vit_web_proto_nce_sar", "metars_r1_vit_web_proto_nce", None),
    ("  Agricultural IoU", "earthmiss", "metars_r1_vit_web", "metars_r1_vit_web_proto_nce_sar", "metars_r1_vit_web_proto_nce",
     "Agricultural"),
    ("  random anchors (text)", "earthmiss", None, None, "metars_r1_vit_web_proto_nce_rand", None),
    ("WHU, all labels", "whu", "metars_whu_r1_vit_web", "metars_whu_r1_vit_web_proto_nce_sar", "metars_whu_r1_vit_web_proto_nce",
     None),
    ("WHU, 10% of scenes", "whu", "metars_whu_r1_vit_web_scenes10", "metars_whu_r1_vit_web_proto_nce_sar_scenes10",
     "metars_whu_r1_vit_web_proto_nce_scenes10", None),
    ("WHU, Water made rare", "whu", "metars_whu_r1_vit_web_waterrare", "metars_whu_r1_vit_web_proto_nce_sar_waterrare",
     "metars_whu_r1_vit_web_proto_nce_waterrare", None),
    ("  Water IoU", "whu", "metars_whu_r1_vit_web_waterrare", "metars_whu_r1_vit_web_proto_nce_sar_waterrare",
     "metars_whu_r1_vit_web_proto_nce_waterrare", "Water"),
]


def values(folder, run, cls=None):
    files = sorted((HERE / folder).glob(f"{run}_s[0-9].json"))
    return [json.loads(f.read_text())["iou"][cls] if cls else json.loads(f.read_text())["miou"] for f in files]


def cell(folder, run, cls=None):
    v = values(folder, run, cls) if run else []
    if not v:
        return "-"
    sd = f" ± {statistics.stdev(v):.1f}" if len(v) > 1 else ""
    return f"{statistics.mean(v):.1f}{sd} (n={len(v)})"


def main():
    print(f"{'Table 1':38} {'EarthMiss':22} WHU-OPT-SAR")
    for row, em, whu in TABLE1:
        print(f"{row:38} {cell('earthmiss', em):22} {cell('whu', whu) if whu else '-'}")
    print(f"\n{'Table 2':28} {'Plain':18} {'SAR':18} Optical")
    for row, folder, plain, sar, opt, cls in TABLE2:
        print(f"{row:28} {cell(folder, plain, cls):18} {cell(folder, sar, cls):18} {cell(folder, opt, cls)}")


if __name__ == "__main__":
    main()
