# Results

Every number in the paper comes from a file here. Run names are the `name` keys of `configs/` (e.g.
`metars_r1_vit_web` = `configs/finetune/em_web_lora.yaml`); `_s<k>` is the seed. `python results/tables.py` prints
the retrained rows of Table 1 and the top of Table 2.

| Folder | Content | Paper |
|---|---|---|
| `earthmiss/`, `whu/` | test metrics of `final.pt`: mIoU, per-class IoU and F1, confusion matrix (official sliding window) | Tables 1–2, Fig. 2 |
| `prototypes/<dataset>_prototypes_web_l23*.json` | frozen prototype reports: angles per modality, nearest-prototype confusions on validation tokens | Table 2 (bottom), Sec. 2.3 |
| `prototypes/trained_*.json` | SAR prototype angles of trained models (minimum angle: plain 6.2, with prototypes 18.0) | Sec. 3.2 |
| `logit_adjust/` | logit adjustment: tau chosen on validation, test metrics with and without it | Sec. 3.2 |
| `farmland/confusion_rows_3seeds.json` | Agricultural and Barren rows of the test confusion, plain vs. prototypes, three seeds | Sec. 3.2 (74%) |
| `farmland/tile_gains_seed0.json` | Agricultural IoU per test tile with >= 15% farmland, seed 0 (the tiles of Fig. 3) | Sec. 3.2, Fig. 3 |
| `official/released_{test,val}.json` | the authors' released MetaRS checkpoint through our pipeline | Sec. 3.1 (31.6) |
| `official/equivalence.json` | data, logits, losses and gradients vs. the official code | Sec. 3.1 |
| `official/train_official_seed2333_scores.txt` | the official `train.py` retrained, test and validation mIoU of each saved checkpoint | Sec. 3.1 (25.2) |

Seeds: three on EarthMiss (one for the frozen, optical-input, distillation, random-anchor and attraction-only runs,
two for MetaRS without alignment losses); two or one on WHU-OPT-SAR, as in the table notes.
