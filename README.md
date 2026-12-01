# Pretraining, not paired optical data, for SAR-only land-cover segmentation

Code, configurations and per-seed results for the IGARSS 2027 submission. A web-pretrained DINOv3 ViT-L/16, adapted
with LoRA on SAR labels alone, outperforms optical–SAR co-training (MetaRS) on EarthMiss and WHU-OPT-SAR. Paired
optical images add little once the encoder is strong. Optical **class prototypes**, computed once from unpaired
optical images, help where SAR conflates classes that optical imagery separates (EarthMiss farmland vs. bare land),
and three statistics computed before training indicate when that is the case.

## Layout

```
sar_optical_prototype/     the package
  data/                    EarthMiss and WHU-OPT-SAR download, splits, conversion; tiles, crops, augmentation
  models/                  ResNet-50, DINOv3 + LoRA, Semantic FPN, and the configurable segmenter
  baselines/metars/        MetaRS: fusion, alignment losses, covariance mask, released-checkpoint loader
  prototypes/              prototype computation, the prototype loss (eq. 1), the three criteria
  train.py  evaluate.py    training and SAR-only evaluation (official sliding-window protocol)
  distill.py               pixel distillation from an optical-input model
  logit_adjust.py          post-hoc logit adjustment
  analysis.py              farmland confusion and per-tile gains
configs/                   one file per table row: baselines/, finetune/, prototypes/ (em_ = EarthMiss, whu_ = WHU)
scripts/                   Modal entry points (data, prototypes, training, analyses, MetaRS reproduction, tests)
figures/                   Figs. 1-3
results/                   per-seed test metrics and analysis outputs behind every number in the paper
tests/                     unit and end-to-end tests on a synthetic dataset
```

## Setup

```bash
pip install -e .            # Python >= 3.10
export HF_TOKEN=...         # DINOv3 weights are gated on Hugging Face: accept the licence first
pytest -q                   # synthetic data, CPU, no download
```

All experiments ran on [Modal](https://modal.com) (one L40S per run, ~1.5 h for a ViT run). Every script in
`scripts/` is a thin wrapper around a `python -m sar_optical_prototype.<module>` command, which runs the same way on
any machine with a GPU.

## Data

```bash
python -m sar_optical_prototype.data.earthmiss fetch-processed --out data/earthmiss   # converted arrays (HF Hub)
python -m sar_optical_prototype.data.earthmiss download --out data/raw                # or the Zenodo zip ...
python -m sar_optical_prototype.data.earthmiss convert --source data/raw/EarthMiss.zip --out data/earthmiss
python -m sar_optical_prototype.data.whu download --raw data/whu_raw
python -m sar_optical_prototype.data.whu convert --raw data/whu_raw --out data/whu      # scene split, seed 0
```

EarthMiss keeps its official city split. WHU-OPT-SAR is split by scene (70/10/20), so its numbers are not comparable
with published random-patch splits. On Modal: `modal run scripts/prepare_data.py --dataset earthmiss|whu`.

## Reproducing the tables

Train a row's config, then score its final checkpoint on test (the paper reports `final.pt`; validation does not
rank models consistently with test on EarthMiss):

```bash
python -m sar_optical_prototype.train --config configs/finetune/em_web_lora.yaml --seed 0
python -m sar_optical_prototype.evaluate --run runs/metars_r1_vit_web/seed0 --ckpt final.pt --split test --final
# WHU-OPT-SAR: EO_DATASET=whu and a whu_ config. On Modal, both steps in one call:
modal run --detach scripts/train.py --config finetune/em_web_lora.yaml --seed 0
```

| Paper | Config |
|---|---|
| Table 1, ResNet-50 SAR only / MetaRS | `baselines/{em,whu}_resnet_sar`, `baselines/{em,whu}_metars` |
| Table 1, MetaRS with DINOv3-sat. shared encoder (and without its alignment losses) | `baselines/{em,whu}_metars_dinov3_sat`, `baselines/em_metars_dinov3_sat_noalign` |
| Table 1, DINOv3-sat. + LoRA / DINOv3-web frozen / DINOv3-web + LoRA | `finetune/{em,whu}_sat_lora`, `finetune/{em,whu}_web_frozen`, `finetune/{em,whu}_web_lora` |
| Table 1, + pixel distillation | `finetune/em_web_optical` (teacher), then `distill.py`, then `finetune/em_web_kd` |
| Tables 1–2, + class prototypes (optical) / SAR prototypes / random anchors | `prototypes/{em,whu}_optical`, `prototypes/{em,whu}_sar`, `prototypes/em_random` |
| Table 2, WHU with 10% of scenes / Water made rare | `prototypes/whu_scenes10_*`, `prototypes/whu_waterrare_*` |
| Sec. 2.3, attraction-only loss | `prototypes/em_attract_only` |
| Fig. 2, optical-input reference | `finetune/em_web_optical` |

Prototype configs need the prototype file first:
`python -m sar_optical_prototype.prototypes.compute --data data/earthmiss --out data/earthmiss/prototypes_web_l23.pt`
(`modal run scripts/compute_prototypes.py --dataset earthmiss|whu`; for Water made rare add
`--hide prototypes/whu_waterrare_plain.yaml`).

`python results/tables.py` rebuilds the retrained rows of Table 1 and the top of Table 2 from the per-seed files in
`results/`. Each config's `name` is the run name of those files.

## Analyses (Sec. 3.2)

| Number | Command | Result file |
|---|---|---|
| Separation ratio, reachability, precision (Table 2, bottom) | `python -m sar_optical_prototype.prototypes.criteria results/prototypes/earthmiss_prototypes_web_l23.json Agricultural Barren` | `results/prototypes/` |
| Minimum angle between SAR class prototypes, plain vs. prototypes | `prototypes.compute --ckpt <final.pt>` | `results/prototypes/trained_*` |
| Logit adjustment (Water 9 → 16–17; Agricultural 8.6 → 9.0) | `modal run scripts/analysis.py --task logit-adjust --runs ...` | `results/logit_adjust/` |
| Agricultural pixels assigned to Barren; tiles where prototypes help; Fig. 3 | `modal run scripts/analysis.py --task farmland` | `results/farmland/` |

## MetaRS reproduction (Sec. 3.1)

`scripts/official_checkpoint.py` compares against the authors' code ([Yi-Heng/EarthMiss](https://github.com/Yi-Heng/EarthMiss),
pinned commit):

- `--task released`: the released checkpoint scored through our pipeline (test 31.6; 31.8 published);
- `--task equivalence`: the same data, predictions, loss terms and gradients as the official model (CPU, fp32);
- `--task train-official`: the official `train.py` retrained from scratch (seed 2333; test 25.2 at step 15,000).

Results: `results/official/`.

## Figures

`figures/fig1_architecture.py` (needs the EarthMiss test arrays), `figures/fig2_perclass.py` (from `results/`) and
`figures/fig3_maps.py` (from saved test predictions; run by `scripts/analysis.py --task farmland`).

## Citation

```bibtex
@inproceedings{auyeung2027pretraining,
  title     = {Pretraining, not Paired Optical Data, for {SAR}-only Land-Cover Segmentation},
  author    = {Au-Yeung, Autinn},
  booktitle = {IEEE International Geoscience and Remote Sensing Symposium (IGARSS)},
  year      = {2027},
  note      = {Under review}
}
```

EarthMiss: Zhou et al., 2026 (CC BY 4.0). WHU-OPT-SAR: Li et al., 2022. DINOv3: Siméoni et al., 2025.
