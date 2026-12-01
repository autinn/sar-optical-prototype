# SAR-Optical-Prototype

Code for *Pretraining, not Paired Optical Data, for SAR-only Land-Cover Segmentation* (IGARSS 2027, under review):
DINOv3 + LoRA fine-tuning on SAR, optical class-prototype alignment, and the MetaRS baseline.

## Installation
```bash
pip install -e .
export HF_TOKEN=...   # DINOv3 weights are gated on Hugging Face
```

## Dataset

[EarthMiss](https://zenodo.org/records/17231107) and [WHU-OPT-SAR](https://github.com/AmberHen/WHU-OPT-SAR-dataset). Convert them into the arrays the code reads:
```bash
python -m sar_optical_prototype.data.earthmiss fetch-processed --out data/earthmiss
python -m sar_optical_prototype.data.whu download && python -m sar_optical_prototype.data.whu convert
```
WHU-OPT-SAR is split by scene (seed 0), so test scenes are unseen during training.

## Train and Test
One config per table row in `./configs` (`baselines/`, `finetune/`, `prototypes/`; `em_` = EarthMiss, `whu_` = WHU-OPT-SAR).
```bash
python -m sar_optical_prototype.prototypes.compute --data data/earthmiss --out data/earthmiss/prototypes_web_l23.pt
python -m sar_optical_prototype.train --config configs/prototypes/em_optical.yaml --seed 0
python -m sar_optical_prototype.evaluate --run runs/metars_r1_vit_web_proto_nce/seed0 --split test --final
```
For WHU-OPT-SAR, set `EO_DATASET=whu`. The same steps run on [Modal](https://modal.com) via `./scripts`.

## Results
Per-seed test metrics and analysis outputs are in `./results`; `python results/tables.py` rebuilds Tables 1–2.
`scripts/official_checkpoint.py` reproduces the MetaRS comparison against the [official code](https://github.com/Yi-Heng/EarthMiss).

## Citation
```bibtex
@inproceedings{auyeung2027pretraining,
  title     = {Pretraining, not Paired Optical Data, for {SAR}-only Land-Cover Segmentation},
  author    = {Au-Yeung, Autinn},
  booktitle = {IEEE International Geoscience and Remote Sensing Symposium (IGARSS)},
  year      = {2027}
}
```
