"""Class lists of the two datasets. EO_DATASET=whu switches every class count and name to WHU-OPT-SAR;
set it for data preparation, training and evaluation alike (configs record it as `dataset`)."""

import os

# EarthMiss (Zhou et al., 2026): mask files store 1..8, 0 = unlabelled.
EARTHMISS_CLASSES = ["Background", "Building", "Road", "Water", "Barren", "Forest", "Agricultural", "Playground"]
# WHU-OPT-SAR (Li et al., 2022): label codes 10..70 in this order.
WHU_CLASSES = ["Farmland", "City", "Village", "Water", "Forest", "Road", "Others"]

DATASET = os.environ.get("EO_DATASET", "earthmiss")
if DATASET not in ("earthmiss", "whu"):
    raise ValueError(f"EO_DATASET={DATASET!r}; use earthmiss or whu")
CLASSES = WHU_CLASSES if DATASET == "whu" else EARTHMISS_CLASSES
