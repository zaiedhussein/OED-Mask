# OED-Mask: Orthogonal Epistemic–Aleatoric Mask Transformers for Adverse-Weather Open-World Driving Perception

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)

Official PyTorch implementation of:

> **Orthogonal Epistemic–Aleatoric Mask Transformers for Adverse-Weather Open-World Driving Perception**  
> Abdulaziz Aldegheishem, Zaied Alhaj, and Nabil Alrajeh  
> *MDPI Sensors* (2026)

---

## Overview

![OED-Mask Architecture](assets/architecture.png)

**OED-Mask** decouples early photometric visibility degradation (**aleatoric uncertainty**) from top-down open-world semantic novelty (**epistemic uncertainty**) inside a single-pass Mask2Former architecture (`facebook/mask2former-swin-base-IN21k-cityscapes-panoptic`), adding **+116,418 active inference parameters (+0.1089%)** (or **+116,419** for the glare-saturated **OED-Mask-MM** variant) after pruning **44,599** training-only parameters at deployment.

### Key Architectural Components

| Module | File | Role | Active Inference Params | Training-Only Params |
| :--- | :--- | :--- | :---: | :---: |
| **Base Backbone** | HuggingFace `Mask2Former-Swin-B` | Closed-world panoptic segmentation backbone | `106,890,572` | -- |
| **Aleatoric Tier** | [`photometric.py`](oed_mask/models/photometric.py), [`aleatoric_head.py`](oed_mask/models/aleatoric_head.py), [`dk_vct.py`](oed_mask/models/dk_vct.py) | Parameter-free 10-ch photometric cues, isolated two-channel aleatoric head ($z_{\text{inv}}, s_{\text{feat}}$), 9-layer Vis-CA bias, and Dual-Knee Visibility-Confidence Transport (**DK-VCT**) | `65,637` (`0.061%`) | -- |
| **Epistemic Tier** | [`dhc_coupler.py`](oed_mask/models/dhc_coupler.py), [`ols_projection.py`](oed_mask/models/ols_projection.py) | Supervised semantic projection ($P_{\text{sem}}$), zero-gated Pre-LN, Two-Basis Decorrelated Heteroscedastic Coupler (**2B-DHC** / **2B-DHC-MM**), and optional P1 OLS projection | `17,035` (`0.016%`)<br>*(MM: `17,036`)* | `1,235` ($W_{\text{cls}}^{\text{sem}}$) |
| **Stride-2 Mask Refinement** | [`hr_resproj.py`](oed_mask/models/hr_resproj.py) | Zero-initialized 32-ch high-resolution residual mask projection (**HR-ResProj**) | `30,832` (`0.029%`) | -- |
| **Small-Hazard Localization** | [`objectness_head.py`](oed_mask/models/objectness_head.py), [`rc_iop.py`](oed_mask/models/rc_iop.py) | Training-only OLN objectness queries ($Q_{\text{obj}}$), center-surround micro-hazard refiner, and Ring-Contrast Asymmetric-IoP (**RC-IoP**) decoder | `2,914` (`0.003%`) | `43,265` ($Q_{\text{obj}}$) + `99` (geom) |
| **Total Added** | [`oed_mask.py`](oed_mask/models/oed_mask.py) | Unified single-pass open-world perception | **`+116,418` (`+0.1089%`)** | **`44,599` (pruned)** |

---

## Headline Results ($S=3$ Seeds: `42, 137, 2027`)

All models are trained strictly on the four geographically disjoint $P_1$ Lost & Found streets with all native Lost & Found obstacle pixels masked out, and evaluated read-only on sealed unseen routes and real captured adverse-weather benchmarks:

| Model | LAF-Adverse-160 AUIoU (%) ↑ | LAF-Adverse-160 Inv-AuPRC (%) ↑ | Orth $R^2$ ↓ | Nonlinear dCor ↓ | Adv-OOD AP (%) ↑ | Adv-OOD FPR95 (%) ↓ | RoadObstacle21 Pix-AP (%) ↑ | Real Foggy Driving mIoU (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OE-M2F** | 49.24 ± 1.21 | 52.19 ± 0.62 | 0.0113 | 0.1463 | 10.14 ± 5.78 | 83.45 ± 15.12 | 91.60 ± 0.87 | 52.35 ± 0.75 |
| **RbA-FT** | 47.61 ± 1.17 | 53.37 ± 0.17 | 0.0049 | 0.5089 | 51.72 ± 4.80 | 98.29 ± 0.53 | 89.26 ± 1.24 | 52.51 ± 0.86 |
| **PEBAL-FT** | 51.15 ± 0.69 | 53.14 ± 0.63 | 0.0213 | -- | **54.92 ± 0.14** | 86.74 ± 15.43 | 66.48 ± 3.12 | -- |
| **EAM-FT** | 48.54 ± 1.24 | 53.64 ± 0.47 | 0.0059 | -- | 49.65 ± 5.10 | 39.09 ± 2.97 | 83.24 ± 3.41 | -- |
| **OED-Mask (OE-Free OLS)** | 70.36 ± 0.50 | **96.50 ± 0.42** | **0.0012** | -- | 6.87 ± 2.31 | 71.04 ± 5.50 | 58.59 ± 35.88 | 52.77 ± 2.38 |
| **OED-Mask (Ours)** | **75.04 ± 0.51** | 96.17 ± 0.49 | 0.0043 | **0.1163** | 45.74 ± 3.98 | 24.78 ± 3.15 | 85.50 ± 1.10 | **53.99 ± 0.06** |
| **OED-Mask-MM (Ours)** | 74.84 ± 0.28 | 96.26 ± 0.43 | 0.0050 | -- | 41.41 ± 5.46 | **20.38 ± 3.25** | **92.91 ± 1.97** | 53.82 ± 0.70 |

---

## Repository Structure

```text
OED-Mask-GitHub/
├── configs/
│   ├── oed_mask_track_b.yaml        # Primary OED-Mask (Track B, 2B-DHC)
│   ├── oed_mask_mm.yaml             # OED-Mask-MM (Michaelis-Menten glare gating)
│   └── oed_mask_oe_free.yaml        # Track A (Zero-OE)
├── oed_mask/
│   ├── checkpoint.py                # Unified training/deployment checkpoint loader
│   ├── models/
│   │   ├── photometric.py           # Parameter-free 10-ch photometric cue bank
│   │   ├── aleatoric_head.py        # Isolated two-channel aleatoric head + Vis-CA bias
│   │   ├── dk_vct.py                # Dual-Knee Visibility-Confidence Transport + AUIoU surrogate
│   │   ├── dhc_coupler.py           # 2B-DHC and 2B-DHC-MM epistemic couplers
│   │   ├── hr_resproj.py            # Zero-initialized stride-2 HR-ResProj
│   │   ├── objectness_head.py       # Training-only OLN Q_obj + Micro-Hazard refiner
│   │   ├── rc_iop.py                # Ring-Contrast Asymmetric-IoP (RC-IoP) decoder + loss
│   │   ├── ols_projection.py        # Closed-form P1 OLS projection (Track A)
│   │   └── oed_mask.py              # Unified OEDMask model + deployment pruning
│   ├── losses/
│   │   ├── guot_loss.py             # Scale-invariant Diag-GUOT + stride-4 het NLL + retention KD
│   │   └── open_loss.py             # OLN localization + Track-B outlier margin hinge
│   ├── data/
│   │   ├── splits.py                # Geographically disjoint route firewall & verification
│   │   ├── weather_physics.py       # Fog, Night, Rain, Snow + Compound degradation physics
│   │   └── datasets.py              # Paired clear/adverse dataset, COCO bank, OoDIS & ETH loaders
│   └── eval/
│       ├── metrics.py               # UIoU/AUIoU, exact 3-way Shapley, calibration, OoDIS AP, BCa/Holm
│       └── nonlinear_dependence.py  # Pearson R^2, Spearman |rho|, exact dCor, nHSIC, Miller-Madow NMI
├── scripts/
│   ├── train.py                     # End-to-end training CLI
│   ├── evaluate.py                  # Sealed read-only evaluation CLI
│   ├── fit_ols_track_a.py           # Closed-form P1 OLS fitting for outlier-free Track A
│   └── export_deployment.py         # Prunes 44,599 training-only params for deployment
├── tests/
│   └── test_oed_mask.py             # Fast CPU verification suite (parameters, pruning, isolation, metrics)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
git clone https://github.com/zaiedhussein/OED-Mask.git
cd OED-Mask
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Run the self-contained CPU unit test suite (requires no dataset or checkpoint downloads):

```bash
pytest -v
```

---

## Dataset Preparation

All experiments use publicly available driving perception benchmarks organized under your local `DATA_ROOT`:

- **Lost & Found** (for route-disjoint $P_1$/$P_2$ training and sealed unseen-route $P_{3a}$ adverse evaluation): [Lost & Found](http://www.6d-vision.com/lostandfounddataset)
- **COCO 2017 (`val2017` + `instances_val2017.json`)** (optional, Track B outlier exposure excluding the 9 Cityscapes-overlapping categories): [COCO](https://cocodataset.org/)
- **OoDIS / SegmentMeIfYouCan / Fishyscapes L&F** (sealed $P_{3b}$ validation): [SegmentMeIfYouCan](https://segmentmeifyoucan.com/), [Fishyscapes](https://fishyscapes.com/)
- **Real ETH Dark Zurich (`val`, $N=50$)** and **Real ETH Foggy Driving ($N=101$)** (zero-shot real-weather evaluation): [Dark Zurich](https://www.trace.ethz.ch/publications/2019/GCMA_UIoU/), [Foggy Driving](https://people.ee.ethz.ch/~csakarid/SFSU_synthetic/)

Expected folder structure:

```text
DATA_ROOT/
├── lost_and_found/
│   ├── leftImg8bit/{train,test}/<route>/*_leftImg8bit.png
│   └── gtCoarse/{train,test}/<route>/*_gtCoarse_{labelIds,instanceIds}.png
├── coco/
│   ├── val2017/
│   └── annotations/instances_val2017.json
├── oodis/
│   ├── fs_lost_found_instance/gtCoarse/...
│   ├── lost_and_found/leftImg8bit/...
│   └── roadanomaly21_roadobstacle21/{RoadObstacle21,RoadAnomaly21}/
├── dark_zurich/
│   ├── rgb_anon/val/night/GOPR0356/
│   └── gt/val/night/GOPR0356/
└── foggy_driving/
    ├── leftImg8bit/
    └── gtFine/
```

Route-disjoint partitions are strictly verified in [`oed_mask/data/splits.py`](oed_mask/data/splits.py):
- **$P_1$ Train (4 routes, native obstacles masked out):** `03_Hanns_Klemm_Str_19`, `06_Galgenbergstr_40`, `11_Parkplatz_Flugfeld`, `12_Umberto_Nobile_Str`
- **$P_2$ Validation (2 routes):** `10_Schlossberg_9`, `14_Otto_Lilienthal_Str_24`
- **$P_{3a}$ Sealed Test (4 unseen routes):** `02_Hanns_Klemm_Str_44`, `05_Schafgasse_1`, `07_Festplatz_Flugfeld`, `15_Rechbergstr_Deckenpfronn`
- **$P_{3b}$ Sealed Fishyscapes L&F (3 routes):** `01_Hanns_Klemm_Str_45`, `04_Maurener_Weg_8`, `13_Elly_Beinhorn_Str`

---

## Training

### 1. Primary OED-Mask (Track B, 2B-DHC)

```bash
python scripts/train.py \
  --config configs/oed_mask_track_b.yaml \
  --laf-root /path/to/DATA_ROOT/lost_and_found \
  --coco-root /path/to/DATA_ROOT/coco \
  --output-dir runs/oed_mask_track_b \
  --seed 42
```

Repeat with `--seed 137` and `--seed 2027` to reproduce the full $S=3$ multi-seed suite. Add `--grad-ckpt` on 16 GB GPUs (reduces peak VRAM from 11.2 GB to 7.9 GB at $B=2$).

### 2. OED-Mask-MM (Michaelis–Menten Glare Gating)

```bash
python scripts/train.py \
  --config configs/oed_mask_mm.yaml \
  --laf-root /path/to/DATA_ROOT/lost_and_found \
  --coco-root /path/to/DATA_ROOT/coco \
  --output-dir runs/oed_mask_mm \
  --seed 42
```

### 3. Strictly Outlier-Free Track A + Closed-Form $P_1$ OLS Projection

```bash
python scripts/train.py \
  --config configs/oed_mask_oe_free.yaml \
  --laf-root /path/to/DATA_ROOT/lost_and_found \
  --output-dir runs/oed_mask_oe_free \
  --seed 42

python scripts/fit_ols_track_a.py \
  --checkpoint runs/oed_mask_oe_free/checkpoint_seed42.pt \
  --laf-root /path/to/DATA_ROOT/lost_and_found \
  --output-checkpoint runs/oed_mask_oe_free/checkpoint_seed42_ols.pt
```

### 4. Export Deployment-Pruned Checkpoint (+116,418 Active Parameters)

```bash
python scripts/export_deployment.py \
  --checkpoint runs/oed_mask_track_b/checkpoint_seed42.pt \
  --output-checkpoint runs/oed_mask_track_b/deployment_seed42.pt
```

---

## Evaluation

Run unified read-only evaluation across sealed LAF-Adverse (including optional unseen compound degradations `Night+Fog+Glare` and `Night+Rain+Glare`), sealed OoDIS (`FS-L&F`, `RoadObstacle21`, `RoadAnomaly21`), and zero-shot real ETH Zurich weather benchmarks:

```bash
python scripts/evaluate.py \
  --checkpoint runs/oed_mask_track_b/deployment_seed42.pt \
  --laf-root /path/to/DATA_ROOT/lost_and_found \
  --oodis-root /path/to/DATA_ROOT/oodis \
  --dark-zurich-root /path/to/DATA_ROOT/dark_zurich \
  --foggy-driving-root /path/to/DATA_ROOT/foggy_driving \
  --max-frames 160 \
  --severity 0.72 \
  --compound \
  --output-json outputs/eval_seed42.json
```

For severity-stress sweeps (`0.30, 0.50, 0.72, 0.90`) or physical threshold sensitivity sweeps (`0.75, 1.0, 1.25`), pass `--severity` and `--threshold-scale`.

---

## Citation

If you find this code or methodology useful in your research, please cite:

```bibtex
@article{aldegheishem2026oedmask,
  title   = {Orthogonal Epistemic--Aleatoric Mask Transformers for Adverse-Weather Open-World Driving Perception},
  author  = {Aldegheishem, Abdulaziz and Alhaj, Zaied and Alrajeh, Nabil},
  journal = {Sensors},
  year    = {2026},
  publisher = {MDPI}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
