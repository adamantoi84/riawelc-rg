# riawelc-rg

Code for *"Revisiting RIAWELC": leakage detection, radiograph-level split (RIAWELC-RG), domain-shift audit of bam5, and training/evaluation across 13 CNN/Transformer architectures on the RIAWELC weld defect dataset.*

This repository accompanies the paper:

> **Revisiting RIAWELC: Radiograph-Level Auditing Reveals Data Leakage and Class-Selective Domain Shift in Weld Defect Classification**
> *(citation details to be added upon publication)*

It contains the radiograph-level auditing protocol applied to RIAWELC — leakage detection, dataset construction, domain-shift analysis of the bam5 radiograph — and the training/evaluation notebooks for all 13 CNN and Transformer architectures reported in the paper (Tables 6 and 16), plus the code behind every statistical test in the paper.

Raw image data (RIAWELC-RG patches) is **not** stored in this repository — it is hosted separately on Zenodo. See [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md) for the dataset DOI, which Kaggle account each notebook was run on, and how to re-run a notebook against your own copy of the data.

---

## Repository structure

### Dataset construction and leakage detection
| File | Description |
|---|---|
| `leakage_detection.py` | MD5-based duplicate detection and radiograph-ID overlap check on the original RIAWELC patch-level split (Sections 3.2–3.3) |
| `riawelc_rg_construction.ipynb` | Builds the RIAWELC-RG radiograph-level split (70/15/15 patch-ratio target, guaranteed 4-class coverage per subset) (Section 3.4) |

### 5-fold radiograph-level cross-validation (Section 3.7, 4.5)
| File | Description |
|---|---|
| `fold1_cv.ipynb` – `fold5_cv.ipynb` | One notebook per fold; bam5 fixed as a held-out test radiograph in Fold 3 |
| `kfold1_per_radiograph_per_class_accuracy.csv` – `kfold5_...csv` | Per-radiograph, per-class accuracy for each fold's test set |

### Domain-shift analysis of bam5 (Section 3.6, 4.3–4.4)
| File | Description |
|---|---|
| `bam5_domain_feature_analysis.ipynb` | Embedding extraction, distance-to-centroid analysis, statistical/texture features, domain classifier, feature importance |

### Statistical tests (Sections 4.2, 4.5)
| File | Description |
|---|---|
| `bam5_statistical_tests.py` | Clopper-Pearson confidence intervals; one-sided paired t-test / Wilcoxon signed-rank / sign test on the accuracy and F1 gaps across 13 architectures (Table 15, Supplementary Table S1); Fisher's exact test for crack-class selectivity. Data provenance documented in the script's own docstring |

### Architecture training — Table 6 (CNN / hybrid, 8 architectures)
Each architecture has a `_nobam` (RIAWELC-RG-nobam) and `_withbam` (RIAWELC-RG with bam5) notebook.

| Architecture | nobam | withbam |
|---|---|---|
| ConvNeXtV2-T (primary model) | `convnextv2_tiny_nobam.ipynb` | `convnextv2_tiny_withbam.ipynb` |
| ConvNeXtV2-Femto | `convnextv2_femto_nobam.ipynb` | `convnextv2_femto_withbam.ipynb` |
| YOLO11-n-cls | `yolo11n_cls_nobam.ipynb` | `yolo11n_cls_withbam.ipynb` |
| MobileViT-S | `mobilevit_s_nobam.ipynb` | `mobilevit_s_withbam.ipynb` |
| MobileNetV1 | `mobilenetv1_nobam.ipynb` | `mobilenetv1_withbam.ipynb` |
| MobileNetV2 | `mobilenetv2_nobam.ipynb` | `mobilenetv2_withbam.ipynb` |
| MobileNetV3-Small | `mobilenetv3_small_nobam.ipynb` | `mobilenetv3_small_withbam.ipynb` |
| MobileNetV4-Small | `mobilenetv4_small_nobam.ipynb` | `mobilenetv4_small_withbam.ipynb` |

### Architecture training — Table 16 (Vision Transformer variants, 5 architectures)
| Architecture | nobam | withbam |
|---|---|---|
| ViT-Tiny | `vit_tiny_nobam.ipynb` | `vit_tiny_withbam.ipynb` |
| DeiT-Tiny | `deit_tiny_nobam.ipynb` | `deit_tiny_withbam.ipynb` |
| PiT-Ti | `pit_ti_nobam.ipynb` | `pit_ti_withbam.ipynb` |
| MobileViTv2-100 | `mobilevitv2_100_nobam.ipynb` | `mobilevitv2_100_withbam.ipynb` |
| XCiT-Tiny-12-p8 | `xcit_tiny_12_p8_nobam.ipynb` | `xcit_tiny_12_p8_withbam.ipynb` |

### Analyses added in the first revision (December 2026)
| Folder | Description |
|---|---|
| [`jnde_r1_revision/`](jnde_r1_revision/) | Near-duplicate scan, F1 metrics, sensitivity of the failure criterion (Eq. 4), the auditing protocol applied to every radiograph (Section 4.6, Table 17), measured bam5 accuracy for Table 16, Table 9 statistics, and the scripts for Fig. 4 and Supplementary Fig. S1. See the folder's README for the mapping from each table and figure to its script |

### Documentation
| File | Description |
|---|---|
| `DATA_PROVENANCE.md` | Which Kaggle account each notebook ran on, dataset hosting (Zenodo), and reproducibility notes |

---

## Data availability

The RIAWELC-RG dataset (image patches, radiograph-to-subset ID assignments) is archived on Zenodo with a citable DOI: **[to be added upon publication]**.

This code repository itself is archived on Zenodo with a separate DOI: **[to be added upon publication]**.

## Reproducing a result

Every training/analysis notebook has a `DATASET_PATH` pointing to a Kaggle input dataset (`/kaggle/input/datasets/<account>/riawelc-rg...`), since that is where the original runs were executed. To re-run a notebook:

1. Download the dataset from Zenodo (link above).
2. Re-upload it as a Kaggle dataset under your own account (or run outside Kaggle), and update `DATASET_PATH` accordingly — a one-line edit in the notebook's config cell.
3. Run all cells.

Full details, including which specific account each notebook originally ran on, are in [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).

## Citation

If you use this code or the RIAWELC-RG split, please cite the paper *(details to be added upon publication)*.
