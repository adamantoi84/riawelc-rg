# Data & Code Provenance — Kaggle Account Origin

Training and analysis for this project was split across two Kaggle accounts.
This file records which account each notebook/output in this repository was
run on, so results can be traced back to their execution environment if
needed for verification or troubleshooting.

| File | Kaggle Account | Notes |
|---|---|---|
| `riawelc_rg_construction.ipynb` | `chrisellexudhartaxu` | Reads from `riawelc-v2` dataset (pre-split, presumably post-deduplication) |
| `fold1_cv.ipynb` | `benyxu` | |
| `fold2_cv.ipynb` | `chrisellexudhartaxu` | |
| `fold3_cv.ipynb` | `benyxu` | |
| `fold4_cv.ipynb` | `benyxu` | |
| `fold5_cv.ipynb` | `benyxu` | |
| `kfold1_per_radiograph_per_class_accuracy.csv` | `benyxu` | Output of `fold1_cv.ipynb` |
| `kfold2_per_radiograph_per_class_accuracy.csv` | `chrisellexudhartaxu` | Output of `fold2_cv.ipynb` |
| `kfold3_per_radiograph_per_class_accuracy.csv` | `benyxu` | Output of `fold3_cv.ipynb` |
| `kfold4_per_radiograph_per_class_accuracy.csv` | `benyxu` | Output of `fold4_cv.ipynb` |
| `kfold5_per_radiograph_per_class_accuracy.csv` | `benyxu` | Output of `fold5_cv.ipynb` |
| `bam5_domain_feature_analysis.ipynb` | `benyxu` | |
| `mobilevit_s_nobam.ipynb` | `chrisellexudhartaxu` | |
| `mobilevit_s_withbam.ipynb` | `chrisellexudhartaxu` | |
| `deit_tiny_nobam.ipynb` | `chrisellexudhartaxu` | Parametric notebook (`vit-varian-exploration`), `MODEL_KEY=deit_tiny` |
| `deit_tiny_withbam.ipynb` | `chrisellexudhartaxu` | Parametric notebook (`vit-varian-exploration`), `MODEL_KEY=deit_tiny` |
| `mobilevitv2_100_nobam.ipynb` | `chrisellexudhartaxu` | Parametric notebook (`vit-varian-exploration`), `MODEL_KEY=mobilevitv2_100`. Note: this model was not listed in the notebook's own config-cell comment (which only mentions vit_tiny/deit_tiny/pit_ti), but the code supports it and reproduces Table 16 exactly |
| `mobilevitv2_100_withbam.ipynb` | `chrisellexudhartaxu` | Parametric notebook (`vit-varian-exploration`), `MODEL_KEY=mobilevitv2_100` |
| `xcit_tiny_12_p8_nobam.ipynb` | `benyxu` | Parametric notebook (`vit-variant-exploration`, same family, renamed file), `MODEL_KEY=xcit_tiny_12_p8`. Run on `benyxu`, unlike the other four ViT-variant models which ran on `chrisellexudhartaxu` |
| `xcit_tiny_12_p8_withbam.ipynb` | `benyxu` | Parametric notebook (`vit-variant-exploration`, same family, renamed file), `MODEL_KEY=xcit_tiny_12_p8` |
| `pit_ti_nobam.ipynb` | `benyxu` | Parametric notebook (`vit-variant-exploration`), `MODEL_KEY=pit_ti` |
| `pit_ti_withbam.ipynb` | `benyxu` | Parametric notebook (`vit-variant-exploration`), `MODEL_KEY=pit_ti` |
| `vit_tiny_nobam.ipynb` | `benyxu` | Parametric notebook (`vit-variant-exploration`), `MODEL_KEY=vit_tiny` |
| `vit_tiny_withbam.ipynb` | `benyxu` | Parametric notebook (`vit-variant-exploration`), `MODEL_KEY=vit_tiny` |
| `mobilenetv1_nobam.ipynb` | `benyxu` | Title cell says "(withbam)" for both files (stale); actual condition verified from `DATASET_PATH` |
| `mobilenetv1_withbam.ipynb` | `benyxu` | |
| `mobilenetv2_nobam.ipynb` | `benyxu` | Same title-vs-config mismatch pattern as MobileNetV1. This is the architecture noted in the paper (Table 6 discussion) as mildly underfitting; lower absolute accuracy than other models is expected, not an error |
| `mobilenetv2_withbam.ipynb` | `benyxu` | |
| `mobilenetv3_small_nobam.ipynb` | `benyxu` | Same title-vs-config mismatch pattern |
| `mobilenetv3_small_withbam.ipynb` | `benyxu` | |
| `mobilenetv4_small_nobam.ipynb` | `benyxu` | Same title-vs-config mismatch pattern |
| `mobilenetv4_small_withbam.ipynb` | `benyxu` | |
| `convnextv2_femto_nobam.ipynb` | `benyxu` | Beny's upload message said "convnext" without specifying variant; verified via `MODEL_CANDIDATES` (`convnextv2_femto.fcmae_ft_in22k_in1k`) that this is **Femto**, not ConvNeXtV2-T (the paper's primary model, still needed separately) |
| `convnextv2_femto_withbam.ipynb` | `benyxu` | |
| `convnextv2_tiny_nobam.ipynb` | `benyxu` | ConvNeXtV2-T, the paper's primary model. Notebook output (0.9663/0.9277) initially appeared to mismatch Table 6 (which showed 0.9700/0.9300); resolved as Table 6 having been populated with 2-decimal prose figures padded with zeros rather than the notebook's true 4-decimal output. Table 6, the related prose in Section 4.1, and the paired significance test in Section 4.5 were all corrected to the true values from this notebook (see tracker log, 15 Jul 2026) |
| `convnextv2_tiny_withbam.ipynb` | `benyxu` | |
| `yolo11n_cls_nobam.ipynb` | `chrisellexudhartaxu` | An earlier-uploaded candidate for this file (accuracy 0.9246) did not match Table 6 (0.9124) and was discarded. This file (accuracy 0.9120) matches to within 0.0004, a small residual difference not resolved by any explanation as clean as the ConvNeXtV2-T case; left unreconciled in Table 6, treated as normal run-to-run variance |
| `yolo11n_cls_withbam.ipynb` | `chrisellexudhartaxu` | Accuracy (0.8638) matches Table 6 exactly |
| `bam5_statistical_tests.py` | — | Standalone analysis script, not run on Kaggle |
| `jnde_r1_revision/notebooks/domain_classifier_rrt_vs_bam5.ipynb` | `benyxu` | Statistical features of all 21,964 patches and the bam5 domain classifier (Fig. 7). Added in the first revision; its `DATASET_PATH` still uses the older dataset name `riawelcrs-v3` |
| `jnde_r1_revision/notebooks/t7_pdist_all_radiographs.ipynb` | — | Added in the first revision; searches `/kaggle/input` for the RIAWELC-RG dataset and the trained checkpoints |
| `jnde_r1_revision/notebooks/t8_near_duplicate_scan.ipynb` | — | Added in the first revision; CPU only, searches `/kaggle/input` for the RIAWELC-RG dataset |
| `jnde_r1_revision/*.py` | — | Standalone analysis scripts, not run on Kaggle; inputs in `jnde_r1_revision/data/` |
| `leakage_detection.py` | — | Reference implementation reconstructed from the paper's methodology description (Sections 3.2-3.3); not yet run against the original data. See provenance note in the script's own docstring before treating it as final. |

## How this was determined

Account names were extracted directly from each notebook's `DATASET_PATH`
(or equivalent) configuration cell, matching the pattern
`/kaggle/input/datasets/<account>/...`. This reflects the account whose
storage held the input dataset for that run, not necessarily who executed
the notebook.

## Resolved: dataset naming (RS → RG)

Both Kaggle accounts originally hosted the input datasets under the name
`riawelcrs-v3` (and `riawelcrs-v3-nobam`), using "RS" rather than "RG" in
the name. This risked confusion with the independent RIAWELC-RS resplit by
Thfmn referenced in the paper.

**Decision (15 Jul 2026):** rename to `riawelc-rg` and `riawelc-rg-nobam`.
All `DATASET_PATH` references in the notebooks in this repository have been
updated to match this new name.

**Action still required from Beny:** the actual Kaggle dataset objects
(under both `benyxu` and `chrisellexudhartaxu`) still need to be renamed
on Kaggle itself to `riawelc-rg` / `riawelc-rg-nobam` so that the paths in
these notebooks resolve correctly if anyone re-runs them. Until that
rename is done on Kaggle, the paths in this repository will not match the
live dataset location.

## Reproducibility note: dataset hosting and DATASET_PATH

This project uses **two separate Zenodo DOIs**:

1. **Dataset DOI** — the raw RIAWELC-RG image patches (~400MB zipped),
   uploaded manually and directly to Zenodo (not routed through GitHub;
   GitHub's 100MB per-file limit on committed content and the fact that
   GitHub Release assets are not captured by the GitHub-Zenodo snapshot
   integration make that path unsuitable for a file this size).
2. **Code DOI** — an automatic Zenodo snapshot of this GitHub repository,
   created via the GitHub-Zenodo integration whenever a new GitHub Release
   is published here.

Raw RIAWELC-RG image data is hosted on Zenodo (DOI to be added upon
publication), not in this GitHub repository. This repository contains
code: dataset construction, training, and analysis scripts, plus the small
derived tables (no images) that the revision scripts read, in
`jnde_r1_revision/data/`.

Every training/analysis notebook in this repository has a hardcoded
`DATASET_PATH` pointing to `/kaggle/input/datasets/<account>/riawelc-rg...`,
because that is where the original runs were executed. To re-run any
notebook:

1. Download the dataset from Zenodo (dataset DOI above).
2. Either (a) re-upload it as a Kaggle dataset under your own account and
   update `DATASET_PATH` to match, or (b) run the notebook outside Kaggle
   and point `DATASET_PATH` to your local copy.
3. This is a one-line edit per notebook (the `DATASET_PATH` assignment in
   the config cell), not a structural change.

This is not a one-click reproduction; a small manual path edit is required
regardless of where the code is run from.
