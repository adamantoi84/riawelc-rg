# Analyses added in the first revision (JNDE, December 2026)

This folder holds the code and the derived tables behind the analyses added to the
paper in response to the first round of review. Every script runs from any working
directory, reads its inputs from `data/` (or the 5-fold CSVs in the repository root)
and writes to `results/`. The `results/` files committed here are the outputs of these
scripts as run for the revised manuscript.

Requirements: Python 3.9+, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`.

| Manuscript item | Script | Output in `results/` |
|---|---|---|
| Section 3.3; Supplementary Section S4, Tables S3–S4 (near-duplicate scan) | `notebooks/t8_near_duplicate_scan.ipynb` (Kaggle, CPU), then `neardup_pixel_threshold.py` | `neardup_pixel_threshold_grid.csv` |
| Section 4.1; Supplementary Table S1 (macro-, weighted- and crack-class F1) | `f1_from_cm.py`, then `f1_table.py` | `f1_all_runs.csv`, `table_f1_13arch.csv` |
| Section 4.1; Supplementary Fig. S1 (MobileNetV2 training curves) | `fig_mobilenetv2_curves.py` | `fig_mobilenetv2_training_curves.png/.pdf` |
| Section 4.4; Table 9 (patch-level statistics of bam5) | `table9_patch_statistics.py` | printed |
| Section 4.3; Fig. 4 (t-SNE and UMAP) | `fig_tsne_umap.py` | `fig_tsne_umap_bam5_by_class.png/.pdf` |
| Section 4.4 and 4.6; Table 17 (P_stat, P_clf for all 29 radiographs) | `t7_stat_clf_all_radiographs.py` (about 3 min on 2 CPU cores) | `t7_all_radiographs_stat_clf.csv` |
| Section 4.6; Table 17 (P_dist for all 29 radiographs) | `notebooks/t7_pdist_all_radiographs.ipynb` (Kaggle, GPU), then `pdist_vs_cv_accuracy.py` | `pdist_cells_with_cv_accuracy.csv` |
| Section 4.5; Supplementary Table S2 (sensitivity of Eq. 4) | `eq4_sensitivity.py` | `eq4_sensitivity_grid.csv` |
| Section 4.5; Table 16 (measured bam5 crack accuracy) and the single-model gap check | `bam5_direct_accuracy.py`, `single_model_gap.py` | `table16_single_model_gap_13models.csv` |
| Section 4.5; Table 15 (one-sided tests) | `../bam5_statistical_tests.py` | printed |

## Files

**Scripts**

- `cm_transcribed.py`: confusion matrices transcribed from the output figures of the
  training notebooks in the repository root (13 architectures × nobam/withbam, plus the
  five CV folds). `f1_from_cm.py` checks every matrix against the support, accuracy and
  classification report printed in the same notebook before it is used.
- `cv5fold.py`: loads `../kfold{1..5}_per_radiograph_per_class_accuracy.csv` and flags
  the Eq. 4 failures (accuracy < 0.5 and at least 20 patches).
- `bam5_direct_accuracy.py`: splits each with-bam5 model's per-patch predictions into
  bam5 and RRT patches. The prediction files are notebook outputs and are not stored
  here; the counts it gives are hard-coded in `single_model_gap.py`.

**Notebooks** (`notebooks/`, saved without outputs unless stated)

- `domain_classifier_rrt_vs_bam5.ipynb`: statistical features of every patch and the
  Random Forest domain classifier for bam5 (ROC-AUC 0.9995, Fig. 7). Saved with outputs.
  Its feature table is `data/domain_statistical_features.csv.gz`, from which
  `table9_patch_statistics.py` computes Table 9.
- `t7_pdist_all_radiographs.ipynb`: embedding distance of every radiograph and class to
  the leave-one-out RRT centroid, for the primary ConvNeXtV2-T, the Fold-5 ConvNeXtV2-T
  and an ImageNet-pretrained ConvNeXtV2-T. Output: `data/pdist_all_radiographs.csv`.
- `t8_near_duplicate_scan.ipynb`: pHash/dHash scan of the 21,964 patches. Outputs:
  `data/neardup_summary.csv` and `data/neardup_pairs_le10.csv.gz`.

The notebooks were run on Kaggle; set the dataset path in their configuration cell as
described in `../DATA_PROVENANCE.md`.

**Data** (`data/`, derived tables only, no images)

| File | Produced by |
|---|---|
| `domain_statistical_features.csv.gz` | `notebooks/domain_classifier_rrt_vs_bam5.ipynb` |
| `pdist_all_radiographs.csv` | `notebooks/t7_pdist_all_radiographs.ipynb` |
| `neardup_summary.csv`, `neardup_pairs_le10.csv.gz` | `notebooks/t8_near_duplicate_scan.ipynb` |
| `embedding_visualization_coords.csv.gz` | `../bam5_domain_feature_analysis.ipynb` |
| `printed_reports.csv` | classification reports printed in the training notebooks |
| `mobilenetv2_{nobam,withbam}_epoch_log_from_notebook.csv` | per-epoch log printed in `../mobilenetv2_{nobam,withbam}.ipynb` |

## Note on YOLO11-n-cls

The `yolo11n_cls_nobam.ipynb` notebook in this repository reports a test accuracy of
0.9120; Table 6 of the paper reports 0.9124 from an earlier run of the same
configuration (see `../DATA_PROVENANCE.md`). The F1 values in Supplementary Table S1
are computed from the notebook in this repository.
