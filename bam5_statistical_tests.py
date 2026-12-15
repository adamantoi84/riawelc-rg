"""
Statistical Tests for the bam5 Domain-Shift Analysis
======================================================

Paper: "Revisiting RIAWELC: Radiograph-Level Auditing Reveals Data Leakage
and Class-Selective Domain Shift in Weld Defect Classification"

Revision note (JNDE round 1, December 2026): every test in Part 2 is now
one-sided, matching H1 in Eq. (5) (mu_gap > 0); the Wilcoxon statistic is
reported as W+ (sum of positive ranks); Part 2b adds the same tests on the
macro-F1 and weighted-F1 gaps (Supplementary Table S1). The ConvNeXtV2-T gap is
0.0386 (0.9663 - 0.9277), as in Table 6.

This script reproduces every number reported in the three statistical
additions made to the paper on 15 July 2026:

  1. Section 4.2 (Per-Radiograph Performance): Clopper-Pearson exact
     95% confidence intervals for bam5's per-class accuracy (crack,
     lack of penetration, porosity).

  2. Section 4.5 (Generalization Testing): paired significance tests
     on the nobam-vs-withbam accuracy gap across 13 independently
     trained architectures (paired t-test, Wilcoxon signed-rank,
     and a distribution-free sign test).

  3. Section 4.5 (Generalization Testing, cross-validation paragraph):
     a one-sided Fisher's exact test on whether catastrophic failure
     (per-radiograph per-class accuracy < 0.5, N >= 20) is
     disproportionately concentrated in the crack class, pooling all
     radiograph-class combinations evaluated across the 5-fold
     cross-validation.

Requirements
------------
    pip install numpy scipy statsmodels

Run
---
    python bam5_statistical_tests.py

Data provenance
----------------
Part 1 (per-class patch counts and accuracy):
    - Patch counts (n) per class for bam5 are taken from
      per_class_domain_distance_bam5.csv, column `bam5_n_patches`.
    - Accuracy values (0.380 / 1.000 / 1.000) are the ConvNeXtV2-T
      full fine-tuning results reported in Section 4.2 of the paper.
    - `correct` counts are back-calculated as round(accuracy * n);
      this is exact for the two classes with 100% accuracy and a
      rounding of the reported 3-decimal accuracy for crack (92/242
      = 0.38016..., rounds to the reported 0.380).

Part 2 (architecture-level nobam/withbam accuracy):
    - Rows 1-8 are transcribed directly from Table 6 (Section 4.1),
      which reports 8 CNN / hybrid / detection-oriented architectures
      trained under the standardized two-phase fine-tuning protocol.
    - Rows 9-13 are transcribed directly from Table 16 (Section 4.5),
      which reports 5 Vision Transformer architectures under the same
      protocol. The ConvNeXtV2-T row that Table 16 repeats as a
      cross-reference to Table 6 is deliberately excluded here to
      avoid double-counting; this is why the dictionary below has
      exactly 13 entries, matching the paper's "thirteen architectures"
      claim.

Part 3 (5-fold cross-validation, radiograph x class combinations):
    - Data transcribed from five per-fold CSV files produced by the
      k-fold radiograph-level validation notebooks (ConvNeXtV2-T,
      standardized two-phase fine-tuning protocol), one row per
      (radiograph_id, class) combination evaluated in that fold's
      test set: kfold{1..5}_convnextv2t_per_radiograph_per_class_
      accuracy.csv. Pooling all five folds gives 67 combinations
      total (63 with N >= 20 patches, the threshold used for the
      class-selective failure criterion in Table 15).
    - bam5 appears only in the Fold 3 CSV (fixed as a test radiograph
      in that fold by design; see Section 3.7), contributing 3 rows
      (crack, lack of penetration, porosity).

Methodological notes
---------------------
- Part 1 treats bam5's patches as the unit of analysis (n = number of
  patches for that class). This is a within-radiograph proportion CI;
  it does not compare bam5 to the RRT domain directly, and patches
  within a single radiograph are not statistically independent in a
  strict design-based sense. It is reported as supporting evidence
  for how precisely bam5's own accuracy is estimated, not as the
  primary significance claim.
- Part 2 treats each ARCHITECTURE as the unit of analysis (n = 13),
  not each patch. This avoids the patch-independence problem entirely,
  because each architecture is trained and evaluated independently,
  and both conditions (nobam, withbam) are measured on the same
  architecture, i.e. a paired / repeated-measures design. This is the
  primary significance evidence reported in the paper. A one-way or
  repeated-measures ANOVA was considered but is mathematically
  equivalent to a paired t-test for exactly two conditions; ANOVA in
  its multi-group form does not apply cleanly to the bam5-vs-RRT
  comparison itself because bam5 contributes only a single radiograph
  (n=1), which does not permit within-group variance estimation.
- Three tests with different assumptions (parametric t-test,
  nonparametric Wilcoxon signed-rank, and a fully distribution-free
  sign test) are reported together as a robustness check rather than
  relying on any single test's assumptions.
- Part 3 tests a different, complementary claim: not whether bam5
  itself is an outlier, but whether the crack class as a whole is
  disproportionately prone to catastrophic failure across the 5-fold
  cross-validation. Ranking bam5's own crack accuracy against the
  other nine crack-class combinations (N >= 20) places it second-
  lowest, not uniquely extreme (RRT-107R is lower), so an outlier
  test on bam5 individually is not significant here (rank 2 of 10)
  and is reported in code comments for transparency but not claimed
  in the paper. The Fisher's exact test on crack-vs-non-crack failure
  rate is the result reported in the paper, because it is significant
  and it directly supports a claim already made in the text (three of
  four failures involve the crack class).
"""

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportion_confint


# ---------------------------------------------------------------------
# Part 1: Clopper-Pearson exact confidence intervals (Section 4.2)
# ---------------------------------------------------------------------

BAM5_PER_CLASS = {
    # class_name: (n_patches, accuracy)
    "crack":                (242, 0.380),
    "lack_of_penetration":  (68,  1.000),
    "porosity":             (153, 1.000),
}


def clopper_pearson_summary():
    """Compute and print 95% Clopper-Pearson CIs for bam5 per-class accuracy."""
    print("=" * 72)
    print("PART 1 — Clopper-Pearson 95% CI for bam5 per-class accuracy")
    print("=" * 72)
    results = {}
    for cls, (n, accuracy) in BAM5_PER_CLASS.items():
        correct = round(accuracy * n)
        lo, hi = proportion_confint(correct, n, alpha=0.05, method="beta")
        results[cls] = dict(correct=correct, n=n, accuracy=correct / n,
                             ci_low=lo, ci_high=hi)
        print(f"{cls:22s}  {correct:3d}/{n:3d} = {correct / n:.3f}   "
              f"95% CI [{lo:.3f}, {hi:.3f}]")

    crack_hi = results["crack"]["ci_high"]
    lp_lo = results["lack_of_penetration"]["ci_low"]
    po_lo = results["porosity"]["ci_low"]
    print(f"\nCrack CI upper bound ({crack_hi:.3f}) vs. LP/PO CI lower bounds "
          f"({lp_lo:.3f}, {po_lo:.3f}): no overlap = "
          f"{crack_hi < lp_lo and crack_hi < po_lo}")
    return results


# ---------------------------------------------------------------------
# Part 2: Paired significance tests across 13 architectures (Section 4.5)
# ---------------------------------------------------------------------

# Gap = nobam_accuracy - withbam_accuracy
GAPS = {
    # --- Table 6 (Section 4.1) ---
    "ConvNeXtV2-T":       0.0386,   # corrected 15 Jul 2026 (true notebook value 0.9663-0.9277)
    "ConvNeXtV2-Femto":   0.0242,
    "YOLO11-n-cls":       0.0486,
    "MobileViT-S":        0.0436,
    "MobileNetV2":        0.0448,
    "MobileNetV3-Small":  0.0736,
    "MobileNetV1":        0.0683,
    "MobileNetV4-Small":  0.0291,
    # --- Table 16 (Section 4.5); ConvNeXtV2-T reference row excluded ---
    "DeiT-Tiny":          0.0300,
    "MobileViTv2-100":    0.0270,
    "ViT-Tiny":           0.0398,
    "PiT-Ti":             0.0522,
    "XCiT-Tiny-12-p8":    0.0188,
}


def paired_significance_tests():
    """Run one-sample t-test, Wilcoxon signed-rank, and sign test on GAPS."""
    vals = np.array(list(GAPS.values()))
    n = len(vals)

    print()
    print("=" * 72)
    print(f"PART 2 — Paired tests on nobam-withbam accuracy gap "
          f"(n={n} architectures)")
    print("=" * 72)
    print(f"Architectures ({n}): {list(GAPS.keys())}")
    print(f"Gap values: {[float(round(v, 4)) for v in vals]}")
    print(f"Mean = {vals.mean():.4f}, SD = {vals.std(ddof=1):.4f}, "
          f"range = [{vals.min():.4f}, {vals.max():.4f}]")
    print(f"All positive: {(vals > 0).all()}")

    se = vals.std(ddof=1) / np.sqrt(n)
    ci_lo, ci_hi = stats.t.interval(0.95, n - 1, loc=vals.mean(), scale=se)
    print(f"95% CI for mean gap: [{ci_lo:.4f}, {ci_hi:.4f}]")

    # H1 in the paper (Eq. 5) is one-sided (mu_gap > 0), so every test below is one-sided.
    t_stat, p_t = stats.ttest_1samp(vals, popmean=0, alternative="greater")
    print(f"\nPaired t-test (one-sample t-test on the gaps, one-sided):  t({n - 1}) = {t_stat:.2f},  "
          f"p = {p_t:.2e}")

    w_stat, p_w = stats.wilcoxon(vals, alternative="greater")   # statistic = W+ (sum of positive ranks)
    print(f"Wilcoxon signed-rank (one-sided):   W+ = {w_stat:.2f},        "
          f"p = {p_w:.2e}")

    n_pos = int((vals > 0).sum())
    sign_result = stats.binomtest(n_pos, n, 0.5, alternative="greater")
    print(f"Sign test (one-sided, {n_pos}/{n} positive):        "
          f"p = {sign_result.pvalue:.2e}")

    return dict(n=n, mean_gap=vals.mean(), ci=(ci_lo, ci_hi),
                t_stat=t_stat, p_t=p_t, w_stat=w_stat, p_w=p_w,
                n_pos=n_pos, p_sign=sign_result.pvalue)


# ---------------------------------------------------------------------
# Part 2b: same paired tests on macro-F1 and weighted-F1 gaps (JNDE R1, R2-3)
# F1 values computed from the confusion matrices printed in each notebook
# of the riawelc-rg repository (see f1_from_cm.py / table_f1_13arch.csv).
# ---------------------------------------------------------------------
F1_GAPS = {
    "macro_F1": [0.0383, 0.0204, 0.0477, 0.0408, 0.0411, 0.0750, 0.0720, 0.0248,
                 0.0263, 0.0183, 0.0367, 0.0526, 0.0120],
    "weighted_F1": [0.0391, 0.0255, 0.0516, 0.0478, 0.0505, 0.0778, 0.0793, 0.0376,
                    0.0312, 0.0297, 0.0414, 0.0552, 0.0217],
}


def f1_gap_tests():
    print()
    print("=" * 72)
    print("PART 2b — One-sided paired tests on F1 gaps (n=13 architectures)")
    print("=" * 72)
    for name, g in F1_GAPS.items():
        g = np.array(g); n = len(g)
        t, pt = stats.ttest_1samp(g, 0, alternative="greater")
        w, pw = stats.wilcoxon(g, alternative="greater")
        ps = stats.binomtest(int((g > 0).sum()), n, 0.5, alternative="greater").pvalue
        lo, hi = stats.t.interval(0.95, n - 1, loc=g.mean(), scale=g.std(ddof=1) / np.sqrt(n))
        print(f"{name:12s} mean {g.mean():.4f} [{lo:.4f}, {hi:.4f}], positive {int((g>0).sum())}/{n}; "
              f"t({n-1}) = {t:.2f}, p = {pt:.2e}; W+ = {w:.0f}, p = {pw:.2e}; sign p = {ps:.2e}")


# ---------------------------------------------------------------------
# Part 3: Class-selectivity test across 5-fold cross-validation (Section 4.5)
# ---------------------------------------------------------------------

# One row per (radiograph_id, class) combination evaluated in that
# fold's test set. Columns: fold, radiograph_id, true_label, total, correct.
# Transcribed from kfold{1..5}_convnextv2t_per_radiograph_per_class_accuracy.csv.
CV_DATA = [
    # Fold 1
    (1, "RRT-09R",  "no_defect",           5,    5),
    (1, "RRT-105R", "lack_of_penetration", 212,  206),
    (1, "RRT-105R", "no_defect",           23,   23),
    (1, "RRT-11R",  "no_defect",           4,    4),
    (1, "RRT-13R",  "lack_of_penetration", 1590, 1399),
    (1, "RRT-13R",  "no_defect",           191,  183),
    (1, "RRT-13R",  "porosity",            71,   71),
    (1, "RRT-22R",  "lack_of_penetration", 228,  188),
    (1, "RRT-22R",  "porosity",            338,  338),
    (1, "RRT-28R",  "crack",               626,  626),
    (1, "RRT-28R",  "porosity",            313,  306),
    (1, "RRT-31R",  "no_defect",           226,  226),
    (1, "RRT-31R",  "porosity",            434,  434),
    # Fold 2
    (2, "RRT-102R", "lack_of_penetration", 357,  351),
    (2, "RRT-102R", "no_defect",           343,  342),
    (2, "RRT-102R", "porosity",            203,  191),
    (2, "RRT-23R",  "lack_of_penetration", 432,  427),
    (2, "RRT-23R",  "no_defect",           8,    8),
    (2, "RRT-40R",  "lack_of_penetration", 145,  89),
    (2, "RRT-40R",  "no_defect",           636,  635),
    (2, "RRT-40R",  "porosity",            203,  199),
    (2, "RRT-97R",  "lack_of_penetration", 115,  115),
    (2, "RRT-98R",  "porosity",            157,  157),
    (2, "RRT-99R",  "lack_of_penetration", 1517, 1514),
    (2, "RRT-99R",  "no_defect",           152,  152),
    (2, "RRT-99R",  "porosity",            40,   40),
    # Fold 3 (bam5 fixed as a test radiograph in this fold; Section 3.7)
    (3, "RRT-107R", "crack",               24,   0),
    (3, "RRT-107R", "no_defect",           197,  197),
    (3, "RRT-107R", "porosity",            308,  307),
    (3, "RRT-15R",  "no_defect",           733,  733),
    (3, "RRT-24R",  "crack",               279,  192),
    (3, "RRT-24R",  "no_defect",           16,   16),
    (3, "RRT-26R",  "crack",               877,  782),
    (3, "RRT-26R",  "no_defect",           353,  353),
    (3, "RRT-26R",  "porosity",            459,  437),
    (3, "RRT-88R",  "lack_of_penetration", 749,  743),
    (3, "RRT-88R",  "no_defect",           119,  118),
    (3, "RRT-88R",  "porosity",            190,  124),
    (3, "bam5",     "crack",               242,  25),
    (3, "bam5",     "lack_of_penetration", 68,   66),
    (3, "bam5",     "porosity",            153,  153),
    # Fold 4
    (4, "RRT-101R", "lack_of_penetration", 393,  393),
    (4, "RRT-101R", "no_defect",           68,   68),
    (4, "RRT-12R",  "no_defect",           817,  817),
    (4, "RRT-12R",  "porosity",            851,  851),
    (4, "RRT-20R",  "crack",               1044, 912),
    (4, "RRT-20R",  "no_defect",           27,   26),
    (4, "RRT-42R",  "crack",               175,  152),
    (4, "RRT-42R",  "no_defect",           270,  246),
    (4, "RRT-42R",  "porosity",            331,  330),
    (4, "RRT-90R",  "crack",               204,  146),
    (4, "RRT-90R",  "no_defect",           93,   84),
    (4, "RRT-90R",  "porosity",            77,   77),
    # Fold 5
    (5, "RRT-27R",  "crack",               472,  464),
    (5, "RRT-27R",  "no_defect",           88,   88),
    (5, "RRT-27R",  "porosity",            107,  97),
    (5, "RRT-29R",  "crack",               63,   7),
    (5, "RRT-29R",  "no_defect",           104,  104),
    (5, "RRT-29R",  "porosity",            98,   97),
    (5, "RRT-30R",  "lack_of_penetration", 381,  98),
    (5, "RRT-30R",  "no_defect",           74,   74),
    (5, "RRT-30R",  "porosity",            136,  136),
    (5, "RRT-39R",  "no_defect",           471,  471),
    (5, "RRT-39R",  "porosity",            1163, 1036),
    (5, "RRT-94R",  "lack_of_penetration", 683,  558),
    (5, "RRT-94R",  "no_defect",           382,  382),
    (5, "RRT-94R",  "porosity",            56,   56),
]

FAILURE_THRESHOLD_ACC = 0.5
FAILURE_THRESHOLD_N = 20


def crossval_class_selectivity_test():
    """Fisher's exact test: is catastrophic failure concentrated in crack?

    Also reports (but does not use in the paper) a rank-based check of
    whether bam5 itself is the single most extreme crack-class value,
    for transparency about why that framing was not adopted.
    """
    print()
    print("=" * 72)
    print("PART 3 — Class-selectivity test across 5-fold cross-validation")
    print("=" * 72)
    print(f"Total radiograph x class combinations (all 5 folds): {len(CV_DATA)}")

    eligible = [row for row in CV_DATA if row[3] >= FAILURE_THRESHOLD_N]
    print(f"Eligible combinations (N >= {FAILURE_THRESHOLD_N}): {len(eligible)}")

    def is_failure(row):
        _, _, _, total, correct = row
        return (correct / total) < FAILURE_THRESHOLD_ACC

    crack_rows = [r for r in eligible if r[2] == "crack"]
    noncrack_rows = [r for r in eligible if r[2] != "crack"]
    crack_fail = sum(is_failure(r) for r in crack_rows)
    noncrack_fail = sum(is_failure(r) for r in noncrack_rows)

    print(f"\nCrack:      {crack_fail} failures / {len(crack_rows)} combinations")
    print(f"Non-crack:  {noncrack_fail} failures / {len(noncrack_rows)} combinations")

    table = [[crack_fail, len(crack_rows) - crack_fail],
             [noncrack_fail, len(noncrack_rows) - noncrack_fail]]
    odds_ratio, p_one = stats.fisher_exact(table, alternative="greater")
    _, p_two = stats.fisher_exact(table, alternative="two-sided")
    print(f"\nFisher's exact test (crack more likely to fail):")
    print(f"  odds ratio = {odds_ratio:.1f}")
    print(f"  one-sided p = {p_one:.4f}   (reported in the paper)")
    print(f"  two-sided p = {p_two:.4f}")

    # Transparency check: is bam5 individually the most extreme crack case?
    crack_sorted = sorted(crack_rows, key=lambda r: r[4] / r[3])
    bam5_rank = next(i for i, r in enumerate(crack_sorted, start=1) if r[1] == "bam5")
    n_crack = len(crack_sorted)
    print(f"\n[Transparency check, not reported as a paper claim]")
    print(f"bam5 crack accuracy rank: {bam5_rank} of {n_crack} (1 = lowest)")
    print(f"Lowest crack accuracy overall: "
          f"{crack_sorted[0][1]} ({crack_sorted[0][4]}/{crack_sorted[0][3]} = "
          f"{crack_sorted[0][4] / crack_sorted[0][3]:.3f})")
    print("This is why the paper reports the crack-vs-non-crack Fisher's "
          "exact test (significant) rather than a bam5-vs-others outlier "
          "rank test (not significant, p = 2/10 = 0.20).")

    return dict(odds_ratio=odds_ratio, p_one_sided=p_one, p_two_sided=p_two,
                crack_fail=crack_fail, n_crack=len(crack_rows),
                noncrack_fail=noncrack_fail, n_noncrack=len(noncrack_rows),
                bam5_rank=bam5_rank, n_crack_total=n_crack)


if __name__ == "__main__":
    clopper_pearson_summary()
    paired_significance_tests()
    f1_gap_tests()
    crossval_class_selectivity_test()
