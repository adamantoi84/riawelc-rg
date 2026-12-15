"""Section 3.3 / Supplementary Table S4: pixel-level confirmation of near-duplicate
candidates over a grid of thresholds.

Input: data/neardup_pairs_le10.csv.gz, output of notebooks/t8_near_duplicate_scan.ipynb
(all patch pairs within a pHash or dHash Hamming distance of 10, with the mean
absolute difference (MAD) and Pearson correlation of their 64x64 grey-level versions,
computed for pairs from different radiographs).
A pair counts as a near-duplicate when MAD64 < m and corr64 > r."""
import os
import pandas as pd
from cv5fold import test_fold_of_radiograph

os.chdir(os.path.dirname(os.path.abspath(__file__)))
P = pd.read_csv('data/neardup_pairs_le10.csv.gz')
fold = test_fold_of_radiograph()
u = P.drop_duplicates(['i', 'j']).copy()
u['diff_cv_fold'] = u.radiograph_id_i.map(fold) != u.radiograph_id_j.map(fold)
rows = []
for mad in [3, 4, 5, 6]:
    for r in [0.85, 0.90, 0.95]:
        m = (u.mad64 < mad) & (u.corr64 > r)
        rows.append({'MAD64 <': mad, 'corr64 >': r,
                     'cross_split (primary split)': int((m & u.cross_split).sum()),
                     'cross_radiograph, different CV folds': int((m & u.cross_radiograph & u.diff_cv_fold).sum()),
                     'of which cross_label': int((m & u.cross_radiograph & u.diff_cv_fold & u.cross_label).sum())})
g = pd.DataFrame(rows)
print(g.to_string(index=False))
c = u[u.cross_split & u.mad64.notna()]
print(f'\ncross-split pairs with a pixel comparison: {len(c)}, min MAD64 {c.mad64.min():.3f}, max corr64 {c.corr64.max():.3f}')
g.to_csv('results/neardup_pixel_threshold_grid.csv', index=False)
