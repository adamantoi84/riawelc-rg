"""Section 4.5 and Table 16: bam5 per-class accuracy of each with-bam5 model and the
single-model gap (accuracy on the 3,024 RRT test patches minus accuracy on all 3,487
test patches of the same model), with one-sided paired tests.

The bam5 correct counts (crack, lack of penetration, porosity) were obtained with
bam5_direct_accuracy.py from each with-bam5 notebook's per-patch predictions; overall
correct counts come from the confusion matrices in cm_transcribed.py."""
import os
import numpy as np
import pandas as pd
from scipy import stats
from cm_transcribed import CM

os.chdir(os.path.dirname(os.path.abspath(__file__)))
BAM5_CORRECT = {  # (crack /242, lack of penetration /68, porosity /153)
    'convnextv2_tiny': (92, 68, 153), 'convnextv2_femto': (134, 68, 152), 'deit_tiny': (111, 68, 152),
    'pit_ti': (42, 68, 153), 'vit_tiny': (70, 68, 153), 'xcit_tiny_12_p8': (65, 68, 153),
    'mobilevitv2_100': (81, 65, 150), 'mobilevit_s': (28, 68, 152), 'mobilenetv1': (42, 68, 135),
    'mobilenetv2': (0, 57, 131), 'mobilenetv3_small': (0, 68, 112), 'mobilenetv4_small': (67, 62, 128),
    'yolo11n_cls': (57, 68, 128)}
rows = []
for k, (c, l, po) in BAM5_CORRECT.items():
    cm = np.array(CM[k + '_withbam'])
    assert cm.sum() == 3487
    corr_all, b = np.trace(cm), c + l + po
    rows.append({'model': k, 'acc_all': corr_all / 3487, 'acc_RRT': (corr_all - b) / 3024, 'acc_bam5': b / 463,
                 'bam5_crack': c / 242, 'bam5_LoP': l / 68, 'bam5_porosity': po / 153})
g = pd.DataFrame(rows)
g['gap_RRT_minus_all'] = g.acc_RRT - g.acc_all
x = g.gap_RRT_minus_all.values
t = stats.ttest_1samp(x, 0, alternative='greater')
w = stats.wilcoxon(x, alternative='greater')
s = stats.binomtest(int((x > 0).sum()), len(x), 0.5, alternative='greater')
pd.set_option('display.width', 250)
print(g.round(4).to_string(index=False))
print(f'\nsingle-model gap, n={len(x)}: mean {x.mean():.4f}, range {x.min():.4f}-{x.max():.4f}, positive {int((x > 0).sum())}/{len(x)}')
print(f'one-sided t({len(x) - 1}) = {t.statistic:.2f}, p = {t.pvalue:.2e}; Wilcoxon W+ = {w.statistic:.0f}, p = {w.pvalue:.2e}; sign test p = {s.pvalue:.2e}')
print(f'crack is the lowest bam5 class in {(g.bam5_crack < g[["bam5_LoP", "bam5_porosity"]].min(1)).sum()}/13 models; '
      f'LoP and porosity both 1.000 in {((g.bam5_LoP == 1) & (g.bam5_porosity == 1)).sum()} models')
g.round(6).to_csv('results/table16_single_model_gap_13models.csv', index=False)
