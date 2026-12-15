"""Section 4.6 / Table 17: per-class embedding distance of each radiograph versus its
5-fold cross-validation accuracy.

Input: data/pdist_all_radiographs.csv, output of notebooks/t7_pdist_all_radiographs.ipynb
(cosine distance of each radiograph's class centroid to the leave-one-out RRT centroid,
for three embeddings: the primary ConvNeXtV2-T, the Fold-5 ConvNeXtV2-T, and an
ImageNet-pretrained ConvNeXtV2-T without fine-tuning).
Reports the distance rank of each Eq. 4 failure within its class and the Spearman
correlation between distance and CV accuracy for the radiograph-class cells with at
least 20 patches that the Fold-5 model had not seen (n = 17)."""
import os
import pandas as pd
from scipy import stats
from cv5fold import load_cv

os.chdir(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv('data/pdist_all_radiographs.csv')
acc = load_cv().rename(columns={'true_label': 'class'})[['radiograph_id', 'class', 'fold', 'total', 'accuracy', 'failure_eq4']]
cells = d[d['class'] != 'ALL'].merge(acc, on=['radiograph_id', 'class'], how='left')
assert cells.accuracy.notna().all()
cells['rank_in_class'] = cells.groupby(['embedding', 'class']).cos_loo.rank(ascending=False, method='min').astype(int)
cells['n_in_class'] = cells.groupby(['embedding', 'class']).radiograph_id.transform('count')
pd.set_option('display.width', 250)

print('== Eq. 4 failures: per-class leave-one-out distance rank (1 = farthest)')
f = cells[cells.failure_eq4]
print(f[['embedding', 'class', 'radiograph_id', 'n', 'seen_in_training_or_val', 'fold', 'accuracy',
         'cos_loo', 'cos_loo_z', 'rank_in_class', 'n_in_class']].round(3).to_string(index=False))

sub = cells[(cells.embedding == 'fold5') & (~cells.seen_in_training_or_val) & (cells.n >= 20)]
r = stats.spearmanr(sub.cos_loo, sub.accuracy)
print(f'\nSpearman(distance, CV accuracy), Fold-5 model, unseen cells with n >= 20: '
      f'rho = {r.statistic:.3f}, p = {r.pvalue:.4f}, n = {len(sub)}')

g = d[(d['class'] == 'ALL') & d.radiograph_id.isin(['bam5', 'RRT-29R', 'RRT-30R', 'RRT-107R'])]
print('\n== pooled classes (ALL)')
print(g[['embedding', 'radiograph_id', 'seen_in_training_or_val', 'cos_loo', 'cos_loo_pct', 'cos_loo_z']].round(3).to_string(index=False))
cells.to_csv('results/pdist_cells_with_cv_accuracy.csv', index=False, float_format='%.6f')
