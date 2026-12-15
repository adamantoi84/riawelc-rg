"""Sensitivity of the class-selective failure criterion (Eq. 4; Supplementary Table S2)
Acc(r,c) < a  and  N(r,c) >= n, over a grid of (a, n).
Input: 5-fold per-radiograph per-class accuracy (67 combinations), see cv5fold.py."""
import pandas as pd, numpy as np
from scipy import stats
import os
from cv5fold import load_cv
os.chdir(os.path.dirname(os.path.abspath(__file__)))
cv = load_cv()
A = [0.4, 0.5, 0.6, 0.7]; Nmin = [10, 20, 30, 50]
rows = []
for n in Nmin:
    e = cv[cv.total >= n]
    crack = e[e.true_label == 'crack']; non = e[e.true_label != 'crack']
    for a in A:
        fc = int((crack.accuracy < a).sum()); fn = int((non.accuracy < a).sum())
        table = [[fc, len(crack) - fc], [fn, len(non) - fn]]
        orr, p = stats.fisher_exact(table, alternative='greater')
        fails = e[e.accuracy < a]
        rows.append(dict(acc_threshold=a, n_min=n, eligible=len(e), crack_eligible=len(crack),
                         crack_failures=fc, noncrack_eligible=len(non), noncrack_failures=fn,
                         total_failures=len(fails), odds_ratio=orr, fisher_p_one_sided=p,
                         bam5_crack_flagged=bool(((fails.radiograph_id == 'bam5') & (fails.true_label == 'crack')).any()),
                         failures='; '.join(f'{r.radiograph_id}/{r.true_label}({r.accuracy:.3f},N={r.total})' for r in fails.itertuples())))
out = pd.DataFrame(rows)
out.to_csv('results/eq4_sensitivity_grid.csv', index=False, float_format='%.4f')
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 200)
print(out.drop(columns='failures').to_string(index=False))
print()
for r in out[out.acc_threshold.isin([0.5, 0.7])].itertuples():
    print(f'a<{r.acc_threshold}, N>={r.n_min}: {r.failures}')
