import sys, numpy as np, pandas as pd
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')
from cm_transcribed import CM
CLS = ['crack','lack_of_penetration','no_defect','porosity']
rep = pd.read_csv('data/printed_reports.csv', dtype=str)
rows, problems = [], []
for run, m in CM.items():
    m = np.array(m); r = rep[rep.run == run]
    if r.empty: problems.append(f'{run}: no printed report'); continue
    summ = r[r['class'] == '_summary'].iloc[0]
    n = m.sum(); acc = np.trace(m) / n
    dp = len(summ.precision.split('.')[1])          # decimals printed for accuracy
    if abs(round(acc, dp) - float(summ.precision)) > 1e-9:
        problems.append(f'{run}: acc {acc:.4f} vs printed {summ.precision}')
    tp = np.diag(m); pred = m.sum(0); sup = m.sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        P = np.where(pred > 0, tp / pred, 0.0); R = np.where(sup > 0, tp / sup, 0.0)
        F = np.where(P + R > 0, 2 * P * R / (P + R), 0.0)
    for i, c in enumerate(CLS):
        pr = r[r['class'] == c]
        if pr.empty: continue
        pr = pr.iloc[0]
        if int(pr.support) != sup[i]: problems.append(f'{run}/{c}: support {sup[i]} vs {pr.support}')
        d = len(pr.f1.split('.')[1]); tol = 0.5 * 10**-d + 1e-9
        for name, v, p in [('P', P[i], pr.precision), ('R', R[i], pr.recall), ('F1', F[i], pr.f1)]:
            if abs(v - float(p)) > tol: problems.append(f'{run}/{c}: {name} {v:.4f} vs printed {p}')
    present = sup > 0                       # sklearn macro avg includes absent classes as 0 when labels given;
    macro_all = F.mean()                    # printed fold2 report: check which convention matches
    macro_present = F[present].mean()
    weighted = (F * sup).sum() / n
    dmac = len(summ.recall.split('.')[1]); tolm = 0.5 * 10**-dmac + 1e-9
    mac_ok = 'all' if abs(macro_all - float(summ.recall)) <= tolm else ('present' if abs(macro_present - float(summ.recall)) <= tolm else 'MISMATCH')
    if mac_ok == 'MISMATCH': problems.append(f'{run}: macroF1 {macro_all:.4f}/{macro_present:.4f} vs printed {summ.recall}')
    if abs(weighted - float(summ.f1)) > tolm: problems.append(f'{run}: weightedF1 {weighted:.4f} vs printed {summ.f1}')
    rows.append(dict(run=run, n=int(n), accuracy=acc, macro_f1=macro_all, macro_f1_present_classes=macro_present,
                     weighted_f1=weighted, crack_f1=F[0], lp_f1=F[1], nd_f1=F[2], po_f1=F[3], macro_convention=mac_ok))
df = pd.DataFrame(rows)
df.to_csv('results/f1_all_runs.csv', index=False, float_format='%.4f')
print('runs:', len(df)); print('PROBLEMS:', len(problems)); print('\n'.join(problems) if problems else 'none')
print(df[['run','n','accuracy','macro_f1','weighted_f1','macro_convention']].round(4).to_string(index=False))
