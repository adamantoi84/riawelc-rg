"""T-7 (P_stat, P_clf) applied to every radiograph, not only bam5.
Input: domain_statistical_features.csv (13 features per patch, all 21,964 patches),
output of notebooks/domain_classifier_rrt_vs_bam5.ipynb.
P_stat: radiograph-level mean of each feature; rank of the target radiograph among
        the other RRT radiographs (empirical percentile), overall and per class.
P_clf : Random Forest (300 trees, class_weight balanced) target-vs-rest, balanced
        sampling, 10 repeats. The rest side is split by radiograph (GroupShuffleSplit)
        so no non-target radiograph is in both train and test. Reference set: the
        28 RRT radiographs (for an RRT target: the other 27; bam5 is left out)."""
import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import roc_auc_score
F = ['mean_intensity','std_intensity','min_intensity','max_intensity','median_intensity','p25_intensity',
     'p75_intensity','p95_intensity','contrast_range','entropy','skewness','kurtosis','sharpness_laplacian_var']
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv('data/domain_statistical_features.csv.gz')
rad = df.groupby('radiograph_id')[F].mean()
n_patch = df.groupby('radiograph_id').size()

def ref_ids(t):
    return [r for r in rad.index if r != t and r != 'bam5']

def p_stat(t):
    out = {}
    for f in F:
        ref = rad.loc[ref_ids(t), f]
        out[f'{f}_pct'] = 100 * (ref < rad.loc[t, f]).mean()          # % of reference radiographs below
        out[f'{f}_z'] = (rad.loc[t, f] - ref.mean()) / ref.std(ddof=1)
    return out

def p_clf(t, repeats=10):
    tgt = df[df.radiograph_id == t]; rest = df[df.radiograph_id.isin(ref_ids(t))]
    n = len(tgt); aucs, imps = [], []
    for s in range(repeats):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=s)
        tr_g, te_g = next(gss.split(rest, groups=rest.radiograph_id))
        r_tr, r_te = rest.iloc[tr_g], rest.iloc[te_g]
        t_tr, t_te = train_test_split(tgt, test_size=0.2, random_state=s)
        r_tr = r_tr.sample(n=min(len(t_tr), len(r_tr)), random_state=s)
        r_te = r_te.sample(n=min(len(t_te), len(r_te)), random_state=s)
        Xtr = pd.concat([t_tr, r_tr]); Xte = pd.concat([t_te, r_te])
        ytr = (Xtr.radiograph_id == t).astype(int); yte = (Xte.radiograph_id == t).astype(int)
        rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=s, n_jobs=-1)
        rf.fit(Xtr[F], ytr)
        aucs.append(roc_auc_score(yte, rf.predict_proba(Xte[F])[:, 1])); imps.append(rf.feature_importances_)
    imp = pd.Series(np.mean(imps, 0), index=F).sort_values(ascending=False)
    return {'rf_auc_mean': np.mean(aucs), 'rf_auc_sd': np.std(aucs, ddof=1),
            'top_feature': imp.index[0], 'top_importance': imp.iloc[0],
            'sharpness_importance': imp['sharpness_laplacian_var'],
            'sharpness_importance_rank': int(list(imp.index).index('sharpness_laplacian_var')) + 1}

rows = []
for t in rad.index:
    r = {'radiograph_id': t, 'n_patches': int(n_patch[t])}; r.update(p_stat(t)); r.update(p_clf(t)); rows.append(r)
out = pd.DataFrame(rows).sort_values('rf_auc_mean', ascending=False)
out.to_csv('results/t7_all_radiographs_stat_clf.csv', index=False, float_format='%.4f')
pd.set_option('display.width', 250)
print(out[['radiograph_id','n_patches','rf_auc_mean','rf_auc_sd','top_feature','top_importance','sharpness_importance_rank',
           'sharpness_laplacian_var_pct','sharpness_laplacian_var_z','std_intensity_pct']].round(3).to_string(index=False))
