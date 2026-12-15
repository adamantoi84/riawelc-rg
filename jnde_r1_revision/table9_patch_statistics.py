"""Table 9 and Section 4.4: patch-level statistics of bam5 relative to the RRT domain.

Input: data/domain_statistical_features.csv.gz (13 features for each of the 21,964
patches; output of notebooks/domain_classifier_rrt_vs_bam5.ipynb).
bam5 value = mean over the 463 bam5 patches; RRT mean and SD = over the 21,501 RRT
patches (sample SD, as printed in Table 9); Pct. = percentile of the bam5 value within the RRT patch
distribution (share of RRT patches below it). Also ranks the 29 radiographs by mean
sharpness (Laplacian variance), with z against the 28 RRT radiographs (population SD)."""
import os
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv('data/domain_statistical_features.csv.gz')
rrt, bam = df[df.radiograph_id != 'bam5'], df[df.radiograph_id == 'bam5']
print(f'patches: RRT {len(rrt)}, bam5 {len(bam)}')
rows = []
for f in ['p95_intensity', 'p75_intensity', 'max_intensity', 'std_intensity', 'sharpness_laplacian_var']:
    v, m, s = bam[f].mean(), rrt[f].mean(), rrt[f].std(ddof=1)
    rows.append({'feature': f, 'bam5_value': v, 'rrt_mean': m, 'rrt_std': s,
                 'z': (v - m) / s, 'pct': 100 * (rrt[f] < v).mean()})
t = pd.DataFrame(rows)
print(t.round(3).to_string(index=False))
sharp = df.groupby('radiograph_id').sharpness_laplacian_var.mean().sort_values()
ref = sharp.drop('bam5')
print(f'\nlowest mean sharpness: {list(sharp.index[:3])}; bam5 z vs 28 RRT radiographs = '
      f'{(sharp["bam5"] - ref.mean()) / ref.std(ddof=0):.2f}')
