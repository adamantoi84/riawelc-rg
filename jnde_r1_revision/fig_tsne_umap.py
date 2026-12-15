"""Regenerates Fig. 4 of the revised manuscript (t-SNE and UMAP panels) from the saved
2-D coordinates (embedding_visualization_coords.csv, output of
../bam5_domain_feature_analysis.ipynb). Coordinates are used as computed; nothing
is re-projected. bam5 points are coloured by defect class (the published Fig. 4
right panel plotted all bam5 points in one colour)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv('data/embedding_visualization_coords.csv.gz')
rrt, b = df[df.domain == 'RRT'], df[df.domain == 'bam5']
GREY, INK, INK2 = '#c4c4c4', '#191919', '#666666'
CLS = [('crack', 'Crack', '#257de0', 'o'),
       ('lack_of_penetration', 'Lack of penetration', '#f47230', 's'),
       ('porosity', 'Porosity', '#00b894', '^')]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#999999',
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})

def purity(x, y, k=10):
    X = np.c_[x, y]; isb = (df.domain == 'bam5').values
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    idx = nn.kneighbors(X[isb], return_distance=False)[:, 1:]
    return isb[idx].mean()

fig, ax = plt.subplots(2, 2, figsize=(7.2, 7.0))
for r, (proj, cx, cy) in enumerate([('t-SNE', 'tsne_1', 'tsne_2'), ('UMAP', 'umap_1', 'umap_2')]):
    a = ax[r, 0]
    a.scatter(rrt[cx], rrt[cy], s=2, c=GREY, lw=0, rasterized=True, label=f'RRT (n={len(rrt):,})')
    a.scatter(b[cx], b[cy], s=10, c='#191919', edgecolors='white', linewidths=0.3, label=f'bam5 (n={len(b)})')
    a.set_title(f'({"ac"[r]}) {proj}: domain', loc='left', fontsize=9.5, color=INK)
    a = ax[r, 1]
    a.scatter(rrt[cx], rrt[cy], s=2, c='#ececec', lw=0, rasterized=True)
    for key, lab, col, mk in CLS:
        s = b[b.label_name == key]
        a.scatter(s[cx], s[cy], s=14, c=col, marker=mk, edgecolors='white', linewidths=0.3, label=f'bam5 {lab} (n={len(s)})')
    a.set_title(f'({"bd"[r]}) {proj}: bam5 by defect class', loc='left', fontsize=9.5, color=INK)
    for a in ax[r]:
        a.set_xlabel(f'{proj} 1'); a.set_ylabel(f'{proj} 2'); a.set_xticks([]); a.set_yticks([])
    print(f'{proj}: mean fraction of bam5 among 10 nearest 2-D neighbours of each bam5 point = {purity(df[cx], df[cy]):.3f}')
h0, l0 = ax[0, 0].get_legend_handles_labels(); h1, l1 = ax[0, 1].get_legend_handles_labels()
fig.legend(h0 + h1, l0 + l1, loc='lower center', ncol=3, frameon=False, fontsize=7.5, markerscale=1.6,
           columnspacing=1.2, handletextpad=0.3)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig('results/fig_tsne_umap_bam5_by_class.png', dpi=300)
fig.savefig('results/fig_tsne_umap_bam5_by_class.pdf')
print('class counts:', b.label_name.value_counts().to_dict(), '| expected bam5 share if mixed:', round(len(b)/len(df),4))
