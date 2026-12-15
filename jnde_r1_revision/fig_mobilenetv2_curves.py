"""Supplementary Fig. S1: MobileNetV2 training/validation curves under the
standard two-phase protocol (30 head-only epochs, lr 1e-4; 15 full fine-tune
epochs, lr 5e-6). Values parsed from the per-epoch printout in
../mobilenetv2_nobam.ipynb. The withbam run shares the
same training/validation data; its head phase is identical and its fine-tune
phase differs by <=0.008 in validation accuracy (non-deterministic cuDNN)."""
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv('data/mobilenetv2_nobam_epoch_log_from_notebook.csv')
BLUE, ORANGE, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#999999',
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for a, m, lab in [(ax[0], 'acc', 'Accuracy'), (ax[1], 'loss', 'Cross-entropy loss')]:
    a.axvspan(30.5, 45.5, color='#f2f2f2', zorder=0)
    a.plot(d.global_epoch, d[f'train_{m}'], color=BLUE, lw=2, label='Training')
    a.plot(d.global_epoch, d[f'val_{m}'], color=ORANGE, lw=2, label='Validation')
    a.set_xlabel('Epoch'); a.set_ylabel(lab); a.set_xlim(0.5, 45.5)
    a.grid(axis='y', color='#e6e6e6', lw=0.6); a.spines[['top', 'right']].set_visible(False)
    a.text(15.5, 1.0, 'Phase 1: head only', transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7.5, color=INK2)
    a.text(38, 1.0, 'Phase 2: full fine-tune', transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7.5, color=INK2)
e = d.iloc[-1]
ax[0].legend(loc='upper left', frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig('results/fig_mobilenetv2_training_curves.png', dpi=300); fig.savefig('results/fig_mobilenetv2_training_curves.pdf')
p2 = d[d.global_epoch > 30]
print('phase1 val acc: start %.3f end %.3f | phase2 end %.3f, gain over last 5 epochs %.3f' %
      (d.val_acc.iloc[0], d.val_acc.iloc[29], e.val_acc, e.val_acc - d.val_acc.iloc[39]))
print('train-val acc gap at end: %.3f' % (e.train_acc - e.val_acc))
