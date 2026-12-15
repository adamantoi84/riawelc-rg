"""Supplementary Table S1: accuracy, macro-F1, weighted-F1 and crack-class F1 for the
13 architectures (nobam vs withbam). Reads results/f1_all_runs.csv (run f1_from_cm.py
first). `same_RRT_predictions_both_runs` is True when the withbam confusion matrix
equals the nobam matrix plus non-negative bam5 counts (i.e. the RRT test patches were
predicted identically in both runs).
Note: the YOLO11-n-cls nobam notebook in this repository reports accuracy 0.9120;
Table 6 of the paper reports 0.9124 from an earlier run (see DATA_PROVENANCE.md)."""
import os
import numpy as np
import pandas as pd
from cm_transcribed import CM

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ARCH = [('ConvNeXtV2-T', 6, 'convnextv2_tiny'), ('ConvNeXtV2-Femto', 6, 'convnextv2_femto'),
        ('YOLO11-n-cls', 6, 'yolo11n_cls'), ('MobileViT-S', 6, 'mobilevit_s'),
        ('MobileNetV2', 6, 'mobilenetv2'), ('MobileNetV3-Small', 6, 'mobilenetv3_small'),
        ('MobileNetV1', 6, 'mobilenetv1'), ('MobileNetV4-Small', 6, 'mobilenetv4_small'),
        ('DeiT-Tiny', 16, 'deit_tiny'), ('MobileViTv2-100', 16, 'mobilevitv2_100'),
        ('ViT-Tiny', 16, 'vit_tiny'), ('PiT-Ti', 16, 'pit_ti'), ('XCiT-Tiny-12-p8', 16, 'xcit_tiny_12_p8')]
N_BAM = np.array([242, 68, 0, 153])
f = pd.read_csv('results/f1_all_runs.csv').set_index('run')
rows = []
for name, tab, key in ARCH:
    a, b = f.loc[key + '_nobam'], f.loc[key + '_withbam']
    D = np.array(CM[key + '_withbam']) - np.array(CM[key + '_nobam'])
    rows.append(dict(architecture=name, table=tab, acc_nobam=a.accuracy, acc_withbam=b.accuracy,
                     macroF1_nobam=a.macro_f1, macroF1_withbam=b.macro_f1, macroF1_gap=a.macro_f1 - b.macro_f1,
                     weightedF1_nobam=a.weighted_f1, weightedF1_withbam=b.weighted_f1,
                     weightedF1_gap=a.weighted_f1 - b.weighted_f1,
                     crackF1_nobam=a.crack_f1, crackF1_withbam=b.crack_f1,
                     same_RRT_predictions_both_runs=bool((D >= 0).all() and (D.sum(1) == N_BAM).all())))
t = pd.DataFrame(rows)
t.to_csv('results/table_f1_13arch.csv', index=False, float_format='%.4f')
print(t.round(4).to_string(index=False))
