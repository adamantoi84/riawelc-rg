"""Table 16 (bam5 crack column) and the single-model gap check of Section 4.5:
accuracy on bam5 and on the RRT test radiographs, measured directly from the per-patch
predictions saved by a with-bam5 notebook (<model>_withbam_test_predictions.csv; the
YOLO11 notebook saves yolo11n_test_predictions.csv). These prediction files are notebook
outputs and are not stored in the repository.

Rows follow torchvision ImageFolder order: class blocks (crack, lack_of_penetration,
no_defect, porosity), files sorted by name within each block. 'RRT-*' sorts before
'bam5_*' (ASCII 'R' < 'b'), so bam5 is the tail of each class block. Each file is
checked against the confusion matrix printed in its notebook (cm_transcribed.py).

Usage: python bam5_direct_accuracy.py <run_name>=<predictions.csv> [...]
       e.g. convnextv2_tiny_withbam=convnextv2_tiny_withbam_test_predictions.csv
The counts it prints are the ones hard-coded in single_model_gap.py."""
import sys
import numpy as np
import pandas as pd
from cm_transcribed import CM

CLS = ['crack', 'lack_of_penetration', 'no_defect', 'porosity']
N_ALL = {'crack': 714, 'lack_of_penetration': 1045, 'no_defect': 940, 'porosity': 788}
N_BAM = {'crack': 242, 'lack_of_penetration': 68, 'no_defect': 0, 'porosity': 153}


def analyse(path, run):
    d = pd.read_csv(path)
    assert len(d) == 3487, len(d)
    assert list(d.true_label.drop_duplicates()) == CLS, 'class blocks out of order'
    assert d.true_label.value_counts().to_dict() == N_ALL
    cm = pd.crosstab(d.true_idx, d.pred_idx).reindex(index=range(4), columns=range(4), fill_value=0).values
    assert (cm == np.array(CM[run])).all(), f'confusion matrix mismatch for {run}'
    d['domain'] = 'RRT'
    for c in CLS:
        idx = d.index[d.true_label == c]
        if N_BAM[c]:
            d.loc[idx[-N_BAM[c]:], 'domain'] = 'bam5'
    d['ok'] = d.true_idx == d.pred_idx
    out = {'run': run}
    for dom in ['RRT', 'bam5']:
        s = d[d.domain == dom]
        out[f'{dom}_acc'] = s.ok.mean()
        for c in CLS:
            t = s[s.true_label == c]
            if len(t):
                out[f'{dom}_{c}_correct'] = int(t.ok.sum())
    bc = d[(d.domain == 'bam5') & (d.true_label == 'crack')]
    out['bam5_crack_to_lp'] = int((bc.pred_label == 'lack_of_penetration').sum())
    return out


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rows = [analyse(p, r) for r, p in (a.split('=', 1) for a in sys.argv[1:])]
    pd.set_option('display.width', 250)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
