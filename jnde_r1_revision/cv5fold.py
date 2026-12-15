"""Shared loader: per-radiograph, per-class accuracy of the 5-fold radiograph-level
cross-validation, stacked from ../kfold{1..5}_per_radiograph_per_class_accuracy.csv
(outputs of ../fold{1..5}_cv.ipynb). Adds the Eq. 4 failure flag
(Acc < 0.5 and N >= 20)."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def load_cv():
    parts = []
    for k in range(1, 6):
        d = pd.read_csv(os.path.join(HERE, '..', f'kfold{k}_per_radiograph_per_class_accuracy.csv'))
        d.insert(0, 'fold', k)
        parts.append(d)
    cv = pd.concat(parts, ignore_index=True)
    cv['failure_eq4'] = (cv.accuracy < 0.5) & (cv.total >= 20)
    return cv


def test_fold_of_radiograph():
    cv = load_cv()
    return cv.drop_duplicates('radiograph_id').set_index('radiograph_id').fold
