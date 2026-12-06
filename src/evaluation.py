"""Metrics shared by every detector: accuracy (threshold 0.5), ROC-AUC, average precision per evaluation set."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score


def binary_metrics(y, p):
    """y: 0 real / 1 fake; p: probability of fake."""
    y, p = np.asarray(y), np.asarray(p)
    return dict(acc=float(accuracy_score(y, p > 0.5)), auc=float(roc_auc_score(y, p)),
                ap=float(average_precision_score(y, p)), n=len(y))


def evaluate_sets(score_fn, sets):
    """score_fn(df) -> probabilities of 'fake' for each row of df. sets: name -> DataFrame (from data.eval_sets)."""
    rows = []
    for name, df in sets.items():
        rows.append(dict(set=name, **binary_metrics(df.label.values, score_fn(df))))
    return pd.DataFrame(rows)
