"""Logistic-regression probe on frozen features."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_probe(Xtr, ytr, Xval, yval, Cs, seed=0):
    """Pick the regularisation strength C by validation AUC (never by test/unseen). Returns (model, best_C, {C: val_auc})."""
    best, scores = None, {}
    for C in Cs:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, random_state=seed))
        m.fit(Xtr, ytr)
        scores[C] = float(roc_auc_score(yval, m.predict_proba(Xval)[:, 1]))
        if best is None or scores[C] > scores[best[1]]:
            best = (m, C)
    return best[0], best[1], scores
