"""Shortcut sanity check: can a tiny classifier tell real from fake using ONLY file size and colour statistics?
If yes, the dataset leaks the label through something that is not 'AI-ness' and any detector score is suspect."""
import os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURE_GROUPS = {
    "file_size": ["size_kb"],
    "colour_stats": ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b"],
    "both": ["size_kb", "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b"],
}


def image_features(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    m, s = a.mean((0, 1)), a.std((0, 1))
    return dict(size_kb=os.path.getsize(path) / 1024, mean_r=m[0], mean_g=m[1], mean_b=m[2],
                std_r=s[0], std_g=s[1], std_b=s[2])


def run_check(df, max_acc=0.55, seed=0):
    """df: columns split, label + feature columns. Train on split=='train', score on split=='test'.
    Two tiny models (logistic regression, depth-3 tree) x three feature sets. Returns (table, passed).
    max_acc: accuracy tolerated as 'near 50%'."""
    tr, te = df[df.split == "train"], df[df.split == "test"]
    rows = []
    for fname, cols in FEATURE_GROUPS.items():
        models = {"logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                  "tree(depth3)": DecisionTreeClassifier(max_depth=3, random_state=seed)}
        for mname, model in models.items():
            model.fit(tr[cols], tr.label)
            p = model.predict_proba(te[cols])[:, 1]
            acc = accuracy_score(te.label, p > 0.5)
            lo = acc - 1.96 * np.sqrt(acc * (1 - acc) / len(te))      # normal-approx 95% CI lower bound
            rows.append(dict(features=fname, model=mname, acc=acc, acc_lo=lo, auc=roc_auc_score(te.label, p), n_test=len(te)))
    table = pd.DataFrame(rows)
    # Leak = clearly above 50% (beyond sampling noise) AND above the user's tolerance. On a tiny test set an
    # accuracy of 0.58 is just noise, so the CI condition stops false alarms.
    leaks = (table.acc > max_acc) & (table.acc_lo > 0.5)
    return table, bool(not leaks.any())
