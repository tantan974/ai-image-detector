"""Frozen CLIP ViT-L/14 + logistic regression. python scripts/clip_probe.py --tag baseline
smoke: python scripts/clip_probe.py --data data/toy --device cpu --workers 0 --limit 8 --tag smoke
Add --augment (and --tag aug) for the robustness-trained probe.
Writes data/features/clip_clean.npz (feature cache), checkpoints/clip_lr_<tag>.joblib, results/clip_probe_<tag>.{json,csv}."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import torch
from src.clip_features import CLIPExtractor, cached_features
from src.config import load_config, ROOT
from src.data import build_samples, eval_sets, find_data_dir
from src.evaluation import evaluate_sets
from src.probe import fit_probe

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--tag", default="baseline"); ap.add_argument("--device")
    ap.add_argument("--workers", type=int); ap.add_argument("--augment", action="store_true", help="also train on randomly degraded copies of the training images"); ap.add_argument("--limit", type=int, help="max images per split/source (smoke)")
    a = ap.parse_args()
    cfg = load_config(); cc = cfg["clip"]
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    workers = cc["num_workers"] if a.workers is None else a.workers
    d = find_data_dir(a.data or cfg["data"]["dir"])
    s = build_samples(d, cfg["data"]["splits"], cfg["seed"])
    if a.limit:
        s = s.groupby(["split", "source"], group_keys=False).head(a.limit)

    ext = CLIPExtractor(cc["model_id"], device)
    cache = d / "features" / "clip_clean.npz"          # shared by every tag: features do not depend on the probe
    feats = lambda df: cached_features(df, d, ext, cache, crop=224,
                                       batch_size=cc["batch_size"], workers=workers)   # CLIP ViT-L/14 needs exactly 224
    tr, va = s[s.split == "train"], s[s.split == "val"]
    Xtr, Xva = feats(tr), feats(va)
    ytr = tr.label.values
    if a.augment:                                  # clean + one deterministic degraded copy of each training image
        from src.degrade import RandomDegrade
        import numpy as np
        Xaug = cached_features(tr, d, ext, d / "features" / "clip_trainaug.npz", pre=RandomDegrade(cfg["augment"], from_path=True, seed=cfg["seed"]),
                               crop=224, batch_size=cc["batch_size"], workers=workers)
        Xtr, ytr = np.vstack([Xtr, Xaug]), np.concatenate([ytr, ytr])
    model, C, val_aucs = fit_probe(Xtr, ytr, Xva, va.label.values, cc["Cs"], cfg["seed"])
    print("val AUC per C:", {k: round(v, 4) for k, v in val_aucs.items()}, "-> C =", C)

    table = evaluate_sets(lambda df: model.predict_proba(feats(df))[:, 1], eval_sets(s, cfg["seed"]))
    print(table.round(4).to_string(index=False))
    (ROOT / "checkpoints").mkdir(exist_ok=True); (ROOT / "results").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "checkpoints" / f"clip_lr_{a.tag}.joblib")
    table.to_csv(ROOT / "results" / f"clip_probe_{a.tag}.csv", index=False)
    json.dump({"tag": a.tag, "augment": a.augment, "model": cc["model_id"], "data_dir": d.name, "best_C": C, "val_auc_per_C": val_aucs,
               "metrics": table.round(4).to_dict("records")}, open(ROOT / "results" / f"clip_probe_{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":        # needed on Windows: DataLoader workers re-import this file
    main()
