"""Shortcut sanity check (file size + colour stats only). python scripts/shortcut_check.py [--data DIR]
Writes results/shortcut_check.json. Exit code 1 if the dataset leaks (accuracy above shortcut.max_acc)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from tqdm import tqdm
from src.config import load_config, ROOT
from src.data import build_samples, find_data_dir
from src.shortcut import image_features, run_check

ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out", default="results")
a = ap.parse_args()
cfg = load_config(); d = find_data_dir(a.data or cfg["data"]["dir"])
s = build_samples(d, cfg["data"]["splits"], cfg["seed"])
cache = d / "shortcut_features.csv"                      # features are slow to compute for 10k PNGs: cache them
have = pd.read_csv(cache).set_index("path") if cache.exists() else pd.DataFrame()
todo = [p for p in s.path if p not in have.index]
if todo:
    new = pd.DataFrame([dict(path=p, **image_features(d / p)) for p in tqdm(todo, desc="features")]).set_index("path")
    have = pd.concat([have, new]); have.to_csv(cache)
f = s.join(have, on="path")

table, ok = run_check(f[f.source.isin(["real", "sd15"])], cfg["shortcut"]["max_acc"], cfg["seed"])
print(table.round(3).to_string(index=False))
print("\nmean PNG size (KB) per source:"); sizes = f.groupby("source").size_kb.mean().round(1); print(sizes.to_string())
print("\nVERDICT:", "PASS - no metadata shortcut" if ok else f"FAIL - metadata alone beats {cfg['shortcut']['max_acc']:.0%} accuracy: the data leaks the label")
out = ROOT / a.out; out.mkdir(exist_ok=True)
json.dump({"passed": ok, "max_acc": cfg["shortcut"]["max_acc"], "table": table.round(4).to_dict("records"),
           "mean_size_kb": sizes.to_dict(), "data_dir_used": d.name}, open(out / "shortcut_check.json", "w"), indent=1)
sys.exit(0 if ok else 1)
