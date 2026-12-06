"""python scripts/make_splits.py [--data DIR]  -> <data>/splits.csv (the sample table). Deterministic given the seed."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
from src.data import build_samples, find_data_dir

ap = argparse.ArgumentParser(); ap.add_argument("--data"); a = ap.parse_args()
cfg = load_config(); d = find_data_dir(a.data or cfg["data"]["dir"])
s = build_samples(d, cfg["data"]["splits"], cfg["seed"])
s.to_csv(d / "splits.csv", index=False)
print(f"data dir: {d}")
print(s.groupby(["split", "source"]).size().unstack(fill_value=0).to_string())
