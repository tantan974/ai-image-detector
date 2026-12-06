"""Shortcut test: do the detectors rely on the real images' JPEG history / upsampling from COCO?

COCO photos were JPEG-compressed and are resized ~480 -> 512 here, while SD images are native 512 PNG.
We apply those same two operations to the FAKE test images (and, as a control, to real ones) and see
whether the detectors still call the fakes fake.

python scripts/resample_check.py --tag baseline
Writes results/resample_check_<tag>.csv
"""
import argparse, io, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from PIL import Image
from src.config import load_config, ROOT
from src.data import build_samples, find_data_dir
from src.detectors import Detector


def jpeg90(img):
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=90); buf.seek(0)
    return Image.open(buf).convert("RGB")


def resample480(img):
    """Shrink to 480 then back to 512 (Lanczos), like the real images' upsampling."""
    return img.resize((480, 480), Image.LANCZOS).resize((512, 512), Image.LANCZOS)


CONDITIONS = {"none": lambda im: im, "jpeg90": jpeg90, "resample480": resample480,
              "jpeg90+resample480": lambda im: jpeg90(resample480(im))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline"); ap.add_argument("--n", type=int, default=200); ap.add_argument("--data")
    a = ap.parse_args()
    cfg = load_config(); d = find_data_dir(a.data or cfg["data"]["dir"])
    s = build_samples(d, cfg["data"]["splits"], cfg["seed"])
    test = s[s.split == "test"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for kind in ["clip", "resnet"]:
        det = Detector(kind, a.tag, cfg, device)
        for label, name in [(1, "fake (sd15)"), (0, "real")]:
            paths = test[test.label == label].path.head(a.n).tolist()
            for cname, fn in CONDITIONS.items():
                p = np.array([det.score_image(fn(Image.open(d / q).convert("RGB"))) for q in paths])
                # fraction called fake at the usual 0.5 threshold
                rows.append(dict(detector=kind, images=name, condition=cname, n=len(p),
                                 pct_called_fake=round(100 * float((p > 0.5).mean()), 1), mean_p_fake=round(float(p.mean()), 3)))
                print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results" / f"resample_check_{a.tag}.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
