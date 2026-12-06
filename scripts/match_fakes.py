"""Give the generated images the same processing history as the real COCO photos.

Why: the real images were JPEG-compressed photos that were resized ~480 -> 512 px, while the generated
images are native 512 px PNGs. resample_check.py showed CLIP partly relies on that difference.
Here every generated image goes through: resize to 480 -> JPEG (quality 80-95, seeded per image) -> resize
back to 512, saved as PNG, so JPEG blocks sit on a 480-px grid that is then upsampled, as in the reals.
The quality range is a guess (COCO's real quality is unknown), so the match is approximate.

python scripts/match_fakes.py        -> data/ai_image_detector_data_matched (real images are referenced, not copied)
"""
import argparse, io, json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from PIL import Image
from src.config import load_config
from src.data import find_data_dir


def match(img, seed_key, seed):
    q = int(np.random.default_rng([seed, seed_key]).integers(80, 96))
    small = img.convert("RGB").resize((480, 480), Image.LANCZOS)
    buf = io.BytesIO(); small.save(buf, format="JPEG", quality=q); buf.seek(0)
    return Image.open(buf).convert("RGB").resize((512, 512), Image.LANCZOS)


def process(src_dir, out_dir, rel_paths, seed):
    n = 0
    for rel in rel_paths:
        s, o = src_dir / rel, out_dir / rel
        if not s.exists(): continue
        o.parent.mkdir(parents=True, exist_ok=True)
        key = int(Path(rel).stem)                         # file name is the COCO id -> deterministic
        tmp = o.with_suffix(".tmp")
        match(Image.open(s), key, seed).save(tmp, format="PNG"); tmp.replace(o)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_config()
    src = find_data_dir(a.data or cfg["data"]["dir"])
    out = Path(a.out) if a.out else src.parent / (src.name + "_matched")
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(src / "manifest.csv")
    nf = process(src, out, man.fake_path, cfg["seed"])
    man["real_path"] = ["../" + src.name + "/" + p for p in man.real_path]    # reals are referenced, not copied
    man.to_csv(out / "manifest.csv", index=False)
    um = pd.read_csv(src / "unseen_manifest.csv")
    nu = 0
    for col in [c for c in um.columns if c.endswith("_path")]:
        nu += process(src, out, um[col], cfg["seed"])
    um.to_csv(out / "unseen_manifest.csv", index=False)
    shutil.copy(src / "generation_config.json", out / "generation_config.json")
    json.dump({"source": src.name, "jpeg_quality": [80, 95], "resize": [480, 512], "seed": cfg["seed"]},
              open(out / "matching.json", "w"), indent=1)
    print(f"matched {nf} sd15 + {nu} unseen images -> {out}")


if __name__ == "__main__":
    main()
