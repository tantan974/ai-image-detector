"""Dataset building: manifest -> sample table with caption-level splits -> torch datasets.

Sample table columns: path (relative to data dir), label (0 real, 1 fake), source (real / sd15 / unseen name),
group (COCO image_id = the caption), split (train / val / test / unseen)."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .config import ROOT

NORMS = {"imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
         "clip": ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])}


def find_data_dir(data_dir="data"):
    """Accept the folder either directly or one level down (as copied from Google Drive)."""
    base = Path(data_dir) if Path(data_dir).is_absolute() else ROOT / data_dir
    for c in (base, base / "ai_image_detector_data", base / "ai_image_detector_data_smoke"):
        if (c / "manifest.csv").exists():
            return c
    raise FileNotFoundError(f"no manifest.csv under {base} - see PROGRESS.md for where the data goes")


def assign_splits(ids, fractions, seed):
    """image_id -> split. Splitting by caption (not by file) keeps each real/fake pair together: if the
    real image were in train and its content-matched fake in test, the model could memorise the scene."""
    ids = np.array(sorted(set(ids)))
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_tr = round(len(ids) * fractions["train"]); n_va = round(len(ids) * fractions["val"])
    names = ["train"] * n_tr + ["val"] * n_va + ["test"] * (len(ids) - n_tr - n_va)
    return {int(ids[p]): n for p, n in zip(perm, names)}


def build_samples(data_dir, fractions, seed):
    d = Path(data_dir)
    man = pd.read_csv(d / "manifest.csv")
    # Keep only complete real/fake pairs, so a partially generated set (notebook stopped early) is usable.
    # Splits are assigned over the kept pairs only; the shortcut check and all metrics then use that subset.
    man = man[[(d / r).exists() and (d / f).exists() for r, f in zip(man.real_path, man.fake_path)]]
    split = assign_splits(man.image_id, fractions, seed)
    rows = []
    for r in man.itertuples():
        rows.append(dict(path=r.real_path, label=0, source="real", group=r.image_id, split=split[r.image_id]))
        rows.append(dict(path=r.fake_path, label=1, source="sd15", group=r.image_id, split=split[r.image_id]))
    if (d / "unseen_manifest.csv").exists():                       # other generators: never used for training
        um = pd.read_csv(d / "unseen_manifest.csv")
        for col in [c for c in um.columns if c.endswith("_path")]:
            for r in um.itertuples():
                p = getattr(r, col)
                if (d / p).exists():                                # a generator that failed in the notebook is skipped
                    rows.append(dict(path=p, label=1, source=f"unseen_{col[:-5]}", group=r.image_id, split="unseen"))
    return pd.DataFrame(rows)


def eval_sets(samples, seed=0):
    """name -> DataFrame. 'in_dist' = held-out real + SD1.5. Each unseen generator is paired with an equal
    number of held-out REAL test images (balanced, so accuracy is meaningful)."""
    test = samples[samples.split == "test"]
    sets = {"in_dist": test}
    real_test = test[test.label == 0]
    for src in sorted(s for s in samples.source.unique() if s.startswith("unseen_")):
        fake = samples[samples.source == src]
        real = real_test.sample(min(len(fake), len(real_test)), random_state=seed)
        sets[src] = pd.concat([real, fake])
    return sets


def center_crop_resize(img, size=512):
    """Same preprocessing the data notebook applied to every image: centre square crop, resize, RGB."""
    img = img.convert("RGB"); w, h = img.size; m = min(w, h)
    l, t = (w - m) // 2, (h - m) // 2
    return img.crop((l, t, l + m, t + m)).resize((size, size), Image.LANCZOS)


def get_transform(train, crop=224, norm="imagenet"):
    mean, std = NORMS[norm]
    geo = [T.RandomCrop(crop), T.RandomHorizontalFlip()] if train else [T.CenterCrop(crop)]
    return T.Compose(geo + [T.ToTensor(), T.Normalize(mean, std)])


class ImageDataset(Dataset):
    """pre: optional PIL->PIL function applied before the transform (robustness degradations / augmentation).
    If pre.needs_path is True it is called as pre(img, path) (deterministic per-file augmentation)."""
    def __init__(self, df, data_dir, transform, pre=None):
        self.paths = [str(Path(data_dir) / p) for p in df.path]
        self.labels = df.label.tolist(); self.transform, self.pre = transform, pre

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.pre is not None:
            img = self.pre(img, self.paths[i]) if getattr(self.pre, "needs_path", False) else self.pre(img)
        return self.transform(img), self.labels[i]
