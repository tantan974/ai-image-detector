"""Image degradations: a fixed grid for testing robustness, and a random version for augmented training.
All are PIL -> PIL and module-level / functools.partial so DataLoader workers can pickle them on Windows."""
import random
import zlib
from functools import partial
from io import BytesIO
from PIL import Image, ImageFilter


def identity(img):
    return img


def jpeg(img, q):
    buf = BytesIO(); img.convert("RGB").save(buf, "JPEG", quality=int(q)); buf.seek(0)
    return Image.open(buf).convert("RGB")


def blur(img, radius):
    return img.filter(ImageFilter.GaussianBlur(radius)) if radius > 0 else img


def rescale(img, f, resample=Image.BICUBIC):
    return img.resize((max(int(round(img.width * f)), 8), max(int(round(img.height * f)), 8)), resample)


def crop_zoom(img, frac):
    """Centre crop then resize back to the original size (a typical 'zoom' on social media)."""
    w, h = img.size; cw, ch = int(w * frac), int(h * frac)
    l, t = (w - cw) // 2, (h - ch) // 2
    return img.crop((l, t, l + cw, t + ch)).resize((w, h), Image.BICUBIC)


def build_grid(dc):
    """name -> function, in display order. 'none' is the clean baseline."""
    g = {"none": identity}
    for q in dc["jpeg"]:
        g[f"jpeg{q}"] = partial(jpeg, q=q)
    g[f"down{dc['down_scale']}x"] = partial(rescale, f=dc["down_scale"], resample=Image.BICUBIC)
    g["blur"] = partial(blur, radius=dc["blur_radius"])
    g["crop"] = partial(crop_zoom, frac=dc["crop_frac"])
    g["screenshot"] = partial(rescale, f=dc["screenshot_scale"], resample=Image.BILINEAR)
    return g


class RandomDegrade:
    """Training augmentation: independently, with probability p each, rescale / blur / JPEG with random strength.
    from_path=True makes the draw a deterministic function of the file path (used for the cached CLIP features,
    so reruns give identical features); otherwise it uses the DataLoader worker's seeded `random`."""
    def __init__(self, ac, from_path=False, seed=0):
        self.ac, self.from_path, self.seed = ac, from_path, seed
        self.needs_path = from_path

    def __call__(self, img, path=None):
        rng = random.Random(zlib.crc32(str(path).encode()) + self.seed) if self.from_path else random
        ac = self.ac
        if rng.random() < ac["p"]:
            img = rescale(img, rng.uniform(*ac["scale"]), rng.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS]))
        if rng.random() < ac["p"]:
            img = blur(img, rng.uniform(*ac["blur_radius"]))
        if rng.random() < ac["p"]:
            img = jpeg(img, rng.randint(*ac["jpeg_q"]))
        return img
