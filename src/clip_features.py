"""Frozen CLIP ViT-L/14 image features, cached on disk (Ojha et al. 2023: a linear probe on frozen CLIP
features generalises across generators better than a network fine-tuned on one generator)."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from .data import ImageDataset, get_transform


class CLIPExtractor:
    def __init__(self, model_id="openai/clip-vit-large-patch14", device="cuda"):
        from transformers import CLIPModel
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = CLIPModel.from_pretrained(model_id, torch_dtype=self.dtype).to(device).eval()

    @torch.inference_mode()
    def encode(self, x):
        """x: normalised (B, 3, 224, 224) tensor -> (B, 768) float32 CPU tensor."""
        f = self.model.get_image_features(pixel_values=x.to(self.device, self.dtype))
        return getattr(f, "pooler_output", f).float().cpu()    # newer transformers may wrap the tensor

    def __call__(self, loader):
        return torch.cat([self.encode(x) for x, _ in tqdm(loader, desc="CLIP features", leave=False)]).numpy()


def cached_features(df, data_dir, extractor, cache_file, pre=None, crop=224, batch_size=64, workers=4):
    """Features for df.path (rows in df order). Anything already in cache_file is not recomputed, so
    the expensive pass (~minutes for 10k images) happens once. `pre` = optional degradation (robustness grid);
    use a different cache_file per degradation."""
    cache_file = Path(cache_file); cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False); cache = dict(zip(z["paths"].tolist(), z["feats"]))
    todo = df[~df.path.isin(cache)].drop_duplicates("path")
    if len(todo):
        ds = ImageDataset(todo, data_dir, get_transform(False, crop, "clip"), pre)
        loader = DataLoader(ds, batch_size=batch_size, num_workers=workers, persistent_workers=workers > 0)
        for p, f in zip(todo.path, extractor(loader)):
            cache[p] = f.astype(np.float16)
        np.savez(cache_file, paths=np.array(list(cache)), feats=np.stack(list(cache.values())))
    return np.stack([cache[p] for p in df.path]).astype(np.float32)
