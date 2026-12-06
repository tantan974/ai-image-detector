"""One interface over both detectors: score a DataFrame of dataset images, or a single uploaded image."""
import joblib
import numpy as np
import torch
from .config import ROOT
from .data import ImageDataset, center_crop_resize, get_transform


class Detector:
    def __init__(self, kind, tag, cfg, device="cpu"):
        self.kind, self.tag, self.cfg, self.device = kind, tag, cfg, device
        if kind == "resnet":
            from .models import build_resnet50
            self.model = build_resnet50(False).to(device).eval()
            self.model.load_state_dict(torch.load(ROOT / "checkpoints" / f"resnet50_{tag}.pt", map_location=device)["model"])
            self.tf = get_transform(False, cfg["data"]["crop"], "imagenet")
        else:
            from .clip_features import CLIPExtractor
            self.ext = CLIPExtractor(cfg["clip"]["model_id"], device)
            self.probe = joblib.load(ROOT / "checkpoints" / f"clip_lr_{tag}.joblib")
            self.tf = get_transform(False, 224, "clip")

    @torch.inference_mode()
    def score_image(self, img):
        """PIL image (any size) -> raw P(fake). Same preprocessing as the dataset: centre-square crop, resize to 512."""
        x = self.tf(center_crop_resize(img, 512))[None]
        if self.kind == "resnet":
            return float(torch.sigmoid(self.model(x.to(self.device)).float()).item())
        return float(self.probe.predict_proba(self.ext.encode(x).numpy())[0, 1])

    def score_df(self, df, d, workers=0):
        """Raw P(fake) for every row of a sample table (clean images)."""
        if self.kind == "resnet":
            from .resnet_utils import make_loader, predict
            return predict(self.model, make_loader(df, d, False, self.cfg["data"]["crop"], self.cfg["resnet"]["batch_size"], workers), self.device)
        from .clip_features import cached_features
        X = cached_features(df, d, self.ext, d / "features" / "clip_clean.npz", crop=224,
                            batch_size=self.cfg["clip"]["batch_size"], workers=workers)
        return self.probe.predict_proba(X)[:, 1]
