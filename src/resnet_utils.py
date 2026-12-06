import torch
from torch.utils.data import DataLoader
from .data import ImageDataset, get_transform


def make_loader(df, d, train, crop, bs, workers, pre=None):
    ds = ImageDataset(df, d, get_transform(train, crop, "imagenet"), pre)
    return DataLoader(ds, batch_size=bs, shuffle=train, num_workers=workers, drop_last=train,
                      persistent_workers=workers > 0, pin_memory=torch.cuda.is_available())


@torch.inference_mode()
def predict(model, loader, device):
    model.eval(); out = []
    for x, _ in loader:
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(torch.sigmoid(model(x.to(device)).float().squeeze(1)).cpu())
    return torch.cat(out).numpy()
