"""Fine-tune ResNet-50 on real vs SD1.5 and evaluate in-distribution + unseen generators.
  python scripts/train_resnet.py --tag baseline
  smoke: python scripts/train_resnet.py --data data/toy --crop 64 --epochs 1 --device cpu --workers 0 --tag smoke --no-pretrained
Add --augment (and --tag aug) for the robustness-trained model.
Writes checkpoints/resnet50_<tag>.pt (gitignored) and results/resnet50_<tag>.{json,csv}."""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.config import load_config, ROOT
from src.data import ImageDataset, build_samples, eval_sets, find_data_dir, get_transform
from src.evaluation import binary_metrics, evaluate_sets
from src.models import build_resnet50
from src.resnet_utils import make_loader, predict
from src.degrade import RandomDegrade


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--tag", default="baseline"); ap.add_argument("--epochs", type=int)
    ap.add_argument("--crop", type=int); ap.add_argument("--workers", type=int); ap.add_argument("--device")
    ap.add_argument("--no-pretrained", action="store_true"); ap.add_argument("--augment", action="store_true", help="train with random blur/JPEG/rescale"); ap.add_argument("--limit", type=int, help="max images per split (smoke)")
    a = ap.parse_args()
    cfg = load_config(); rc = cfg["resnet"]
    epochs = a.epochs or rc["epochs"]; crop = a.crop or cfg["data"]["crop"]
    workers = rc["num_workers"] if a.workers is None else a.workers
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])

    d = find_data_dir(a.data or cfg["data"]["dir"])
    s = build_samples(d, cfg["data"]["splits"], cfg["seed"])
    if a.limit:
        s = s.groupby(["split", "source"], group_keys=False).head(a.limit)
    train_df, val_df = s[s.split == "train"], s[s.split == "val"]
    pre = RandomDegrade(cfg["augment"]) if a.augment else None
    tl = make_loader(train_df, d, True, crop, rc["batch_size"], workers, pre)
    vl = make_loader(val_df, d, False, crop, rc["batch_size"], workers)
    print(f"data: {d.name}  train {len(train_df)}  val {len(val_df)}  device {device}")

    model = build_resnet50(not a.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=rc["lr"], weight_decay=rc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tl))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    loss_fn = nn.BCEWithLogitsLoss()
    ckpt = ROOT / "checkpoints" / f"resnet50_{a.tag}.pt"; ckpt.parent.mkdir(exist_ok=True)
    best_auc, history = -1, []
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0
        for x, y in tl:
            x, y = x.to(device), y.float().to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(x).squeeze(1), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y)
        vm = binary_metrics(val_df.label.values, predict(model, vl, device))
        history.append(dict(epoch=ep + 1, train_loss=tot / (len(tl) * tl.batch_size), val_acc=vm["acc"], val_auc=vm["auc"], sec=time.time() - t0))
        print(history[-1])
        if vm["auc"] > best_auc:                           # model selection on VALIDATION only, never on test/unseen
            best_auc = vm["auc"]; torch.save({"model": model.state_dict(), "epoch": ep + 1}, ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    def score(df):
        return predict(model, make_loader(df, d, False, crop, rc["batch_size"], workers), device)
    table = evaluate_sets(score, eval_sets(s, cfg["seed"]))
    print(table.round(4).to_string(index=False))
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    table.to_csv(out / f"resnet50_{a.tag}.csv", index=False)
    json.dump({"tag": a.tag, "augment": a.augment, "epochs": epochs, "crop": crop, "data_dir": d.name, "history": history,
               "best_val_auc": best_auc, "metrics": table.round(4).to_dict("records")},
              open(out / f"resnet50_{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":        # guard needed: DataLoader workers re-import this file on Windows
    main()
