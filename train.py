"""
train.py — Train DMSA-CloudNet on a cloud segmentation dataset.

Usage:
    python train.py --dataset swimseg
    python train.py --dataset swinseg --epochs 30
    python train.py --dataset swinyseg --force
"""

import argparse
import copy
import csv
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from config import Config
from models import get_model
from utils.data_loader import load_dataset, get_dataloader
from utils.losses import HybridDiceBCELoss
from utils.metrics import accumulate_metrics, _metrics_from_counts, params_kb
from utils.visualization import plot_training_curves

cfg = Config()


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total = 0.0
    for imgs, masks in tqdm(loader, desc="  Train", leave=False, ncols=90):
        imgs  = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad()
        loss = criterion(model(imgs), masks)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    total = 0.0
    tp = fp = fn = tn = 0.0
    with torch.no_grad():
        for imgs, masks in tqdm(loader, desc="  Val  ", leave=False, ncols=90):
            imgs  = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            preds = model(imgs)
            total += criterion(preds.float(), masks.float()).item()
            b_tp, b_fp, b_fn, b_tn = accumulate_metrics(
                masks.cpu().numpy().squeeze(1),
                preds.float().cpu().numpy().squeeze(1),
            )
            tp += b_tp; fp += b_fp; fn += b_fn; tn += b_tn
    return total / len(loader), _metrics_from_counts(tp, fp, fn, tn)


def train(dataset_name: str, model_name: str = "dmsa_cloudnet",
          epochs: int = None, force: bool = False) -> dict:

    epochs = epochs or cfg.EPOCHS
    ds_cfg = cfg.DATASETS[dataset_name]
    batch  = ds_cfg["batch_size"]

    ckpt_best  = Path(cfg.SAVED_MODELS_DIR) / dataset_name / f"{model_name}_best.pth"
    ckpt_final = Path(cfg.SAVED_MODELS_DIR) / dataset_name / f"{model_name}_final.pth"
    log_csv    = Path(cfg.LOGS_DIR) / f"{model_name}_{dataset_name}_history.csv"
    curve_png  = Path(cfg.RESULTS_DIR) / dataset_name / f"{model_name}_training_curve.png"

    ckpt_best.parent.mkdir(parents=True, exist_ok=True)
    curve_png.parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.LOGS_DIR).mkdir(parents=True, exist_ok=True)

    # Skip if already trained and not forced
    if not force and ckpt_final.exists():
        ck = torch.load(ckpt_final, map_location="cpu", weights_only=False)
        hist = ck.get("history", {})
        best_f1 = max(hist.get("val_f1", [0.0]))
        print(f"  SKIP {model_name}/{dataset_name} — already trained. "
              f"best_f1={best_f1:.4f}  (use --force to retrain)")
        return {"model": model_name, "dataset": dataset_name,
                "best_f1": round(best_f1, 4),
                "best_dice": round(max(hist.get("val_dice", [0.0])), 4),
                "params_kb": round(ck.get("params_kb", 0.0), 2)}

    print(f"\n{'='*65}")
    print(f"  TRAINING: {model_name.upper()}  on  {dataset_name.upper()}")
    print(f"{'='*65}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {device}")

    # Data
    train_full, _ = load_dataset(dataset_name, cfg, cfg.IMG_SIZE,
                                 cfg.TRAIN_SPLIT, cfg.RANDOM_SEED)
    n_tr  = int(len(train_full) * 0.80)
    n_vl  = len(train_full) - n_tr
    train_ds, val_ds = torch.utils.data.random_split(
        train_full, [n_tr, n_vl],
        generator=torch.Generator().manual_seed(cfg.RANDOM_SEED),
    )
    train_loader = get_dataloader(train_ds, batch, shuffle=True,
                                  num_workers=0, drop_last=True)
    val_loader   = get_dataloader(val_ds,   batch, shuffle=False, num_workers=0)

    # Model
    model = get_model(model_name).to(device)
    kb    = params_kb(model)
    print(f"  Params : {sum(p.numel() for p in model.parameters()):,}  ({kb:.2f} KB)")
    print(f"  Train/Val samples : {len(train_ds)} / {len(val_ds)}")

    criterion = HybridDiceBCELoss(alpha=cfg.ALPHA_HDBL)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LR)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg.LR_DECAY_GAMMA)

    best_val_loss = float("inf")
    best_state    = copy.deepcopy(model.state_dict())
    no_improve    = 0
    history = {k: [] for k in ["train_loss", "val_loss", "val_f1",
                                "val_dice", "val_precision",
                                "val_recall", "val_error_rate", "lr"]}

    for epoch in range(epochs):
        tl      = train_one_epoch(model, train_loader, optimizer, criterion, device)
        vl, vm  = validate(model, val_loader, criterion, device)
        scheduler.step()
        lr = scheduler.get_last_lr()[0]

        for k, v in [("train_loss", tl), ("val_loss", vl),
                     ("val_f1", vm["f1"]), ("val_dice", vm["dice"]),
                     ("val_precision", vm["precision"]),
                     ("val_recall", vm["recall"]),
                     ("val_error_rate", vm["error_rate"]),
                     ("lr", lr)]:
            history[k].append(v)

        pd.DataFrame({"epoch": list(range(1, len(history["train_loss"]) + 1)),
                      **history}).to_csv(str(log_csv), index=False)

        improved = vl < best_val_loss
        tag      = " *BEST*" if improved else f"  patience {no_improve}/{cfg.PATIENCE}"
        print(f"  Ep {epoch+1:03d}/{epochs} | "
              f"tr={tl:.4f} | vl={vl:.4f} | "
              f"f1={vm['f1']:.4f} | dice={vm['dice']:.4f} | "
              f"lr={lr:.6f} |{tag}")

        if improved:
            best_val_loss = vl
            best_state    = copy.deepcopy(model.state_dict())
            no_improve    = 0
            torch.save({"epoch": epoch, "model_state": best_state,
                        "optimizer_state": optimizer.state_dict(),
                        "val_loss": best_val_loss,
                        "history": history, "params_kb": kb},
                       str(ckpt_best))
        else:
            no_improve += 1

        if no_improve >= cfg.PATIENCE:
            print(f"  Early stopping at epoch {epoch + 1}.")
            break

    torch.save({"epoch": epoch, "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss": vl, "history": history, "params_kb": kb},
               str(ckpt_final))

    model.load_state_dict(best_state)
    plot_training_curves(history, model_name, dataset_name, str(curve_png))

    best_f1 = max(history["val_f1"])
    print(f"\n  Done — best_f1={best_f1:.4f} | best_val_loss={best_val_loss:.6f}")
    return {"model": model_name, "dataset": dataset_name,
            "best_f1": round(best_f1, 4),
            "best_dice": round(max(history["val_dice"]), 4),
            "params_kb": round(kb, 2)}


def main():
    parser = argparse.ArgumentParser(description="Train DMSA-CloudNet")
    parser.add_argument("--dataset",
                        choices=["swimseg", "swinseg", "swinyseg", "all"],
                        default="all")
    parser.add_argument("--model", default="dmsa_cloudnet")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epoch count from config")
    parser.add_argument("--force", action="store_true",
                        help="Re-train even if checkpoint exists")
    args = parser.parse_args()

    datasets = (["swimseg", "swinseg", "swinyseg"]
                if args.dataset == "all" else [args.dataset])

    results = []
    for ds in datasets:
        r = train(ds, args.model, epochs=args.epochs, force=args.force)
        results.append(r)

    print("\n" + "="*65)
    print("  TRAINING SUMMARY")
    print("="*65)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
