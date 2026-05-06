"""
evaluate.py — Evaluate DMSA-CloudNet on held-out test sets.

Usage:
    python evaluate.py --dataset swimseg
    python evaluate.py --dataset all
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image as PILImage
from torchvision import transforms
from tqdm import tqdm

from config import Config
from models import get_model
from utils.metrics import accumulate_metrics, _metrics_from_counts, params_kb
from utils.visualization import plot_model_comparison_chart

cfg = Config()


class TestDataset(torch.utils.data.Dataset):
    """20% held-out test split — deterministic, matches the split used in training."""

    def __init__(self, dataset_name: str):
        ds_cfg  = cfg.DATASETS[dataset_name]
        img_dir = Path(ds_cfg["img_dir"])
        gt_dir  = Path(ds_cfg["gt_dir"])
        img_ext = ds_cfg["img_ext"]
        gt_suf  = ds_cfg["gt_suffix"]

        stems   = sorted(p.stem for p in img_dir.iterdir()
                         if p.suffix.lower() == img_ext.lower())
        n       = len(stems)
        n_train = int(cfg.TRAIN_SPLIT * n)
        g       = torch.Generator().manual_seed(cfg.RANDOM_SEED)
        idx_all = torch.randperm(n, generator=g).tolist()

        self.stems   = [stems[i] for i in idx_all[n_train:]]
        self.img_dir = img_dir
        self.gt_dir  = gt_dir
        self.gt_suf  = gt_suf
        size         = cfg.IMG_SIZE

        self.img_tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        self.gt_tf = transforms.Compose([
            transforms.Resize((size, size),
                              interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])
        self.raw_resize = transforms.Resize((size, size))

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem     = self.stems[idx]
        img_path = next(self.img_dir.glob(f"{stem}.*"))
        gt_path  = self.gt_dir / (stem + self.gt_suf)

        img = PILImage.open(img_path).convert("RGB")
        gt  = PILImage.open(gt_path).convert("L")

        img_t = self.img_tf(img)
        gt_t  = (self.gt_tf(gt) > 0.5).float()
        img_raw = np.array(self.raw_resize(img), dtype=np.uint8)
        gt_raw  = np.array(self.raw_resize(gt),  dtype=np.uint8)
        return img_t, gt_t, img_raw, gt_raw


def evaluate(dataset_name: str, model_name: str = "dmsa_cloudnet") -> dict | None:
    ckpt = Path(cfg.SAVED_MODELS_DIR) / dataset_name / f"{model_name}_best.pth"
    if not ckpt.exists():
        print(f"  [SKIP] No checkpoint: {ckpt}")
        return None

    out_dir      = Path(cfg.RESULTS_DIR) / dataset_name / model_name
    metrics_json = out_dir / "metrics.json"

    # Return cached results if already evaluated
    if metrics_json.exists():
        saved = json.loads(metrics_json.read_text())
        print(f"  {model_name:<20} f1={saved['f1']:.4f}  "
              f"dice={saved['dice']:.4f}  [cached]")
        return saved

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state  = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    model  = get_model(model_name)
    model.load_state_dict(state["model_state"])
    model  = model.to(device).eval()
    kb     = params_kb(model)

    test_ds = TestDataset(dataset_name)
    loader  = torch.utils.data.DataLoader(
        test_ds, batch_size=cfg.DATASETS[dataset_name]["batch_size"],
        shuffle=False, num_workers=0,
    )

    criterion  = nn.BCELoss()
    total_loss = 0.0
    tp = fp = fn = tn = 0.0

    masks_dir = out_dir / "predictions"
    masks_dir.mkdir(parents=True, exist_ok=True)
    sample_idx = 0

    with torch.no_grad():
        for img_t, gt_t, _, _ in tqdm(loader, desc=f"  {model_name}", ncols=90):
            img_t = img_t.to(device)
            gt_t  = gt_t.to(device)
            preds = model(img_t)
            total_loss += criterion(preds.float(), gt_t.float()).item()

            preds_cpu = preds.float().cpu().numpy()[:, 0, :, :]
            gt_cpu    = gt_t.cpu().numpy()[:, 0, :, :]
            b_tp, b_fp, b_fn, b_tn = accumulate_metrics(gt_cpu, preds_cpu)
            tp += b_tp; fp += b_fp; fn += b_fn; tn += b_tn

            for j in range(len(preds_cpu)):
                mask = (preds_cpu[j] >= 0.5).astype(np.uint8) * 255
                PILImage.fromarray(mask).save(
                    masks_dir / f"img_{sample_idx:04d}_pred.png")
                sample_idx += 1

    avg_loss = total_loss / len(loader)
    metrics  = _metrics_from_counts(tp, fp, fn, tn)

    result = {"model": model_name, "dataset": dataset_name,
               "avg_test_loss": avg_loss, "params_kb": kb, **metrics}
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(result, indent=2))
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result.keys()))
        w.writeheader(); w.writerow(result)

    print(f"  {model_name:<20} "
          f"loss={avg_loss:.4f}  f1={metrics['f1']:.4f}  "
          f"dice={metrics['dice']:.4f}  prec={metrics['precision']:.4f}  "
          f"rec={metrics['recall']:.4f}  err={metrics['error_rate']:.4f}  "
          f"params={kb} KB")
    return result


def print_summary():
    rows = []
    for ds in ["swimseg", "swinseg", "swinyseg"]:
        for mn in cfg.MODEL_NAMES:
            p = Path(cfg.RESULTS_DIR) / ds / mn / "metrics.json"
            if p.exists():
                m = json.loads(p.read_text())
                rows.append({
                    "Dataset":    ds.upper(),
                    "Model":      mn,
                    "F1":         round(m["f1"],        4),
                    "Dice":       round(m["dice"],       4),
                    "Precision":  round(m["precision"],  4),
                    "Recall":     round(m["recall"],     4),
                    "Error_Rate": round(m["error_rate"], 4),
                    "Params_KB":  m.get("params_kb", 0),
                })
    if not rows:
        print("  No results found. Run evaluate.py first.")
        return

    df  = pd.DataFrame(rows)
    out = Path(cfg.RESULTS_DIR) / "all_datasets_summary.csv"
    df.to_csv(out, index=False)

    print("\n" + "="*80)
    print("  EVALUATION SUMMARY")
    print("="*80)
    for ds in ["swimseg", "swinseg", "swinyseg"]:
        sub = df[df["Dataset"] == ds.upper()].sort_values("F1", ascending=False)
        if not sub.empty:
            print(f"\n  ── {ds.upper()} ──")
            print(sub.to_string(index=False))
    print(f"\n  Full CSV → {out}")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description="Evaluate DMSA-CloudNet")
    parser.add_argument("--dataset",
                        choices=["swimseg", "swinseg", "swinyseg", "all"],
                        default="all")
    parser.add_argument("--model", default="dmsa_cloudnet")
    args = parser.parse_args()

    datasets = (["swimseg", "swinseg", "swinyseg"]
                if args.dataset == "all" else [args.dataset])

    for ds in datasets:
        print(f"\n  ── {ds.upper()} ──")
        evaluate(ds, args.model)

    print_summary()


if __name__ == "__main__":
    main()
