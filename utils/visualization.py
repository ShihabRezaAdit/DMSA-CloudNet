import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd


def plot_training_curves(history: dict, model_name: str,
                         dataset_name: str, save_path: str) -> None:
    """Plot train/val loss and validation F1/Dice curves."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    ep = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor="white")

    ax1.plot(ep, history["train_loss"], label="Train", lw=2)
    ax1.plot(ep, history["val_loss"],   label="Val",   lw=2, ls="--")
    ax1.set_title("Loss"); ax1.legend(); ax1.grid(alpha=0.3)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")

    if "val_f1" in history:
        ax2.plot(ep, history["val_f1"],   label="F1",   lw=2, color="green")
    if "val_dice" in history:
        ax2.plot(ep, history["val_dice"], label="Dice", lw=2, color="orange", ls="--")
    ax2.set_title("Validation Metrics")
    ax2.legend(); ax2.grid(alpha=0.3)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Score")

    plt.suptitle(f"{model_name} — {dataset_name}", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_model_comparison_chart(metrics_df: pd.DataFrame,
                                dataset_name: str, save_path: str) -> None:
    """Grouped bar chart comparing F1 and Dice across models."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df = metrics_df.dropna(subset=["F1_Score"])
    x, w = np.arange(len(df)), 0.35

    fig, ax = plt.subplots(figsize=(13, 5), facecolor="white")
    b1 = ax.bar(x - w / 2, df["F1_Score"],   w, label="F1",   color="#4C72B0", alpha=0.88)
    b2 = ax.bar(x + w / 2, df["Dice_Score"], w, label="Dice", color="#55A868", alpha=0.88)

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in df["Model"]], fontsize=9)
    ax.set_ylim(0.75, 1.02)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title(f"F1 & Dice — {dataset_name.upper()}", fontsize=13, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.003,
                f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=7.5, rotation=70)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_comparison_grid(original_img: np.ndarray, ground_truth: np.ndarray,
                         predictions_dict: "OrderedDict[str, np.ndarray]",
                         save_path: str) -> None:
    """
    One-row comparison grid: Original | pred_1 | ... | pred_N | Ground Truth.

    Args:
        original_img:     (H, W, 3) float32 in [0, 1]
        ground_truth:     (H, W)    float32 in {0, 1}
        predictions_dict: model_name → (H, W) float32 prediction mask
        save_path:        output PNG path
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    n_cols = 2 + len(predictions_dict)
    fig, axes = plt.subplots(1, n_cols, figsize=(3 * n_cols, 3.5), facecolor="white")
    axes = list(axes)

    axes[0].imshow(original_img); axes[0].axis("off")
    axes[0].set_title("Image", fontsize=10, fontweight="bold", pad=4)

    for col_i, (mn, pred) in enumerate(predictions_dict.items(), start=1):
        axes[col_i].imshow((pred > 0.5).astype(np.float32), cmap="gray", vmin=0, vmax=1)
        axes[col_i].axis("off")
        axes[col_i].set_title(mn.replace("_", "\n"), fontsize=9, fontweight="bold", pad=4)

    axes[-1].imshow(ground_truth.astype(np.float32), cmap="gray", vmin=0, vmax=1)
    axes[-1].axis("off")
    axes[-1].set_title("GT", fontsize=10, fontweight="bold", pad=4)

    plt.subplots_adjust(wspace=0.02, hspace=0.02,
                        left=0.01, right=0.99, top=0.88, bottom=0.01)
    plt.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_multi_row_comparison(test_samples: list,
                               predictions_dict: "OrderedDict[str, list]",
                               save_path: str, n_rows: int = 4) -> None:
    """
    Publication-ready multi-row figure.

    Args:
        test_samples:     list of (orig_HW3, gt_HW) numpy tuples
        predictions_dict: model_name → [mask_row0, mask_row1, ...]
        save_path:        output PNG path
        n_rows:           number of image rows to include
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    n_cols = 2 + len(predictions_dict)

    fig = plt.figure(figsize=(3 * n_cols, 3 * n_rows), facecolor="white")
    gs  = gridspec.GridSpec(n_rows, n_cols,
                            hspace=0.02, wspace=0.02,
                            left=0.01, right=0.99, top=0.99, bottom=0.06)

    col_labels = (["Image"] +
                  [mn.replace("_", "\n") for mn in predictions_dict.keys()] +
                  ["GT"])

    for row_i in range(n_rows):
        orig_np, gt_np = test_samples[row_i]
        fig.add_subplot(gs[row_i, 0]).imshow(orig_np)
        fig.axes[-1].axis("off")

        for col_i, (_, mask_list) in enumerate(predictions_dict.items(), start=1):
            ax = fig.add_subplot(gs[row_i, col_i])
            ax.imshow((mask_list[row_i] > 0.5).astype(np.float32),
                      cmap="gray", vmin=0, vmax=1)
            ax.axis("off")

        ax = fig.add_subplot(gs[row_i, n_cols - 1])
        ax.imshow(gt_np.astype(np.float32), cmap="gray", vmin=0, vmax=1)
        ax.axis("off")

    for col_i, label in enumerate(col_labels):
        fig.text((col_i + 0.5) / n_cols, 0.02, label,
                 ha="center", va="bottom",
                 fontsize=11, fontweight="bold", color="black")

    plt.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
