import numpy as np


def compute_all_metrics(targets_np: np.ndarray, preds_np: np.ndarray,
                        threshold: float = 0.5) -> dict:
    """
    Compute segmentation metrics from numpy arrays.

    Args:
        targets_np: Ground truth (N, H, W) float32 with values {0, 1}
        preds_np:   Predictions (N, H, W) float32 with values in [0, 1]
        threshold:  Binarization threshold

    Returns:
        dict with keys: precision, recall, f1, dice, error_rate
    """
    p  = preds_np.flatten()
    t  = targets_np.flatten()
    pb = (p >= threshold).astype(np.float32)

    tp = float(((pb == 1) & (t == 1)).sum())
    fp = float(((pb == 1) & (t == 0)).sum())
    fn = float(((pb == 0) & (t == 1)).sum())
    tn = float(((pb == 0) & (t == 0)).sum())
    return _metrics_from_counts(tp, fp, fn, tn)


def accumulate_metrics(targets_np: np.ndarray, preds_np: np.ndarray,
                       threshold: float = 0.5):
    """Return (tp, fp, fn, tn) counts for one batch."""
    p  = (preds_np.flatten()  >= threshold).astype(np.float32)
    t  = targets_np.flatten().astype(np.float32)
    tp = float(((p == 1) & (t == 1)).sum())
    fp = float(((p == 1) & (t == 0)).sum())
    fn = float(((p == 0) & (t == 1)).sum())
    tn = float(((p == 0) & (t == 0)).sum())
    return tp, fp, fn, tn


def _metrics_from_counts(tp: float, fp: float, fn: float, tn: float) -> dict:
    eps        = 1e-7
    precision  = tp / (tp + fp + eps)
    recall     = tp / (tp + fn + eps)
    f1         = 2.0 * precision * recall / (precision + recall + eps)
    dice       = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    total      = tp + fp + fn + tn
    error_rate = (fp + fn) / (total + eps)
    return {
        "precision":  float(precision),
        "recall":     float(recall),
        "f1":         float(f1),
        "dice":       float(dice),
        "error_rate": float(error_rate),
    }


def params_kb(model) -> float:
    """Return model parameter footprint in KB (float32 = 4 bytes per parameter)."""
    total = sum(p.numel() for p in model.parameters())
    return round(total * 4 / 1024, 2)
