from pathlib import Path

ROOT = Path(__file__).parent.resolve()


class Config:
    # ── Paths (all relative to repo root) ────────────────────────────────────
    DATA_ROOT        = ROOT / "data"
    SAVED_MODELS_DIR = ROOT / "checkpoints"
    RESULTS_DIR      = ROOT / "results"
    LOGS_DIR         = ROOT / "logs"

    # ── Image ─────────────────────────────────────────────────────────────────
    IMG_SIZE     = 304
    TRAIN_SPLIT  = 0.8

    # ── Training ──────────────────────────────────────────────────────────────
    EPOCHS         = 50
    PATIENCE       = 10
    LR             = 1e-3
    LR_DECAY_GAMMA = 0.95
    RANDOM_SEED    = 42
    ALPHA_HDBL     = 0.5   # Dice weight in HybridDiceBCELoss
    NUM_WORKERS    = 2
    PIN_MEMORY     = True

    # ── Dataset registry ──────────────────────────────────────────────────────
    DATASETS = {
        "swimseg": {
            "img_dir":      str(DATA_ROOT / "swimseg" / "images"),
            "gt_dir":       str(DATA_ROOT / "swimseg" / "GTmaps"),
            "img_ext":      ".png",
            "gt_suffix":    "_GT.png",
            "gt_threshold": False,
            "batch_size":   8,
        },
        "swinseg": {
            "img_dir":      str(DATA_ROOT / "swinseg" / "images"),
            "gt_dir":       str(DATA_ROOT / "swinseg" / "GTmaps"),
            "img_ext":      ".jpg",
            "gt_suffix":    "_GT.jpg",
            "gt_threshold": True,
            "batch_size":   8,
        },
        "swinyseg": {
            "img_dir":      str(DATA_ROOT / "swinyseg" / "images"),
            "gt_dir":       str(DATA_ROOT / "swinyseg" / "GTmaps"),
            "img_ext":      ".jpg",
            "gt_suffix":    ".png",
            "gt_threshold": False,
            "batch_size":   8,
        },
    }

    # ── Models ────────────────────────────────────────────────────────────────
    MODEL_NAMES = ["dmsa_cloudnet"]
