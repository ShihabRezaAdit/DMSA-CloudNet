"""
predict.py — Run inference on a single image or a folder of images.

Usage:
    # Single image
    python predict.py --input sky.jpg --dataset swimseg

    # Folder of images
    python predict.py --input ./my_images/ --dataset swinseg --output ./my_preds/
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PILImage
from torchvision import transforms

from config import Config
from models import get_model

cfg = Config()

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def load_model(dataset_name: str, model_name: str = "dmsa_cloudnet",
               device: torch.device = None) -> torch.nn.Module:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = Path(cfg.SAVED_MODELS_DIR) / dataset_name / f"{model_name}_best.pth"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {ckpt}. "
            f"Run `python train.py --dataset {dataset_name}` first."
        )

    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    model = get_model(model_name)
    model.load_state_dict(state["model_state"])
    model = model.to(device).eval()
    return model


def predict_image(model: torch.nn.Module, img_path: str,
                  img_size: int = 304,
                  device: torch.device = None) -> np.ndarray:
    """
    Run inference on a single image.

    Returns:
        Binary mask as uint8 numpy array (H, W) with values 0 or 255.
    """
    if device is None:
        device = next(model.parameters()).device

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    img   = PILImage.open(img_path).convert("RGB")
    orig_size = img.size  # (W, H)
    img_t = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img_t).squeeze().cpu().numpy()

    mask  = (pred >= 0.5).astype(np.uint8) * 255
    # Resize back to original resolution
    mask_img = PILImage.fromarray(mask).resize(orig_size,
                                               PILImage.NEAREST)
    return np.array(mask_img, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description="DMSA-CloudNet inference")
    parser.add_argument("--input",   required=True,
                        help="Path to image file or directory")
    parser.add_argument("--dataset", required=True,
                        choices=["swimseg", "swinseg", "swinyseg"],
                        help="Dataset the model was trained on")
    parser.add_argument("--model",   default="dmsa_cloudnet")
    parser.add_argument("--output",  default="./predictions",
                        help="Output directory for predicted masks")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device  : {device}")
    model = load_model(args.dataset, args.model, device)
    print(f"  Model   : {args.model} loaded from {args.dataset} checkpoint")

    input_path  = Path(args.input)
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    if input_path.is_file():
        img_paths = [input_path]
    else:
        img_paths = [p for p in sorted(input_path.iterdir())
                     if p.suffix.lower() in IMG_EXTENSIONS]

    print(f"  Images  : {len(img_paths)}")
    for img_path in img_paths:
        mask = predict_image(model, str(img_path), cfg.IMG_SIZE, device)
        out  = output_path / f"{img_path.stem}_pred.png"
        PILImage.fromarray(mask).save(str(out))
        print(f"  Saved   : {out}")

    print(f"\n  Predictions saved to: {output_path}")


if __name__ == "__main__":
    main()
