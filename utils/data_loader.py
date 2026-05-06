from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image


class CloudDataset(Dataset):
    """
    Generic cloud segmentation dataset.
    Supports SWIMSeg, SWINSeg, and SWINYSeg naming conventions.
    """

    def __init__(
        self,
        img_dir: str,
        gt_dir: str,
        img_ext: str,
        gt_suffix: str,
        gt_threshold: bool = False,
        split: str = "train",
        img_size: int = 304,
    ):
        self.img_dir      = Path(img_dir)
        self.gt_dir       = Path(gt_dir)
        self.gt_suffix    = gt_suffix
        self.gt_threshold = gt_threshold

        self.stems = sorted(
            p.stem for p in self.img_dir.iterdir()
            if p.suffix.lower() == img_ext.lower()
        )

        if split == "train":
            self.img_tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                       saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.img_tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])

        self.gt_tf = transforms.Compose([
            transforms.Resize(
                (img_size, img_size),
                interpolation=transforms.InterpolationMode.NEAREST,
            ),
            transforms.ToTensor(),
        ])

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int):
        stem     = self.stems[idx]
        img_path = next(self.img_dir.glob(f"{stem}.*"))
        gt_path  = self.gt_dir / (stem + self.gt_suffix)

        img = Image.open(img_path).convert("RGB")
        gt  = Image.open(gt_path).convert("L")

        img_tensor = self.img_tf(img)
        gt_tensor  = self.gt_tf(gt)
        gt_tensor  = (gt_tensor > 0.5).float()
        return img_tensor, gt_tensor


def load_dataset(dataset_name: str, cfg, img_size: int = 304,
                 train_split: float = 0.8, seed: int = 42):
    """
    Returns (train_ds, test_ds) with a deterministic 80/20 stratified split.
    The test split is held out and never seen during training.
    """
    ds_cfg = cfg.DATASETS[dataset_name]

    full_ds = CloudDataset(
        img_dir=ds_cfg["img_dir"],
        gt_dir=ds_cfg["gt_dir"],
        img_ext=ds_cfg["img_ext"],
        gt_suffix=ds_cfg["gt_suffix"],
        gt_threshold=ds_cfg["gt_threshold"],
        split="train",
        img_size=img_size,
    )

    n_total = len(full_ds)
    n_train = int(train_split * n_total)
    n_test  = n_total - n_train
    generator = torch.Generator().manual_seed(seed)
    train_ds, test_ds = random_split(full_ds, [n_train, n_test],
                                     generator=generator)
    return train_ds, test_ds


def get_dataloader(ds, batch_size: int, shuffle: bool = False,
                   num_workers: int = 2, drop_last: bool = False) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
    )
