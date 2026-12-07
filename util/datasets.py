import os
import random
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

from torchvision import transforms
from torchvision.transforms import InterpolationMode


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transform(is_train: bool, args):
    """Build image augmentation / preprocessing pipeline (expects args.input_size)."""
    input_size = args.input_size

    if input_size <= 224:
        crop_pct = 224 / 256
    else:
        crop_pct = 1.0
    crop_size = int(input_size / crop_pct)

    if is_train:
        # Random rotation, random resized crop (scale 0.64-1.0, bicubic), horizontal flip and
        # colour jitter (brightness / contrast / saturation +-0.15), as described in the paper.
        transform = transforms.Compose([
            transforms.RandomRotation(degrees=(-30, 30)),
            transforms.RandomResizedCrop(
                size=input_size,
                scale=(0.64, 1.0),
                ratio=(3.0 / 4.0, 4.0 / 3.0),
                interpolation=InterpolationMode.BICUBIC
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        # Validation / test: resize shorter side then center crop
        transform = transforms.Compose([
            transforms.Resize(crop_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    return transform


def _is_readable_image(path: str) -> bool:
    try:
        with Image.open(path) as img:  # only reads the header
            img.size
        return True
    except Exception:
        return False


class SurvDataSet(Dataset):
    """Image dataset for survival analysis.

    Expected directory structure:
      data_path/
        ├─ images/
        │    ├─ xxx.jpg/png/...
        ├─ train.csv
        └─ val.csv

    CSV columns:
      - image: filename relative to images/ (the column name `images` is also accepted)
      - tte:   time to event or censoring, in years, must be > 0
      - event: 1 = event occurred, 0 = censored

    __getitem__ returns (image, tte, event, index).
    """

    def __init__(self, args, is_train: bool = True, csv_name: str = None):
        super().__init__()
        self.is_train = bool(is_train)
        self.data_path = args.data_path

        if not os.path.isdir(self.data_path):
            raise FileNotFoundError(f"data_path not found: {self.data_path}")

        if csv_name is None:
            csv_name = "train.csv" if self.is_train else "val.csv"
        meta_file_path = os.path.join(self.data_path, csv_name)
        if not os.path.isfile(meta_file_path):
            raise FileNotFoundError(f"CSV file not found: {meta_file_path}")

        df = pd.read_csv(meta_file_path)
        if df.empty:
            raise ValueError(f"Empty CSV: {meta_file_path}")

        if "image" not in df.columns and "images" in df.columns:
            df = df.rename(columns={"images": "image"})
        required_cols = {"image", "tte", "event"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"CSV missing columns: {missing}. Found: {list(df.columns)}")

        images = df["image"].astype(str).tolist()
        tte_np = pd.to_numeric(df["tte"], errors="coerce").to_numpy(dtype=np.float64)
        event_np = pd.to_numeric(df["event"], errors="coerce").to_numpy(dtype=np.float64)

        self.transform = build_transform(self.is_train, args)

        img_root = os.path.join(self.data_path, "images")
        if not os.path.isdir(img_root):
            raise FileNotFoundError(f"Images folder not found: {img_root}")

        self.data_list: List[Tuple[str, float, int]] = []
        missing_files: List[str] = []
        invalid_labels: List[str] = []

        for fname, tte, evt in zip(images, tte_np, event_np):
            # tte must be a positive finite number (the log-logistic likelihood uses log(tte))
            # and event must be 0 or 1
            if not np.isfinite(tte) or tte <= 0 or evt not in (0, 1):
                invalid_labels.append(fname)
                continue
            image_path = os.path.join(img_root, fname)
            if not os.path.isfile(image_path) or not _is_readable_image(image_path):
                missing_files.append(fname)
                continue
            self.data_list.append((image_path, float(tte), int(evt)))

        if invalid_labels:
            print(f"[SurvDataSet] Warning: {csv_name}: skipped {len(invalid_labels)} rows with invalid labels "
                  f"(tte must be > 0, event must be 0/1). Examples: {invalid_labels[:5]}")
        if missing_files:
            print(f"[SurvDataSet] Warning: {csv_name}: skipped {len(missing_files)} invalid/missing images. "
                  f"Examples: {missing_files[:5]}")
        if len(self.data_list) == 0:
            raise ValueError(f"No valid samples found in {meta_file_path}.")

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx: int):
        image_path, tte, evt = self.data_list[idx]

        with Image.open(image_path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)

        tte_tensor = torch.tensor(tte, dtype=torch.float32)
        evt_tensor = torch.tensor(evt, dtype=torch.long)

        return img, tte_tensor, evt_tensor, idx
