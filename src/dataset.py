import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int = 42):
    """Fixa sementes para reprodutibilidade no Python, NumPy e PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class PadToSquare:
    """Adiciona bordas pretas (0) para razão de aspecto 1:1 antes do resize, evitando distorção anatômica."""
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        max_side = max(w, h)
        pad_left = (max_side - w) // 2
        pad_right = max_side - w - pad_left
        pad_top = (max_side - h) // 2
        pad_bottom = max_side - h - pad_top
        return F.pad(img, (pad_left, pad_top, pad_right, pad_bottom), fill=0, padding_mode="constant")


def get_base_eval_transform(img_size: int = 256):
    """Transformação padrão de validação/teste (e baseline de treino sem augmentation)."""
    return transforms.Compose([
        PadToSquare(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class CTKidneyBinaryDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: str, transform=None):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(self.data_dir / row["rel_path"]).convert("RGB")
        label = int(row["label"])  # 0 = Saudável, 1 = Não Saudável
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_dataloaders(
    splits_csv: str,
    data_dir: str,
    train_transform=None,
    eval_transform=None,
    batch_size: int = 32,
    num_workers: int = 2,
    train_sampler=None,
    img_size: int = 256,
    seed: int = 42,
):
    """
    Constrói DataLoaders de treino, validação e teste a partir do splits.csv.
    Retorna: (train_loader, val_loader, test_loader, meta)
    """
    df = pd.read_csv(splits_csv)
    if eval_transform is None:
        eval_transform = get_base_eval_transform(img_size=img_size)
    if train_transform is None:
        train_transform = eval_transform

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    train_ds = CTKidneyBinaryDataset(train_df, data_dir, transform=train_transform)
    val_ds = CTKidneyBinaryDataset(val_df, data_dir, transform=eval_transform)
    test_ds = CTKidneyBinaryDataset(test_df, data_dir, transform=eval_transform)

    g = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    train_labels = train_df["label"].to_numpy()
    class_counts = np.bincount(train_labels, minlength=2)  # [n_saudavel, n_nao_saudavel]
    class_weights = (len(train_labels) / (2.0 * class_counts)).astype(np.float32)

    meta = {
        "class_names": ["Saudavel", "Nao_Saudavel"],
        "train_labels": train_labels,
        "train_subclasses": train_df["original_class"].to_numpy(),
        "val_subclasses": val_df["original_class"].to_numpy(),
        "test_subclasses": test_df["original_class"].to_numpy(),
        "class_counts": class_counts,
        "class_weights": class_weights,
        "pos_weight": float(class_counts[0] / class_counts[1]),
    }
    return train_loader, val_loader, test_loader, meta
