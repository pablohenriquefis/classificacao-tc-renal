import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler


class FocalLoss(nn.Module):
    """
    Focal Loss multiclasse/binária (para saída com 2 logits).
    Compatível com mix_criterion (Mixup/CutMix) e AMP.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha=None, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce).clamp(min=1e-7, max=1.0)
        loss = ((1.0 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            loss = alpha_t * loss
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def _load_train_df(splits_csv: str) -> pd.DataFrame:
    df = pd.read_csv(splits_csv)
    return df[df["split"] == "train"].reset_index(drop=True)


def get_binary_class_weights(splits_csv: str) -> torch.Tensor:
    """Retorna pesos inversamente proporcionais à frequência no treino: [w_saudavel, w_nao_saudavel]."""
    train_df = _load_train_df(splits_csv)
    counts = np.bincount(train_df["label"].to_numpy(), minlength=2)
    weights = len(train_df) / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_weighted_criterion(splits_csv: str, device: torch.device) -> nn.Module:
    weights = get_binary_class_weights(splits_csv).to(device)
    return nn.CrossEntropyLoss(weight=weights)


def build_focal_criterion(splits_csv: str, gamma: float = 2.0, use_alpha: bool = True) -> nn.Module:
    alpha = get_binary_class_weights(splits_csv).tolist() if use_alpha else None
    return FocalLoss(alpha=alpha, gamma=gamma)


def build_binary_sampler(splits_csv: str, seed: int = 42) -> WeightedRandomSampler:
    """Oversampling equilibrando 50% Saudável (0) e 50% Não Saudável (1) em cada época."""
    train_df = _load_train_df(splits_csv)
    labels = train_df["label"].to_numpy()
    counts = np.bincount(labels, minlength=2)
    sample_weights = (1.0 / counts)[labels]
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
        generator=g,
    )


def build_subclass_sampler(splits_csv: str, seed: int = 42) -> WeightedRandomSampler:
    """
    Oversampling estratificado pelas 4 subclasses originais (25% Normal, 25% Cyst, 25% Tumor, 25% Stone).
    Compensa o desbalanceamento interno da classe positiva (Cyst 1.316 vs. Tumor 933 vs. Stone 588).
    """
    train_df = _load_train_df(splits_csv)
    subclasses = train_df["original_class"].to_numpy()
    counts = train_df["original_class"].value_counts().to_dict()
    sample_weights = np.array([1.0 / counts[c] for c in subclasses], dtype=np.float64)
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(subclasses),
        replacement=True,
        generator=g,
    )
