import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from dataset import PadToSquare, IMAGENET_MEAN, IMAGENET_STD


class CTContrastPreprocess:
    """
    Pré-processamento determinístico de contraste para TC renal 8-bits (256x256).
    Aplicado igualmente em treino, validação e teste quando ativado.
    Modos:
      - 'none'           : sem alteração
      - 'clahe'          : CLAHE (clip_limit=2.0, tile_grid_size=(8, 8))
      - 'bilateral_clahe': Bilateral calibrado para 8-bits (d=5, sigma=15) + CLAHE (2.0, 8x8) [PADRÃO]
    """
    def __init__(
        self,
        mode: str = "bilateral_clahe",
        d: int = 5,
        sigma_color: float = 15.0,
        sigma_space: float = 15.0,
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
    ):
        assert mode in ("none", "clahe", "bilateral_clahe"), f"Modo inválido: {mode}"
        self.mode = mode
        self.d = d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.mode == "none":
            return img
        arr = np.asarray(img)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
        if self.mode == "bilateral_clahe":
            gray = cv2.bilateralFilter(gray, self.d, self.sigma_color, self.sigma_space)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        enh = clahe.apply(gray)
        rgb = cv2.cvtColor(enh, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(rgb)


class RandomGaussianNoise:
    """Adiciona ruído gaussiano apenas sobre a região anatômica (preserva o fundo aéreo preto da TC)."""
    def __init__(self, std_range: tuple[float, float] = (0.01, 0.03), p: float = 0.5, bg_thresh: float = 0.02):
        self.std_range = std_range
        self.p = p
        self.bg_thresh = bg_thresh

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.p:
            std = torch.empty(1).uniform_(self.std_range[0], self.std_range[1]).item()
            mask = (tensor > self.bg_thresh).float()
            noise = torch.randn_like(tensor) * std * mask
            tensor = torch.clamp(tensor + noise, 0.0, 1.0)
        return tensor


def get_transforms(
    experiment: str = "none",
    img_size: int = 256,
    preprocess_mode: str = "bilateral_clahe",
):
    """
    Retorna (train_transform, eval_transform, use_batch_mix) para os 4 cenários da ablação:
      - 'none'              : Sem augmentation (baseline)
      - 'geom'              : Geométrica (flip horizontal, rotação ±10°, zoom 0.92–1.08, translação ±5%)
      - 'geom_intensity'    : Pré-processamento + Geométrica + Intensidade (brilho/contraste + ruído)
      - 'geom_intensity_mix': Igual a 'geom_intensity' + use_batch_mix=True (Mixup/CutMix nos batches)
    """
    valid = ("none", "geom", "geom_intensity", "geom_intensity_mix")
    assert experiment in valid, f"experiment deve ser um de {valid}"

    active_preprocess = preprocess_mode if experiment in ("geom_intensity", "geom_intensity_mix") else "none"

    base_steps = [
        PadToSquare(),
        transforms.Resize((img_size, img_size)),
    ]
    if active_preprocess != "none":
        base_steps.append(CTContrastPreprocess(mode=active_preprocess))

    eval_transform = transforms.Compose(base_steps + [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_steps = list(base_steps)
    if experiment in ("geom", "geom_intensity", "geom_intensity_mix"):
        train_steps.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=10,
                translate=(0.05, 0.05),
                scale=(0.92, 1.08),
                fill=0,
            ),
        ])

    if experiment in ("geom_intensity", "geom_intensity_mix"):
        train_steps.append(transforms.ColorJitter(brightness=0.15, contrast=0.15))

    train_steps.append(transforms.ToTensor())

    if experiment in ("geom_intensity", "geom_intensity_mix"):
        train_steps.append(RandomGaussianNoise(std_range=(0.01, 0.03), p=0.5))

    train_steps.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))

    train_transform = transforms.Compose(train_steps)
    use_batch_mix = (experiment == "geom_intensity_mix")
    return train_transform, eval_transform, use_batch_mix


def _rand_bbox(size: torch.Size, lam: float) -> tuple[int, int, int, int]:
    _, _, H, W = size
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = int(np.clip(cx - cut_w // 2, 0, W))
    bby1 = int(np.clip(cy - cut_h // 2, 0, H))
    bbx2 = int(np.clip(cx + cut_w // 2, 0, W))
    bby2 = int(np.clip(cy + cut_h // 2, 0, H))
    return bbx1, bby1, bbx2, bby2


def mixup_batch(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[perm]
    return mixed_x, y, y[perm], lam


def cutmix_batch(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    bbx1, bby1, bbx2, bby2 = _rand_bbox(x.size(), lam)

    mixed_x = x.clone()
    mixed_x[:, :, bby1:bby2, bbx1:bbx2] = x[perm, :, bby1:bby2, bbx1:bbx2]
    lam_adj = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(2) * x.size(3)))
    return mixed_x, y, y[perm], float(lam_adj)


def apply_batch_augmentation(
    x: torch.Tensor,
    y: torch.Tensor,
    mode: str = "mixup_cutmix",
    p: float = 0.5,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 1.0,
):
    if np.random.rand() > p:
        return x, y, y, 1.0
    if mode == "mixup":
        return mixup_batch(x, y, alpha=mixup_alpha)
    if mode == "cutmix":
        return cutmix_batch(x, y, alpha=cutmix_alpha)
    if mode == "mixup_cutmix":
        if np.random.rand() < 0.5:
            return mixup_batch(x, y, alpha=mixup_alpha)
        return cutmix_batch(x, y, alpha=cutmix_alpha)
    raise ValueError(f"mode inválido: {mode}")


def mix_criterion(criterion, logits: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor, lam: float):
    if lam == 1.0:
        return criterion(logits, y_a)
    return lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
