import torch.nn as nn
from torchvision import models


def build_model(
    arch: str = "resnet50",
    num_classes: int = 2,
    pretrained: bool = True,
    dropout: float = 0.3,
    freeze_backbone: bool = False,
) -> nn.Module:
    """
    Constrói modelo com transfer learning (pesos ImageNet) para classificação binária (2 logits).
    Arquiteturas suportadas: 'resnet50' e 'efficientnet_b0'.
    """
    arch = arch.lower()

    if arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Arquitetura não suportada: {arch}. Use 'resnet50' ou 'efficientnet_b0'.")


def unfreeze_all(model: nn.Module):
    """Descongela todas as camadas para fine-tuning completo."""
    for p in model.parameters():
        p.requires_grad = True
