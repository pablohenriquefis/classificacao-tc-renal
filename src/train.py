import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from augmentations import apply_batch_augmentation, get_transforms, mix_criterion
from dataset import build_dataloaders, set_seed
from metrics import compute_binary_metrics, save_metrics_report
from model import build_model, unfreeze_all


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_mix=False, use_amp=True):
    model.train()
    running_loss = 0.0
    correct_equiv = 0.0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_mix:
            x, y_a, y_b, lam = apply_batch_augmentation(x, y, mode="mixup_cutmix", p=0.5)
        else:
            y_a, y_b, lam = y, y, 1.0

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            loss = mix_criterion(criterion, logits, y_a, y_b, lam)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = x.size(0)
        running_loss += loss.item() * bs
        preds = logits.argmax(dim=1)
        if lam == 1.0:
            correct_equiv += (preds == y_a).sum().item()
        else:
            correct_equiv += (lam * (preds == y_a).float() + (1.0 - lam) * (preds == y_b).float()).sum().item()
        total += bs

    return running_loss / total, correct_equiv / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp=True):
    model.eval()
    running_loss = 0.0
    all_y = []
    all_prob = []
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)

        probs = torch.softmax(logits, dim=1)[:, 1]
        bs = x.size(0)
        running_loss += loss.item() * bs
        all_y.append(y.cpu().numpy())
        all_prob.append(probs.cpu().numpy())
        total += bs

    y_true = np.concatenate(all_y)
    y_prob = np.concatenate(all_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    acc = float((y_pred == y_true).mean())
    auc = float(roc_auc_score(y_true, y_prob))
    return running_loss / total, acc, auc, y_true, y_prob


def plot_training_curves(history_df: pd.DataFrame, save_path: Path, exp_name: str):
    epochs = history_df["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=300)

    axes[0].plot(epochs, history_df["train_loss"], label="Treino", lw=2, color="#002F6C")
    axes[0].plot(epochs, history_df["val_loss"], label="Validação", lw=2, color="#C85A17")
    axes[0].set_title("Loss por Época")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_df["train_acc"], label="Treino", lw=2, color="#002F6C")
    axes[1].plot(epochs, history_df["val_acc"], label="Validação", lw=2, color="#C85A17")
    axes[1].set_title("Acurácia por Época")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Acurácia")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history_df["val_auc"], label="Val AUC-ROC", lw=2, color="#1E8449")
    best_idx = history_df["val_auc"].idxmax()
    axes[2].scatter(
        history_df.loc[best_idx, "epoch"],
        history_df.loc[best_idx, "val_auc"],
        color="#C0392B", zorder=5,
        label=f"Melhor ({history_df.loc[best_idx, 'val_auc']:.4f})",
    )
    axes[2].set_title("AUC-ROC na Validação")
    axes[2].set_xlabel("Época")
    axes[2].set_ylabel("AUC-ROC")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.suptitle(f"Curvas de Treinamento - {exp_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def run_experiment(
    data_dir: str,
    splits_csv: str,
    out_dir: str,
    exp_name: str,
    arch: str = "resnet50",
    aug_exp: str = "none",
    preprocess_mode: str = "bilateral_clahe",
    img_size: int = 256,
    batch_size: int = 32,
    epochs: int = 25,
    warmup_epochs: int = 2,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    patience: int = 7,
    num_workers: int = 2,
    seed: int = 42,
    criterion=None,
    train_sampler=None,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    exp_dir = Path(out_dir) / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Carregamento dos dados e transformações
    train_tf, eval_tf, use_mix = get_transforms(
        experiment=aug_exp, img_size=img_size, preprocess_mode=preprocess_mode
    )
    train_loader, val_loader, test_loader, meta = build_dataloaders(
        splits_csv=splits_csv,
        data_dir=data_dir,
        train_transform=train_tf,
        eval_transform=eval_tf,
        batch_size=batch_size,
        num_workers=num_workers,
        train_sampler=train_sampler,
        img_size=img_size,
        seed=seed,
    )

    # 2. Modelo (com warm-up opcional da cabeça antes de descongelar todo o backbone)
    model = build_model(
        arch=arch,
        num_classes=2,
        pretrained=True,
        dropout=dropout,
        freeze_backbone=(warmup_epochs > 0),
    ).to(device)

    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    eval_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr * (5.0 if warmup_epochs > 0 else 1.0),
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    # Salva configuração completa para reprodutibilidade
    config = {
        "exp_name": exp_name,
        "arch": arch,
        "aug_exp": aug_exp,
        "preprocess_mode": preprocess_mode,
        "use_batch_mix": use_mix,
        "img_size": img_size,
        "batch_size": batch_size,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "patience": patience,
        "seed": seed,
        "criterion": criterion.__class__.__name__,
        "sampler": train_sampler.__class__.__name__ if train_sampler is not None else "Shuffle",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "sklearn": sklearn.__version__,
        },
    }
    with open(exp_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"Experimento: {exp_name} | Arch: {arch} | Aug: {aug_exp} | Device: {config['device']}")
    print(f"{'='*70}")

    best_auc = -1.0
    best_epoch = 0
    no_improve = 0
    best_ckpt_path = exp_dir / "best_model.pt"
    history = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # Descongela o backbone após o warm-up da cabeça classificadora
        if warmup_epochs > 0 and epoch == warmup_epochs + 1:
            unfreeze_all(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
            )
            print(f"  -> Época {epoch}: backbone descongelado para fine-tuning completo (lr={lr:.1e})")

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_mix=use_mix, use_amp=use_amp
        )
        va_loss, va_acc, va_auc, va_y, va_prob = evaluate(
            model, val_loader, eval_criterion, device, use_amp=use_amp
        )
        va_f1 = compute_binary_metrics(va_y, va_prob)["f1"]
        curr_lr = optimizer.param_groups[0]["lr"]

        if epoch > warmup_epochs:
            scheduler.step(va_auc)

        history.append({
            "epoch": epoch,
            "lr": curr_lr,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": va_loss,
            "val_acc": va_acc,
            "val_f1": va_f1,
            "val_auc": va_auc,
        })

        marker = ""
        if va_auc > best_auc + 1e-4:
            best_auc = va_auc
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), best_ckpt_path)
            marker = " *"
        elif epoch > warmup_epochs:
            no_improve += 1

        print(
            f"Época {epoch:02d}/{epochs:02d} | lr={curr_lr:.1e} | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f} val_auc={va_auc:.4f}{marker}"
        )

        if epoch > warmup_epochs and no_improve >= patience:
            print(f"Early stopping acionado na época {epoch} (melhor época: {best_epoch}, val_auc={best_auc:.4f}).")
            break

    elapsed_min = (time.time() - t0) / 60.0
    history_df = pd.DataFrame(history)
    history_df.to_csv(exp_dir / "history.csv", index=False)
    plot_training_curves(history_df, exp_dir / f"{exp_name}_curves.png", exp_name)

    # 3. Avaliação final no conjunto de TESTE independente carregando o melhor checkpoint
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    _, _, _, y_test, prob_test = evaluate(model, test_loader, eval_criterion, device, use_amp=use_amp)

    test_metrics = save_metrics_report(
        y_true=y_test,
        y_prob=prob_test,
        out_dir=str(exp_dir),
        exp_name=exp_name,
        threshold=0.5,
        original_classes=meta["test_subclasses"],
    )
    test_metrics["best_epoch"] = best_epoch
    test_metrics["best_val_auc"] = best_auc
    test_metrics["train_time_min"] = round(elapsed_min, 2)

    # Regrava JSON incluindo metadados do treino
    with open(exp_dir / f"{exp_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)

    print(
        f"\n[TESTE - {exp_name}] Tempo: {elapsed_min:.2f} min | Melhor época: {best_epoch}\n"
        f"  Acc={test_metrics['accuracy']:.4f} | Sens={test_metrics['sensitivity']:.4f} | "
        f"Espec={test_metrics['specificity']:.4f} | F1={test_metrics['f1']:.4f} | "
        f"AUC={test_metrics['auc_roc']:.4f}\n"
        f"  Sensibilidade por subtipo: {test_metrics['sensitivity_by_subtype']}"
    )
    return test_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--splits_csv", type=str, default="data/splits.csv")
    parser.add_argument("--out_dir", type=str, default="reports/resultados")
    parser.add_argument("--exp_name", type=str, default="resnet50_none")
    parser.add_argument("--arch", choices=["resnet50", "efficientnet_b0"], default="resnet50")
    parser.add_argument("--aug_exp", choices=["none", "geom", "geom_intensity", "geom_intensity_mix"], default="none")
    parser.add_argument("--preprocess_mode", choices=["none", "clahe", "bilateral_clahe"], default="bilateral_clahe")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_experiment(
        data_dir=args.data_dir,
        splits_csv=args.splits_csv,
        out_dir=args.out_dir,
        exp_name=args.exp_name,
        arch=args.arch,
        aug_exp=args.aug_exp,
        preprocess_mode=args.preprocess_mode,
        batch_size=args.batch_size,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
