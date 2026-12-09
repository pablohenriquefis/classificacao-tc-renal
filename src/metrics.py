import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
    roc_curve,
)


def _to_numpy(arr) -> np.ndarray:
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def compute_binary_metrics(
    y_true,
    y_prob,
    threshold: float = 0.5,
    original_classes=None,
) -> dict:
    """
    Calcula métricas binárias (0 = Saudável, 1 = Não Saudável).
    Aceita y_prob no formato (N,) [sigmoid] ou (N, 2) [softmax].
    Se original_classes for passado (ex.: meta['test_subclasses']),
    calcula também a sensibilidade separada para Cyst, Tumor e Stone.
    """
    y_true = _to_numpy(y_true).astype(int).ravel()
    y_prob = _to_numpy(y_prob).astype(float)
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1]
    else:
        y_prob = y_prob.ravel()

    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    results = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": cm.tolist(),
    }

    if original_classes is not None:
        orig = _to_numpy(original_classes)
        subtype_sens = {}
        for sub in ["Cyst", "Tumor", "Stone"]:
            mask = orig == sub
            if mask.any():
                subtype_sens[sub] = float((y_pred[mask] == 1).mean())
        results["sensitivity_by_subtype"] = subtype_sens

    return results


def plot_confusion_matrix_binary(cm, save_path: str, title: str = "Matriz de Confusão (Teste)"):
    cm = np.asarray(cm)
    labels = ["Saudável (0)", "Não Saudável (1)"]
    cm_pct = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    annot = np.array([
        [f"{cm[i, j]}\n({cm_pct[i, j] * 100:.1f}%)" for j in range(2)]
        for i in range(2)
    ])

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=300)
    sns.heatmap(
        cm_pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
        xticklabels=labels, yticklabels=labels, ax=ax,
    )
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(title)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close(fig)


def plot_roc_curve_binary(y_true, y_prob, save_path: str, title: str = "Curva ROC (Teste)"):
    y_true = _to_numpy(y_true).astype(int).ravel()
    y_prob = _to_numpy(y_prob).astype(float)
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1]

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=300)
    ax.plot(fpr, tpr, lw=2, color="#2E86AB", label=f"AUC-ROC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Taxa de Falsos Positivos (1 - Especificidade)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (Sensibilidade)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close(fig)


def save_metrics_report(
    y_true,
    y_prob,
    out_dir: str,
    exp_name: str = "baseline",
    threshold: float = 0.5,
    original_classes=None,
) -> dict:
    """Calcula as métricas no conjunto de teste e salva o resumo em JSON, a matriz de confusão e a curva ROC."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics = compute_binary_metrics(y_true, y_prob, threshold=threshold, original_classes=original_classes)
    with open(out / f"{exp_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    plot_confusion_matrix_binary(
        metrics["confusion_matrix"],
        str(out / f"{exp_name}_confusion_matrix.png"),
        title=f"Matriz de Confusão - {exp_name}",
    )
    plot_roc_curve_binary(
        y_true,
        y_prob,
        str(out / f"{exp_name}_roc_curve.png"),
        title=f"Curva ROC - {exp_name}",
    )
    return metrics
