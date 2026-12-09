import argparse
import hashlib
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SEED = 42
SUBCLASSES = ["Normal", "Cyst", "Tumor", "Stone"]
BINARY_MAP = {"Normal": 0, "Cyst": 1, "Tumor": 1, "Stone": 1}

# 97 grupos não-axiais identificados por auditoria visual das folhas de contato
CORONAL_GROUP_IDS = [
    1, 3, 4, 6, 8, 10, 12, 14, 17, 19, 21, 23, 26, 28, 29, 31, 33, 35, 38, 40,
    42, 44, 45, 48, 52, 54, 57, 60, 62, 64, 65, 67, 72, 73, 75, 76, 79, 80, 83,
    86, 88, 90, 91, 93, 96, 97, 99, 102, 104, 106, 108, 109, 112, 113, 115, 117,
    121, 123, 125, 127, 128, 130, 132, 134, 136, 138, 140, 142, 144, 146, 148,
    150, 153, 155, 156, 159, 161, 165, 166, 168, 170, 172, 173, 175, 178, 179,
    180, 182, 184, 188, 189, 191, 193, 195, 197, 201, 203,
]


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def scan_and_deduplicate(data_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for img_path in sorted(data_root.rglob("*.jpg")):
        cls = img_path.parent.name
        if cls not in SUBCLASSES:
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        rows.append({
            "rel_path": str(img_path.relative_to(data_root)),
            "original_class": cls,
            "label": BINARY_MAP[cls],
            "binary_name": "Saudavel" if cls == "Normal" else "Nao_Saudavel",
            "width": w,
            "height": h,
            "md5": md5_file(img_path),
        })

    df_raw = pd.DataFrame(rows)
    df_unique = df_raw.drop_duplicates(subset=["md5"]).reset_index(drop=True)
    print(f"Bruto: {len(df_raw)} | Duplicatas MD5 removidas: {len(df_raw) - len(df_unique)} | Únicas: {len(df_unique)}")
    return df_raw, df_unique


def assign_pseudo_exam_groups(
    df: pd.DataFrame, data_root: Path, thumb_size: int = 64, corr_threshold: float = 0.95
) -> pd.DataFrame:
    df = df.copy()
    group_ids = np.zeros(len(df), dtype=int)
    offset = 0

    for cls in SUBCLASSES:
        sub = df[df["original_class"] == cls]
        idxs = sub.index.to_numpy()
        vecs = []
        for rp in sub["rel_path"]:
            img = Image.open(data_root / rp).convert("L").resize((thumb_size, thumb_size), Image.BILINEAR)
            vecs.append(np.asarray(img, dtype=np.float32).ravel())
        X = np.vstack(vecs)
        X -= X.mean(axis=1, keepdims=True)
        X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        corr = X @ X.T

        adj = csr_matrix(corr >= corr_threshold)
        n_comp, labels = connected_components(csgraph=adj, directed=False)
        group_ids[idxs] = labels + offset
        offset += n_comp

    df["group_id"] = group_ids
    return df


def split_groups_70_15_15(df: pd.DataFrame, seed: int = SEED, n_trials: int = 10000) -> pd.DataFrame:
    """
    Divide pseudo-exames inteiros em ~70% treino / ~15% val / ~15% teste,
    estratificado por subclasse original, equilibrando TANTO o número de exames
    quanto o número de imagens, sem vazamento entre partições.
    """
    rng = np.random.default_rng(seed)
    group_to_split = {}

    for cls in SUBCLASSES:
        sub = df[df["original_class"] == cls]
        g_sizes = sub.groupby("group_id").size()
        gids = g_sizes.index.to_numpy()
        sizes = g_sizes.to_numpy()
        total = sizes.sum()
        k = len(gids)

        # Proporção de grupos ~15% val / ~15% test (mínimo de 2 exames por split)
        k_val = max(2, int(round(0.15 * k)))
        k_test = max(2, int(round(0.15 * k)))

        best_loss = float("inf")
        best_perm = None

        for _ in range(n_trials):
            perm = rng.permutation(k)
            n_val = sizes[perm[:k_val]].sum()
            n_test = sizes[perm[k_val : k_val + k_test]].sum()
            n_train = total - n_val - n_test

            loss = (
                ((n_train / total - 0.70) / 0.70) ** 2
                + ((n_val / total - 0.15) / 0.15) ** 2
                + ((n_test / total - 0.15) / 0.15) ** 2
            )
            if loss < best_loss:
                best_loss = loss
                best_perm = perm

        for idx in best_perm[:k_val]:
            group_to_split[int(gids[idx])] = "val"
        for idx in best_perm[k_val : k_val + k_test]:
            group_to_split[int(gids[idx])] = "test"
        for idx in best_perm[k_val + k_test :]:
            group_to_split[int(gids[idx])] = "train"

    df = df.copy()
    df["split"] = df["group_id"].map(group_to_split)

    tr_g = set(df.loc[df["split"] == "train", "group_id"])
    va_g = set(df.loc[df["split"] == "val", "group_id"])
    te_g = set(df.loc[df["split"] == "test", "group_id"])
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g), "ERRO: vazamento!"
    return df


def save_eda_plots(df_raw: pd.DataFrame, df_unique: pd.DataFrame, df_final: pd.DataFrame, out_dir: Path):
    plots_dir = out_dir / "eda_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Funil de curadoria por subclasse (Bruto -> Único -> Axial)
    curadoria = pd.DataFrame({
        "Bruto (12.446)": df_raw["original_class"].value_counts(),
        "Sem duplicatas MD5 (11.929)": df_unique["original_class"].value_counts(),
        f"Apenas Axiais ({len(df_final):,})".replace(",", "."): df_final["original_class"].value_counts(),
    }).reindex(SUBCLASSES)

    ax = curadoria.plot(kind="bar", figsize=(8.5, 4.8), edgecolor="black")
    ax.set_title("Curadoria da Base CT Kidney por Subclasse")
    ax.set_xlabel("Subclasse Original")
    ax.set_ylabel("Número de Imagens")
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, padding=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(plots_dir / "01_curadoria_subclasses.png", dpi=300)
    plt.close()

    # 2. Distribuição binária por partição (70/15/15)
    ct_bin = pd.crosstab(df_final["split"], df_final["binary_name"]).reindex(["train", "val", "test"])
    ct_bin = ct_bin[["Saudavel", "Nao_Saudavel"]]
    ax = ct_bin.plot(kind="bar", figsize=(7, 4.5), color=["#2E86AB", "#D95F02"], edgecolor="black")
    ax.set_title("Distribuição Binária por Partição (Cortes Axiais) (70/15/15)")
    ax.set_xlabel("Conjunto")
    ax.set_ylabel("Número de Imagens")
    ax.set_xticklabels(["Treino", "Validação", "Teste"], rotation=0)
    ax.legend(["Saudável (0)", "Não Saudável (1)"])
    for container in ax.containers:
        ax.bar_label(container, padding=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(plots_dir / "02_distribuicao_binaria_splits.png", dpi=300)
    plt.close()

    # 3. Subclasses por partição
    ct_sub = pd.crosstab(df_final["split"], df_final["original_class"]).reindex(
        index=["train", "val", "test"], columns=SUBCLASSES
    )
    ax = ct_sub.plot(kind="bar", figsize=(8, 4.5), edgecolor="black")
    ax.set_title("Composição por Subclasse Original em Cada Partição (70/15/15)")
    ax.set_xlabel("Conjunto")
    ax.set_ylabel("Número de Imagens")
    ax.set_xticklabels(["Treino", "Validação", "Teste"], rotation=0)
    for container in ax.containers:
        ax.bar_label(container, padding=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(plots_dir / "03_distribuicao_subclasses_splits.png", dpi=300)
    plt.close()

    print("\n=== IMAGENS POR SPLIT E CLASSE BINÁRIA ===")
    print(ct_bin)
    print("\n=== PROPORÇÃO GLOBAL (%) ===")
    print((df_final["split"].value_counts(normalize=True) * 100).round(2))
    print("\n=== IMAGENS POR SUBCLASSE ===")
    print(ct_sub)
    print("\n=== PSEUDO-EXAMES (GRUPOS) POR SPLIT E SUBCLASSE ===")
    print(df_final.groupby(["split", "original_class"])["group_id"].nunique().unstack()[SUBCLASSES])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--corr_threshold", type=float, default=0.95)
    args = parser.parse_args()

    data_root = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_raw, df_unique = scan_and_deduplicate(data_root)
    df_grouped = assign_pseudo_exam_groups(df_unique, data_root, corr_threshold=args.corr_threshold)

    n_before = len(df_grouped)
    df_axial = df_grouped[~df_grouped["group_id"].isin(CORONAL_GROUP_IDS)].reset_index(drop=True)
    print(f"Grupos coronais removidos: {len(CORONAL_GROUP_IDS)} | Imagens descartadas: {n_before - len(df_axial)} | Axiais mantidas: {len(df_axial)}")

    df_splits = split_groups_70_15_15(df_axial, seed=SEED)
    df_splits.to_csv(out_dir / "splits.csv", index=False)
    print(f"splits.csv salvo em: {out_dir / 'splits.csv'}")
    save_eda_plots(df_raw, df_unique, df_splits, out_dir)


if __name__ == "__main__":
    main()
