"""Utility helpers for HCCMF experiments."""

from __future__ import annotations

import json
import random
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def draw_confusion_matrix(cm: np.ndarray, save_path: str, tick_labels: Sequence[str], title: str) -> None:
    num_classes = cm.shape[0]
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=cm.max() if cm.size else 1)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Count", rotation=90, va="bottom")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(tick_labels, rotation=45, ha="right")
    ax.set_yticklabels(tick_labels)
    threshold = cm.max() * 0.6 if cm.size else 0.0
    for i in range(num_classes):
        for j in range(num_classes):
            value = cm[i, j]
            ax.text(j, i, f"{int(round(value))}", ha="center", va="center", color="white" if value > threshold else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close(fig)


def save_confusion_counts(gts: np.ndarray, preds: np.ndarray, save_prefix: str, class_names: Sequence[str]) -> None:
    cm = confusion_matrix(gts, preds, labels=list(range(len(class_names)))).astype(int)
    pd.DataFrame(cm).to_csv(f"{save_prefix}_counts.csv", index=False)
    draw_confusion_matrix(cm, f"{save_prefix}_counts.png", class_names, "Confusion Matrix (counts)")


def save_tsne(features: np.ndarray, y_true: np.ndarray, class_names: Sequence[str], save_prefix: str, seed: int = 42) -> None:
    if features.shape[0] < 10:
        return
    perplexity = max(5, min(30, features.shape[0] // 3 - 1)) if features.shape[0] >= 50 else max(5, features.shape[0] // 2 - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, init="pca", learning_rate="auto")
    embedding = tsne.fit_transform(features)
    pd.DataFrame({"tsne_x": embedding[:, 0], "tsne_y": embedding[:, 1], "label": y_true}).to_csv(f"{save_prefix}.csv", index=False)
    plt.figure(figsize=(8.5, 7.2))
    for class_idx, class_name in enumerate(class_names):
        mask = y_true == class_idx
        plt.scatter(embedding[mask, 0], embedding[mask, 1], s=14, alpha=0.8, label=class_name)
    plt.title("t-SNE (validation features)")
    plt.legend(markerscale=1.2, fontsize=9, loc="best")
    plt.tight_layout()
    plt.savefig(f"{save_prefix}.png", dpi=220)
    plt.close()


def save_misclassified_log(
    df_task: pd.DataFrame,
    val_indices: np.ndarray,
    gts: np.ndarray,
    preds: np.ndarray,
    class_names: Sequence[str],
    save_path: str,
) -> None:
    rows = []
    for pos, (gt, pred) in enumerate(zip(gts, preds)):
        if gt == pred:
            continue
        csv_idx = int(val_indices[pos])
        row = df_task.iloc[csv_idx]
        rows.append(
            {
                "patient_id": row.get("patient_id", ""),
                "diffuse": row.get("diffuse", ""),
                "slit": row.get("slit", ""),
                "fluorescein": row.get("fluorescein", ""),
                "true_label": class_names[int(gt)],
                "pred_label": class_names[int(pred)],
            }
        )
    pd.DataFrame(rows).to_csv(save_path, index=False)
