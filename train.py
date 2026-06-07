"""Training script for the HCCMF framework."""

from __future__ import annotations

import argparse
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from dataset import MultiModalDataset, prepare_task_dataframe
from engine import evaluate_model, train_one_epoch
from losses import build_criterion
from metrics import evaluate_preds
from models.hccmf import HCCMF
from utils import (
    save_confusion_counts,
    save_json,
    save_misclassified_log,
    save_tsne,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="5cls", choices=["5cls", "stage1", "stage2"])
    parser.add_argument("--csv", default="../实验代码/模态配对结果.csv")
    parser.add_argument("--out", default="outputs_hccmf")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=5e-2)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tta", type=int, default=2)
    parser.add_argument("--freeze_epochs", type=int, default=10)
    parser.add_argument("--teacher_ckpt", default=None)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--use_class_weight", action="store_true")
    return parser.parse_args()


def build_dataloaders(
    csv_path: str,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    image_size: int,
    batch_size: int,
    workers: int,
) -> tuple[DataLoader, DataLoader]:
    train_ds = MultiModalDataset(csv_path, train_idx, train=True, image_size=image_size)
    val_ds = MultiModalDataset(csv_path, val_idx, train=False, image_size=image_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def main() -> None:
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.csv)
    df_task, class_names = prepare_task_dataframe(df, args.task)
    task_csv = os.path.join(args.out, f"task_{args.task}_ready.csv")
    df_task.to_csv(task_csv, index=False)

    groups = df_task["patient_id"].astype(str).values
    y_all = df_task["label"].values
    split_index = np.arange(len(df_task))
    cv = StratifiedGroupKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)

    fold_metrics: List[Dict[str, float]] = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(split_index, y_all, groups)):
        print(f"\n===== Fold {fold}/{args.cv - 1} =====")
        fold_dir = os.path.join(args.out, f"fold{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        train_loader, val_loader = build_dataloaders(
            task_csv,
            train_idx,
            val_idx,
            args.image_size,
            args.batch_size,
            args.workers,
        )

        model = HCCMF(
            num_classes=len(class_names),
            teacher_ckpt=args.teacher_ckpt,
            dropout=args.dropout,
        ).to(device)

        criterion = build_criterion(
            task=args.task,
            device=device,
            use_class_weight=args.use_class_weight,
        )
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

        best = {"val_acc": -1.0, "val_macro_f1": -1.0, "epoch": -1}
        history: List[Dict[str, float]] = []
        backbone_frozen = False

        for epoch in range(args.epochs):
            if epoch == 0 and args.freeze_epochs > 0 and not backbone_frozen:
                model.set_backbone_requires_grad(False)
                backbone_frozen = True
            if epoch == args.freeze_epochs and args.freeze_epochs > 0:
                model.set_backbone_requires_grad(True)

            train_stats = train_one_epoch(model, train_loader, optimizer, criterion, device)
            scheduler.step()

            preds, gts, feats = evaluate_model(
                model,
                val_loader,
                device,
                tta_times=args.tta,
                return_feats=True,
            )
            val_acc, val_macro_f1, _, _ = evaluate_preds(preds, gts, num_classes=len(class_names))
            history.append(
                {
                    "epoch": epoch,
                    "lr": scheduler.get_last_lr()[0],
                    "train_acc": train_stats["acc"],
                    "train_loss": train_stats["loss"],
                    "val_acc": val_acc,
                    "val_macro_f1": val_macro_f1,
                }
            )

            if epoch % 5 == 0 or epoch == args.epochs - 1:
                print(
                    f"Epoch {epoch:03d} | lr={scheduler.get_last_lr()[0]:.5f} | "
                    f"train_acc={train_stats['acc']:.3f} loss={train_stats['loss']:.3f} | "
                    f"val_acc={val_acc:.3f} f1={val_macro_f1:.3f}"
                )

            if val_acc > best["val_acc"]:
                best.update(
                    {
                        "val_acc": float(val_acc),
                        "val_macro_f1": float(val_macro_f1),
                        "epoch": int(epoch),
                    }
                )
                state_dict = model.state_dict()
                fp16_state = {
                    key: value.half()
                    if isinstance(value, torch.Tensor) and value.dtype == torch.float32
                    else value
                    for key, value in state_dict.items()
                }
                torch.save(fp16_state, os.path.join(fold_dir, "best_state_dict_fp16.pth"))
                save_confusion_counts(
                    gts,
                    preds,
                    os.path.join(fold_dir, "confusion"),
                    class_names,
                )
                save_misclassified_log(
                    df_task,
                    val_idx,
                    gts,
                    preds,
                    class_names,
                    os.path.join(fold_dir, "misclassified.csv"),
                )
                if feats is not None and feats.shape[0] > 10:
                    save_tsne(feats, gts, class_names, os.path.join(fold_dir, "tsne_val"), seed=args.seed)

        pd.DataFrame(history).to_csv(os.path.join(fold_dir, "history.csv"), index=False)
        save_json(best, os.path.join(fold_dir, "summary.json"))
        fold_metrics.append(
            {
                "fold": fold,
                "best_val_acc": best["val_acc"],
                "best_val_macro_f1": best["val_macro_f1"],
                "best_epoch": best["epoch"],
            }
        )

    summary_df = pd.DataFrame(fold_metrics)
    summary_df.to_csv(os.path.join(args.out, "cv_summary_per_fold.csv"), index=False)

    accs = summary_df["best_val_acc"].to_numpy(dtype=float)
    f1s = summary_df["best_val_macro_f1"].to_numpy(dtype=float)
    save_json(
        {
            "acc_mean": float(accs.mean()),
            "acc_std": float(accs.std()),
            "macro_f1_mean": float(f1s.mean()),
            "macro_f1_std": float(f1s.std()),
            "folds": fold_metrics,
        },
        os.path.join(args.out, "cv_summary_overall.json"),
    )

    print("\n==== CV Summary ====")
    print(summary_df)
    print(f"Acc mean={accs.mean():.4f} ± {accs.std():.4f}")
    print(f"Macro-F1 mean={f1s.mean():.4f} ± {f1s.std():.4f}")


if __name__ == "__main__":
    main()
