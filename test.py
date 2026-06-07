"""Evaluation script for single-stage and cascade inference."""

from __future__ import annotations

import argparse
import os
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from dataset import MultiModalDataset, prepare_task_dataframe
from models.hccmf import HCCMF
from utils import draw_confusion_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="single", choices=["single", "cascade"])
    parser.add_argument("--csv", default="../实验代码/模态配对结果.csv")
    parser.add_argument("--run_dir", default=None, help="Directory of single-stage 5-class training results.")
    parser.add_argument("--dir_stage1", default=None, help="Directory of stage1 training results.")
    parser.add_argument("--dir_stage2", default=None, help="Directory of stage2 training results.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher_ckpt", default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def build_model(num_classes: int, teacher_ckpt: str | None, ckpt_path: str, device: torch.device) -> HCCMF:
    model = HCCMF(num_classes=num_classes, teacher_ckpt=teacher_ckpt, dropout=0.0)
    state_dict = torch.load(ckpt_path, map_location="cpu")
    state_dict = {key: value.float() for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model: HCCMF, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    x_d = batch["D"].to(device)
    x_s = batch["S"].to(device)
    x_f = batch["F"].to(device)
    logits_1, _, _ = model(x_d, x_s, x_f)
    logits_2, _, _ = model(torch.flip(x_d, dims=[-1]), torch.flip(x_s, dims=[-1]), torch.flip(x_f, dims=[-1]))
    return (F.softmax(logits_1, dim=1) + F.softmax(logits_2, dim=1)) / 2.0


def iterate_folds(df_task: pd.DataFrame, n_splits: int, seed: int) -> Iterable[tuple[int, np.ndarray]]:
    groups = df_task["patient_id"].astype(str).values
    y_all = df_task["label"].values
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, val_idx) in enumerate(cv.split(np.arange(len(df_task)), y_all, groups)):
        yield fold, val_idx


def run_single(args: argparse.Namespace, device: torch.device) -> None:
    if not args.run_dir:
        raise ValueError("--run_dir is required when --mode single")

    df = pd.read_csv(args.csv)
    df_task, class_names = prepare_task_dataframe(df, "5cls")
    task_csv = os.path.join(args.run_dir, "task_5cls_ready.csv")
    if not os.path.exists(task_csv):
        task_csv = args.csv

    all_preds: list[int] = []
    all_gts: list[int] = []

    for fold, val_idx in iterate_folds(df_task, args.cv, args.seed):
        ckpt_path = os.path.join(args.run_dir, f"fold{fold}", "best_state_dict_fp16.pth")
        if not os.path.exists(ckpt_path):
            continue

        model = build_model(5, args.teacher_ckpt, ckpt_path, device)
        val_ds = MultiModalDataset(task_csv, val_idx, train=False, image_size=args.image_size)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        fold_preds: list[int] = []
        fold_gts: list[int] = []
        for batch in val_loader:
            probs = predict_proba(model, batch, device)
            fold_preds.extend(probs.argmax(dim=1).cpu().numpy().tolist())
            fold_gts.extend(batch["label"].numpy().tolist())

        print(f"Fold {fold} TTA Acc: {accuracy_score(fold_gts, fold_preds):.4f}")
        all_preds.extend(fold_preds)
        all_gts.extend(fold_gts)

    print("\n==== Final Single-Stage Result ====")
    print(f"Overall Accuracy: {accuracy_score(all_gts, all_preds):.4f}")
    print(f"Overall Macro F1: {f1_score(all_gts, all_preds, average='macro'):.4f}")
    cm = confusion_matrix(all_gts, all_preds, labels=range(5))
    print(classification_report(all_gts, all_preds, target_names=class_names, digits=4))
    draw_confusion_matrix(cm, os.path.join(args.run_dir, "final_tta_confusion.png"), class_names, "Final TTA Result")


def run_cascade(args: argparse.Namespace, device: torch.device) -> None:
    if not args.dir_stage1 or not args.dir_stage2:
        raise ValueError("--dir_stage1 and --dir_stage2 are required when --mode cascade")

    df = pd.read_csv(args.csv)
    df_task, class_names = prepare_task_dataframe(df, "5cls")
    all_preds: list[int] = []
    all_gts: list[int] = []

    for fold, val_idx in iterate_folds(df_task, args.cv, args.seed):
        ckpt_stage1 = os.path.join(args.dir_stage1, f"fold{fold}", "best_state_dict_fp16.pth")
        ckpt_stage2 = os.path.join(args.dir_stage2, f"fold{fold}", "best_state_dict_fp16.pth")
        if not os.path.exists(ckpt_stage1) or not os.path.exists(ckpt_stage2):
            continue

        model_stage1 = build_model(3, args.teacher_ckpt, ckpt_stage1, device)
        model_stage2 = build_model(3, args.teacher_ckpt, ckpt_stage2, device)

        temp_csv = os.path.join(args.dir_stage1, f"cascade_eval_fold{fold}.csv")
        df_task.iloc[val_idx].to_csv(temp_csv, index=False)
        val_ds = MultiModalDataset(temp_csv, np.arange(len(val_idx)), train=False, image_size=args.image_size)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        fold_preds: list[int] = []
        fold_gts: list[int] = []
        for batch in val_loader:
            probs_stage1 = predict_proba(model_stage1, batch, device)
            probs_stage2 = predict_proba(model_stage2, batch, device)
            pred_stage1 = probs_stage1.argmax(dim=1).cpu().numpy()
            gt_5cls = batch["label"].numpy()

            for idx, coarse_pred in enumerate(pred_stage1):
                if coarse_pred == 1:
                    fold_preds.append(3)
                elif coarse_pred == 2:
                    fold_preds.append(4)
                else:
                    fold_preds.append(int(probs_stage2[idx].argmax().item()))
            fold_gts.extend(gt_5cls.tolist())

        os.remove(temp_csv)
        print(f"Fold {fold} Cascade Acc: {accuracy_score(fold_gts, fold_preds):.4f}")
        all_preds.extend(fold_preds)
        all_gts.extend(fold_gts)

    print("\n==== Final Cascade Result ====")
    print(f"Overall Accuracy: {accuracy_score(all_gts, all_preds):.4f}")
    cm = confusion_matrix(all_gts, all_preds, labels=range(5))
    print(classification_report(all_gts, all_preds, target_names=class_names, digits=4))
    draw_confusion_matrix(cm, os.path.join(args.dir_stage1, "cascade_final_confusion.png"), class_names, "Hierarchical Cascade Result")


def main() -> None:
    args = parse_args()
    device_name = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if args.mode == "single":
        run_single(args, device)
    else:
        run_cascade(args, device)


if __name__ == "__main__":
    main()
