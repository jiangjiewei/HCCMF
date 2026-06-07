"""Training and evaluation loops for HCCMF."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def _move_batch_to_device(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_samples = 0
    total_correct = 0
    total_loss = 0.0

    for batch in dataloader:
        batch = _move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits, aux_dict, _ = model(batch["D"], batch["S"], batch["F"])
        loss_main = criterion(logits, batch["label"])
        loss_aux_d = criterion(aux_dict["aux_D"], batch["label"])
        loss_aux_s = criterion(aux_dict["aux_S"], batch["label"])
        loss_aux_f = criterion(aux_dict["aux_F"], batch["label"])
        loss = loss_main + 0.3 * (loss_aux_d + loss_aux_s + loss_aux_f)
        loss.backward()
        optimizer.step()

        n = batch["label"].size(0)
        total_samples += n
        total_correct += (logits.argmax(1) == batch["label"]).sum().item()
        total_loss += loss.item() * n

    return {
        "acc": total_correct / max(total_samples, 1),
        "loss": total_loss / max(total_samples, 1),
    }


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    tta_times: int = 1,
    return_feats: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    model.eval()
    preds = []
    gts = []
    feats_all = []

    for batch in dataloader:
        batch = _move_batch_to_device(batch, device)
        logits_sum = 0.0
        feat_sum = None

        for tta_index in range(max(1, tta_times)):
            if tta_index % 2 == 0:
                x_d, x_s, x_f = batch["D"], batch["S"], batch["F"]
            else:
                x_d = torch.flip(batch["D"], dims=[-1])
                x_s = torch.flip(batch["S"], dims=[-1])
                x_f = torch.flip(batch["F"], dims=[-1])

            logits, _, feat_dict = model(x_d, x_s, x_f)
            logits_sum = logits_sum + logits
            if return_feats:
                fused_feat = feat_dict["fused"]
                feat_sum = fused_feat if feat_sum is None else (feat_sum + fused_feat)

        logits_avg = logits_sum / float(max(1, tta_times))
        preds.extend(logits_avg.argmax(1).detach().cpu().numpy().tolist())
        gts.extend(batch["label"].detach().cpu().numpy().tolist())

        if return_feats and feat_sum is not None:
            feats_all.append((feat_sum / float(max(1, tta_times))).detach().cpu().numpy())

    feat_array = None
    if return_feats and feats_all:
        feat_array = np.concatenate(feats_all, axis=0)
    return np.array(preds), np.array(gts), feat_array
