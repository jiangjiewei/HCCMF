"""Metrics used by HCCMF experiments."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def evaluate_preds(preds: np.ndarray, gts: np.ndarray, num_classes: int) -> tuple[float, float, np.ndarray, dict[str, Any]]:
    labels = list(range(num_classes))
    acc = accuracy_score(gts, preds)
    macro_f1 = f1_score(gts, preds, average="macro")
    cm = confusion_matrix(gts, preds, labels=labels)
    report = classification_report(gts, preds, labels=labels, output_dict=True, zero_division=0)
    return float(acc), float(macro_f1), cm, report
