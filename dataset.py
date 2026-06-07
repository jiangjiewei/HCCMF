"""Dataset helpers for multimodal keratitis experiments."""

from __future__ import annotations

import os
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from transforms import build_transforms

CLASS_MAP = {letter: idx for idx, letter in enumerate(list("ABCDEFGHIJ"))}

TASK_MAPPINGS = {
    "5cls": (
        {"C": 0, "D": 1, "G": 1, "A": 2, "B": 2, "E": 3, "F": 3, "H": 3, "I": 3, "J": 4},
        ["BK", "FK", "VK", "NIK", "Normal"],
    ),
    "stage1": (
        {"C": 0, "D": 0, "G": 0, "A": 0, "B": 0, "E": 1, "F": 1, "H": 1, "I": 1, "J": 2},
        ["IK", "NIK", "Normal"],
    ),
    "stage2": (
        {"C": 0, "D": 1, "G": 1, "A": 2, "B": 2},
        ["BK", "FK", "VK"],
    ),
}


def _detect_column(df: pd.DataFrame, candidates: Iterable[str]) -> str:
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(f"Could not find any of these columns: {list(candidates)}")


def _ensure_initial_label(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if "initial" in data.columns:
        data["initial"] = data["initial"].astype(str).str.strip().str.upper().str[0]
        return data
    if "class" in data.columns:
        data["initial"] = data["class"].astype(str).str.strip().str.upper().str[0]
        return data
    if "label" in data.columns:
        inv_map = {value: key for key, value in CLASS_MAP.items()}
        data["initial"] = data["label"].apply(lambda x: inv_map.get(int(x), None))
        return data
    raise ValueError("CSV must contain one of: initial, class, or label.")


def prepare_task_dataframe(df: pd.DataFrame, task: str) -> tuple[pd.DataFrame, list[str]]:
    if task not in TASK_MAPPINGS:
        raise ValueError(f"Unsupported task: {task}")
    mapping, class_names = TASK_MAPPINGS[task]
    data = _ensure_initial_label(df)
    data = data[data["initial"].isin(mapping.keys())].copy()
    data["label"] = data["initial"].map(mapping).astype(int)
    return data.reset_index(drop=True), class_names


class MultiModalDataset(Dataset):
    """Load diffuse, slit, and fluorescein images from a CSV manifest."""

    def __init__(
        self,
        csv_path: str,
        indices: np.ndarray | list[int] | None = None,
        train: bool = False,
        image_size: int = 512,
    ) -> None:
        self.data = pd.read_csv(csv_path)
        if indices is not None:
            self.data = self.data.iloc[indices].reset_index(drop=True)
        self.train = train
        self.transform_d = build_transforms(train=train, image_size=image_size, modality="D")
        self.transform_s = build_transforms(train=train, image_size=image_size, modality="S")
        self.transform_f = build_transforms(train=train, image_size=image_size, modality="F")

        self.col_diffuse = _detect_column(self.data, ["diffuse", "diffuse_path", "D", "img_D"])
        self.col_slit = _detect_column(self.data, ["slit", "slit_path", "S", "img_S"])
        self.col_fluo = _detect_column(self.data, ["fluorescein", "fluorescein_path", "F", "img_F"])
        self.col_label = _detect_column(self.data, ["label"])

    def __len__(self) -> int:
        return len(self.data)

    def _load_rgb(self, path: str) -> Image.Image:
        return Image.open(path).convert("RGB")

    def _abs_path(self, path: str) -> str:
        path = str(path).strip()
        if not os.path.isabs(path):
            path = os.path.abspath(path)
        return path

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.data.iloc[index]
        img_d = self.transform_d(self._load_rgb(self._abs_path(row[self.col_diffuse])))
        img_s = self.transform_s(self._load_rgb(self._abs_path(row[self.col_slit])))
        img_f = self.transform_f(self._load_rgb(self._abs_path(row[self.col_fluo])))
        sample = {
            "D": img_d,
            "S": img_s,
            "F": img_f,
            "label": int(row[self.col_label]),
        }
        if "patient_id" in self.data.columns:
            sample["patient_id"] = str(row["patient_id"])
        return sample
