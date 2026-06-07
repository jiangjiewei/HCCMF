"""Grad-CAM visualization utility for HCCMF."""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import pandas as pd
import torch

from dataset import MultiModalDataset
from models.hccmf import HCCMF


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="../实验代码/模态配对结果.csv")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--teacher_ckpt", default=None)
    parser.add_argument("--out", default="gradcam_result.png")
    return parser.parse_args()


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    heatmap_uint8 = np.uint8(255 * heatmap)
    colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.5, colored, 0.5, 0)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = HCCMF(num_classes=5, teacher_ckpt=args.teacher_ckpt, dropout=0.0)
    state_dict = torch.load(args.ckpt, map_location="cpu")
    state_dict = {key: value.float() for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    dataset = MultiModalDataset(args.csv, [args.index], train=False, image_size=args.image_size)
    batch = dataset[0]
    input_tensor = batch["D"].unsqueeze(0).to(device)
    x_s = batch["S"].unsqueeze(0).to(device)
    x_f = batch["F"].unsqueeze(0).to(device)

    activations = {}
    gradients = {}

    def forward_hook(_, __, output):
        activations["value"] = output

    def backward_hook(_, grad_input, grad_output):
        gradients["value"] = grad_output[0]

    handle_forward = model.branch_D.register_forward_hook(forward_hook)
    handle_backward = model.branch_D.register_full_backward_hook(backward_hook)

    logits, _, _ = model(input_tensor, x_s, x_f)
    pred_class = logits.argmax(dim=1)
    score = logits[:, pred_class.item()].sum()
    model.zero_grad()
    score.backward()

    acts = activations["value"]
    grads = gradients["value"]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * acts).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)
    cam = torch.nn.functional.interpolate(cam, size=(args.image_size, args.image_size), mode="bilinear", align_corners=False)
    cam = cam.squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    df = pd.read_csv(args.csv)
    diffuse_col = next(col for col in ["diffuse", "diffuse_path", "D", "img_D"] if col in df.columns)
    image = cv2.imread(str(df.iloc[args.index][diffuse_col]))
    image = cv2.resize(image, (args.image_size, args.image_size))
    result = overlay_heatmap(image, cam)
    cv2.imwrite(args.out, result)

    handle_forward.remove()
    handle_backward.remove()
    print(f"Grad-CAM saved to: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
