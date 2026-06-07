# HCCMF

# Introduction

This repository contains the source code for HCCMF.

HCCMF is designed for fine-grained keratitis diagnosis using three slit-lamp imaging modalities, including diffuse illumination, slit illumination, and fluorescein staining images. The framework consists of multimodal feature extraction, cross-modal attention-based feature fusion, and hierarchical cascade diagnosis.

# Prerequisites

- Ubuntu 18.04 / Windows 10
- Python 3.8
- PyTorch 1.12.0
- torchvision 0.13.0
- CUDA 11.3

Other packages are as follows:

- numpy
- scipy
- scikit-learn
- opencv-python
- matplotlib
- pandas
- tqdm
- Pillow

# Dataset

The dataset used in this study consists of multimodal slit-lamp images for keratitis diagnosis, including:

- diffuse illumination images
- slit illumination images
- fluorescein staining images

The dataset involves five categories:

- bacterial keratitis (BK)
- fungal keratitis (FK)
- viral keratitis (VK)
- non-infectious keratitis (NIK)
- normal cornea

Due to privacy and ethical restrictions, the dataset is not publicly available.

The CSV manifest used in this project is `模态配对结果.csv`, which should contain:

- `patient_id`
- `diffuse`
- `slit`
- `fluorescein`
- `class` or `label`

# Project Structure

```text
HCCMF/
|- train.py
|- test.py
|- losses.py
|- dataset.py
|- transforms.py
|- engine.py
|- metrics.py
|- gradcam.py
|- utils.py
|- README.md
`- models/
   |- hccmf.py
   |- cma.py
   `- backbone.py
```

# Usage

```bash
python train.py --task 5cls --csv ../实验代码/模态配对结果.csv --out outputs_hccmf
```

```bash
python test.py --mode single --csv ../实验代码/模态配对结果.csv --run_dir outputs_hccmf
```

```bash
python test.py --mode cascade --csv ../实验代码/模态配对结果.csv --dir_stage1 outputs_stage1 --dir_stage2 outputs_stage2
```

```bash
python gradcam.py --csv ../实验代码/模态配对结果.csv --ckpt outputs_hccmf/fold0/best_state_dict_fp16.pth --index 0
```

# Notes

- This repository provides the core implementation of the HCCMF framework.
- The dataset is not included in this repository.
- The training script supports three tasks: `5cls`, `stage1`, and `stage2`.
- If transferred DenseNet121 weights from a previous DeepIK model are used, pass the checkpoint path through `--teacher_ckpt`.

# Contact

Please feel free to contact us for any questions or comments: Jiewei Jiang, E-mail: [jiangjw924@126.com](mailto:jiangjw924@126.com) or BaiYifan, E-mail: [2524047634@qq.com](mailto:2524047634@qq.com).
