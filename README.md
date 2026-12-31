<div align="center">
<h1>DPNeXt: A Lightweight Multi-Scale Feature Fusion Framework for Efficient ViT-Based Multi-Task Dense Prediction</h1>

**Jehun Kang<sup>1</sup>, Jungha Wang<sup>1</sup>, Youngjun Hwang<sup>1</sup>, and David Hyunchul Shim<sup>1,†</sup>**

<div style="line-height: 1.1;"><sup>1</sup>School of Electrical Engineering, Korea Advanced Institute of Science and Technology (KAIST)<br><sup>†</sup>Corresponding author</div>

<p><a href="https://arxiv.org/abs/2607.16012"><img src="https://img.shields.io/badge/arXiv-2607.16012-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv Preprint"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache 2.0 License"></a> <a href="https://huggingface.co/datasets/jehun0923/dpnext-cityscapes-pseudodepth"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-yellow" alt="Hugging Face Dataset"></a> <a href="#video"><img src="https://img.shields.io/badge/IROS%202026-Demo-34699A" alt="IROS 2026 demo video"></a></p>
</div>

<img src="docs/Fig1_Overall_Architecture.png" width="100%" alt="Overview of the DPNeXt framework"/>

<br>

# Contents

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

- [Contents](#contents)
- [TODO](#todo)
- [DPNeXt Decoder](#dpnext-decoder)
- [News](#news)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
  - [Cityscapes](#cityscapes)
    - [DPNeXt-S](#dpnext-s)
    - [DPNeXt-B](#dpnext-b)
    - [DPT-DINOv2-S](#dpt-dinov2-s)
  - [NYUv2](#nyuv2)
    - [DPNeXt-S](#dpnext-s-1)
    - [DPNeXt-B](#dpnext-b-1)
- [Evaluation](#evaluation)
  - [Cityscapes Evaluation](#cityscapes-evaluation)
    - [DPNeXt-S](#dpnext-s-2)
    - [DPNeXt-B](#dpnext-b-2)
    - [DPT-DINOv2-S](#dpt-dinov2-s-1)
  - [NYUv2 Evaluation](#nyuv2-evaluation)
    - [DPNeXt-S](#dpnext-s-3)
    - [DPNeXt-B](#dpnext-b-3)
  - [Speed Benchmark](#speed-benchmark)
    - [DPNeXt-S](#dpnext-s-4)
    - [DPNeXt-B](#dpnext-b-4)
- [Demo](#demo)
  - [Video](#video)
  - [Pretrained Checkpoints](#pretrained-checkpoints)
- [Citation](#citation)
- [Acknowledgement](#acknowledgement)

# TODO
<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

- [x] Release DPNeXt decoder code
- [x] Release dataset preparation guides and [pseudo-depth labels](https://huggingface.co/datasets/jehun0923/dpnext-cityscapes-pseudodepth)
- [x] Release the [inference demo on Cityscapes and KITTI](#video)
- [x] Release [pretrained checkpoints](#pretrained-checkpoints) and [inference code](utils/test.py)
- [x] Release [training code](#training)

# DPNeXt Decoder

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

The core DPNeXt decoder is implemented in [`model/DPNeXt/decoders/dpnext.py`](model/DPNeXt/decoders/dpnext.py). DPNeXt can replace a DPT-style decoder in VFM-based dense prediction pipelines.

# News

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

- **26.06.17(Wed)** DPNeXt is accepted at IROS 2026!
- **26.07.17(Fri)** The [arXiv preprint](https://arxiv.org/abs/2607.16012) and GitHub repository are available.
- **26.12.31(Thu)** We released training and evaluation code, five [checkpoints](#pretrained-checkpoints), [Cityscapes pseudo-depth labels](https://huggingface.co/datasets/jehun0923/dpnext-cityscapes-pseudodepth) and the [IROS demo](#video).

# Installation

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

Create and activate the DPNeXt Conda environment:

```bash
conda create -n dpnext python=3.10 -y
conda activate dpnext
```

Install PyTorch and the required packages. The example uses CUDA 12.6. Choose a [PyTorch build](https://pytorch.org/get-started/locally/) that matches your GPU driver.

```bash
pip install "torch>=2.6" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install xformers --index-url https://download.pytorch.org/whl/cu126  # optional
pip install tensorboardX accelerate tqdm pandas opencv-python scipy pyyaml requests idna matplotlib huggingface_hub
pip install timm albumentations tensorboard torchmetrics thop
```

Configure Accelerate before training:

```bash
accelerate config
```

# Dataset Preparation

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

We use the **Cityscapes** and **NYUv2** datasets. Organize the dataset root as follows:

```text
<dataset_root>
├── CITYSCAPES
│   ├── leftImg8bit_trainvaltest
│   │   └── leftImg8bit
│   │       ├── train
│   │       ├── val
│   │       └── test
│   ├── gtFine_trainvaltest
│   │   └── gtFine
│   │       ├── train
│   │       ├── val
│   │       └── test
│   └── depth_trainvaltest
│       └── depth
│           ├── train
│           ├── val
│           └── test
└── NYUV2
    ├── images
    ├── depth
    ├── segmentation
    ├── edge
    └── normals
```

- For Cityscapes, download `leftImg8bit_trainvaltest` and `gtFine_trainvaltest` from the [official Cityscapes website](https://www.cityscapes-dataset.com/). We use pseudo-depth maps generated with CREStereo. Download the 5,000 precomputed 16-bit PNG maps (about 21 GB) from [Hugging Face](https://huggingface.co/datasets/jehun0923/dpnext-cityscapes-pseudodepth) into `CITYSCAPES/depth_trainvaltest`:

    ```bash
    DATASET_ROOT=/path/to/datasets
    hf download jehun0923/dpnext-cityscapes-pseudodepth \
      --repo-type dataset \
      --local-dir "$DATASET_ROOT/CITYSCAPES/depth_trainvaltest"
    ```

- Download the [NYUv2 dataset](https://drive.google.com/file/d/14EAEMXmd3zs2hIMY63UhHPSFPDAkiTzw/view?usp=sharing) and extract its contents under `<dataset_root>/NYUV2`.

- Copy the example base configuration:

    ```bash
    cp configs/example/base_options.py configs/base_options.py
    ```

    Then set `dataset_path` in `configs/base_options.py` to the actual dataset root (`<dataset_root>`).

- The split files used by the loaders are provided under [`dataset/cityscapes`](dataset/cityscapes) and [`dataset/nyuv2`](dataset/nyuv2).

# Training

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

We provide the training commands to reproduce DPNeXt-S, DPNeXt-B, and DPT-DINOv2-S on Cityscapes reported in Table 1, as well as DPNeXt-S and DPNeXt-B on NYUv2 reported in Table 2.

## Cityscapes

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

### DPNeXt-S

```bash
accelerate launch \
  main.py \
  --exp_name "cityscapes_dpnext-s" \
  --batch_size 8 \
  --base_lr 1e-3 \
  --workers 16 \
  --backbone "dinov2_vits14_reg" \
  --dataset "cityscapes" \
  --crop_size 518 518 \
  --val_freq 50 \
  --model_save_freq 50 \
  --epochs 400 \
  --warmup_ratio 0.05 \
  --mode "train" \
  --decoder "dpnext" \
  --w_seg 1.0 \
  --w_depth 1.0 \
  --w_boundary 50.0 \
  --w_normal 10.0
```

### DPNeXt-B

```bash
accelerate launch \
  main.py \
  --exp_name "cityscapes_dpnext-b" \
  --batch_size 8 \
  --base_lr 1e-3 \
  --workers 16 \
  --backbone "dinov2_vitb14_reg" \
  --dataset "cityscapes" \
  --crop_size 518 518 \
  --val_freq 50 \
  --model_save_freq 50 \
  --epochs 400 \
  --warmup_ratio 0.05 \
  --mode "train" \
  --decoder "dpnext" \
  --w_seg 1.0 \
  --w_depth 1.0 \
  --w_boundary 50.0 \
  --w_normal 10.0
```

### DPT-DINOv2-S

```bash
accelerate launch \
  main.py \
  --exp_name "dpt" \
  --batch_size 8 \
  --base_lr 1e-3 \
  --workers 16 \
  --backbone "dinov2_vits14_reg" \
  --dataset "cityscapes" \
  --crop_size 518 518 \
  --val_freq 50 \
  --model_save_freq 50 \
  --epochs 400 \
  --warmup_ratio 0.05 \
  --mode "train" \
  --decoder "dpt"
```

## NYUv2

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

### DPNeXt-S

```bash
accelerate launch \
  main.py \
  --exp_name "nyuv2_dpnext-s" \
  --batch_size 8 \
  --base_lr 1e-3 \
  --workers 8 \
  --backbone "dinov2_vits14_reg" \
  --dataset "nyuv2" \
  --crop_size 448 576 \
  --val_freq 50 \
  --model_save_freq 50 \
  --epochs 400 \
  --warmup_ratio 0.05 \
  --mode "train" \
  --decoder "dpnext" \
  --w_seg 1.5 \
  --w_depth 1.0 \
  --w_boundary 50.0 \
  --w_normal 10.0
```

### DPNeXt-B

```bash
accelerate launch \
  main.py \
  --exp_name "nyuv2_dpnext-b" \
  --batch_size 8 \
  --base_lr 1e-3 \
  --workers 8 \
  --backbone "dinov2_vitb14_reg" \
  --dataset "nyuv2" \
  --crop_size 448 576 \
  --val_freq 50 \
  --model_save_freq 50 \
  --epochs 400 \
  --warmup_ratio 0.05 \
  --mode "train" \
  --decoder "dpnext" \
  --w_seg 1.0 \
  --w_depth 1.5 \
  --w_boundary 50.0 \
  --w_normal 10.0
```

# Evaluation

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

Use the following commands to evaluate the models reported in Tables 1 and 2. Download the [pretrained checkpoints](#pretrained-checkpoints) first or supply a path to your own checkpoint. The `test` mode runs inference on the validation split and writes metrics and sample predictions to `log/test/`.

## Cityscapes Evaluation

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

### DPNeXt-S

```bash
accelerate launch \
  main.py \
  --exp_name "cityscapes_dpnexts_test" \
  --backbone "dinov2_vits14_reg" \
  --dataset "cityscapes" \
  --crop_size 518 518 \
  --mode "test" \
  --batch_size 1 \
  --checkpoint "checkpoints/cityscapes_dpnexts.ckpt"
```

### DPNeXt-B

```bash
accelerate launch \
  main.py \
  --exp_name "cityscapes_dpnextb_test" \
  --backbone "dinov2_vitb14_reg" \
  --dataset "cityscapes" \
  --crop_size 518 518 \
  --mode "test" \
  --batch_size 1 \
  --checkpoint "checkpoints/cityscapes_dpnextb.ckpt"
```

### DPT-DINOv2-S

```bash
accelerate launch \
  main.py \
  --exp_name "cityscapes_dpt_test" \
  --backbone "dinov2_vits14_reg" \
  --dataset "cityscapes" \
  --crop_size 518 518 \
  --mode "test" \
  --batch_size 1 \
  --checkpoint "checkpoints/dpt.ckpt" \
  --decoder "dpt"
```

## NYUv2 Evaluation

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

### DPNeXt-S

```bash
accelerate launch \
  main.py \
  --exp_name "nyuv2_dpnexts_test" \
  --backbone "dinov2_vits14_reg" \
  --dataset "nyuv2" \
  --crop_size 448 576 \
  --mode "test" \
  --batch_size 1 \
  --checkpoint "checkpoints/nyuv2_dpnexts.ckpt"
```

### DPNeXt-B

```bash
accelerate launch \
  main.py \
  --exp_name "nyuv2_dpnextb_test" \
  --backbone "dinov2_vitb14_reg" \
  --dataset "nyuv2" \
  --crop_size 448 576 \
  --mode "test" \
  --batch_size 1 \
  --checkpoint "checkpoints/nyuv2_dpnextb.ckpt"
```

## Speed Benchmark

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

Benchmark FPS, GFLOPs, and model parameters at a resolution of 224 × 224.

### DPNeXt-S

```bash
python main.py \
  --exp_name "nyuv2_dpnext-s_speed" \
  --backbone "dinov2_vits14_reg" \
  --dataset "nyuv2" \
  --crop_size 224 224 \
  --speed_resolution 224 224 \
  --mode "speed" \
  --batch_size 1 \
  --decoder "dpnext"
```

### DPNeXt-B

```bash
python main.py \
  --exp_name "nyuv2_dpnextb_speed" \
  --backbone "dinov2_vitb14_reg" \
  --dataset "nyuv2" \
  --crop_size 224 224 \
  --speed_resolution 224 224 \
  --mode "speed" \
  --batch_size 1 \
  --decoder "dpnext"
```

# Demo

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

## Video

[Download the IROS 2026 demo](https://raw.githubusercontent.com/kangjehun/DPNeXt/main/docs/DPNeXt_IROS_2026.mp4) · MP4 · 1080p · 2 min 7 s · 29.5 MB

The video introduces the DPNeXt architecture and shows predictions on [Cityscapes](https://www.cityscapes-dataset.com/) driving sequences and zero-shot inference on [KITTI](https://www.cvlibs.net/datasets/kitti/). Each example pairs the RGB input with depth estimates, semantic segmentation, a bird’s-eye view and a 3D reconstruction.

## Pretrained Checkpoints

Download the checkpoint you need from Hugging Face. Keep the filenames shown below to use the [evaluation commands](#evaluation). Only load checkpoints from trusted sources.

### [Cityscapes DPNeXt-S](https://huggingface.co/jehun0923/dpnext-cityscapes-small)

```bash
hf download jehun0923/dpnext-cityscapes-small cityscapes_dpnexts.ckpt \
  --local-dir checkpoints
```

### [Cityscapes DPNeXt-B](https://huggingface.co/jehun0923/dpnext-cityscapes-base)

```bash
hf download jehun0923/dpnext-cityscapes-base cityscapes_dpnextb.ckpt \
  --local-dir checkpoints
```

### [Cityscapes DPT-DINOv2-S](https://huggingface.co/jehun0923/dpnext-cityscapes-dpt)

```bash
hf download jehun0923/dpnext-cityscapes-dpt dpt.ckpt \
  --local-dir checkpoints
```

### [NYUv2 DPNeXt-S](https://huggingface.co/jehun0923/dpnext-nyuv2-small)

```bash
hf download jehun0923/dpnext-nyuv2-small nyuv2_dpnexts.ckpt \
  --local-dir checkpoints
```

### [NYUv2 DPNeXt-B](https://huggingface.co/jehun0923/dpnext-nyuv2-base)

```bash
hf download jehun0923/dpnext-nyuv2-base nyuv2_dpnextb.ckpt \
  --local-dir checkpoints
```

# Citation

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

```bibtex
@inproceedings{kang2026dpnext,
  title = {{DPNeXt}: A Lightweight Multi-Scale Feature Fusion Framework for Efficient {ViT}-Based Multi-Task Dense Prediction},
  author = {Kang, Jehun and Wang, Jungha and Hwang, Youngjun and Shim, David Hyunchul},
  booktitle = {2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year = {2026},
  url = {https://arxiv.org/abs/2607.16012}
}
```

# Acknowledgement

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

This repository builds on the following open-source projects.

- [DINOv2](https://github.com/facebookresearch/dinov2)
- [Cityscapes Scripts](https://github.com/mcordts/cityscapesScripts)
- [M2H](https://github.com/UAV-Centre-ITC/M2H.git)
- [SwinMTL](https://github.com/PardisTaghavi/SwinMTL.git)
- [TaskPrompter](https://github.com/prismformore/Multi-Task-Transformer.git)
- [DINO-Foresight](https://github.com/Sta8is/DINO-Foresight.git)
- [PIDNet](https://github.com/XuJiacong/PIDNet.git)
- [DepthAnythingV2](https://github.com/DepthAnything/Depth-Anything-V2.git)
- [CREStereo](https://github.com/megvii-research/CREStereo.git)

This work was supported by the Technology Innovation Program (RS-2025-25453109, Development of advanced synthetic data collection and simulation technology for autonomous driving) funded by the Ministry of Trade, Industry and Energy (MOTIE, Korea).

## License and third-party notices

The DPNeXt code uses the [Apache 2.0 license](LICENSE). The [Cityscapes terms](https://www.cityscapes-dataset.com/license/) apply to the Cityscapes data and derivatives, including the Cityscapes checkpoints and pseudo-depth labels. Use these resources for non-commercial purposes only.

<details>
<summary>MIT notices for Cityscapes Scripts, TaskPrompter and DINO-Foresight</summary>

- [cityscapesScripts](dataset/cityscapes/labels.py) — Copyright (c) [2022] [The Cityscapes Authors]
- [Multi-Task-Transformer](dataset/nyuv2/labels.py) — Copyright (c) 2023 Hanrong Ye
- [DINO-Foresight](model/DPNeXt/decoders/dpt.py) — Copyright (c) 2024 Stathis Karypidis

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
