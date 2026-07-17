<div align="center">
<h1>DPNeXt: A Lightweight Multi-Scale Feature Fusion Framework for Efficient ViT-Based Multi-Task Dense Prediction</h1>

**Jehun Kang<sup>1</sup>, Jungha Wang<sup>1</sup>, Youngjun Hwang<sup>1</sup>, and David Hyunchul Shim<sup>1,†</sup>**

<div style="line-height: 1.1;"><sup>1</sup>School of Electrical Engineering, Korea Advanced Institute of Science and Technology (KAIST)<br><sup>†</sup>Corresponding author</div>

<p><a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv Preprint"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache 2.0 License"></a> <a href="https://huggingface.co/datasets/jehun0923/dpnext-cityscapes-pseudodepth"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-yellow" alt="Hugging Face Dataset"></a></p>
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
  - [NYUv2](#nyuv2)
- [Evaluation](#evaluation)
- [Demo](#demo)
  - [Video](#video)
  - [Pretrained Checkpoints](#pretrained-checkpoints)
- [Citation](#citation)
- [Acknowledgement](#acknowledgement)

# TODO

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

- [x] Release DPNeXt decoder code
- [ ] Release dataset preparation guides and pseudo-depth labels
- [ ] Release inference result videos
- [ ] Release pretrained checkpoints and inference code
- [ ] Release training code

# DPNeXt Decoder

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

The core DPNeXt decoder is implemented in [`model/DPNeXt/decoders/dpnext.py`](model/DPNeXt/decoders/dpnext.py). DPNeXt can replace a DPT-style decoder in VFM-based dense prediction pipelines when the encoder provides four BCHW feature maps and their channel metadata.

# News

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

- **26.06.17(Wed)** DPNeXt is accepted at IROS 2026!

# Installation

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

Installation instructions will be released soon.

# Dataset Preparation

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

Dataset preparation instructions will be released soon.

# Training

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

Training code and configurations will be released soon.

## Cityscapes

Coming soon.

## NYUv2

Coming soon.

# Evaluation

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

Evaluation code and instructions will be released soon.

# Demo

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

## Video

Demo videos will be released soon.

## Pretrained Checkpoints

Pretrained checkpoints will be released soon.

# Citation

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

The arXiv citation will be provided upon release.

# Acknowledgement

<hr style="height: 1px; border: 0; background-color: #d0d7de; margin: -16px 0 16px;">

This repository is built upon the following open-source projects:

- [M2H](https://github.com/UAV-Centre-ITC/M2H.git)
- [SwinMTL](https://github.com/PardisTaghavi/SwinMTL.git)
- [TaskPrompter](https://github.com/prismformore/Multi-Task-Transformer.git)
- [DINO-Foresight](https://github.com/Sta8is/DINO-Foresight.git)
- [PIDNet](https://github.com/XuJiacong/PIDNet.git)
- [DepthAnythingV2](https://github.com/DepthAnything/Depth-Anything-V2.git)
- [CREStereo](https://github.com/megvii-research/CREStereo.git)

This work was supported by the Technology Innovation Program (RS-2025-25453109, Development of advanced synthetic data collection and simulation technology for autonomous driving) funded by the Ministry of Trade, Industry and Energy (MOTIE, Korea).
