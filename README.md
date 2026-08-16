# HNDiff: Haze-Noise Diffusion for Image Dehazing (ECCV 2026)
[![paper](https://img.shields.io/badge/arXiv-Paper-<COLOR>.svg)](https://arxiv.org/abs/2608.10995)
[![supplement](https://img.shields.io/badge/Supplementary-Material-red)](https://drive.google.com/file/d/1Niao4k5XL-4Vm9QuJYgPOa-Xsgv337Wy/view?usp=sharing)

<p align="center">
  <img src="assets/HNDiff_teaser.png" alt="Overview of the proposed HNDiff framework" width="100%">
</p>
<p align="center"><em>Overview of the proposed HNDiff framework.</em></p>

<p align="center">
  <img src="assets/HNDiff_viz.png" alt="Visual comparison of image dehazing results" width="100%">
</p>
<p align="center"><em>Visual comparison of image dehazing results. HNDiff produces clearer images with improved detail restoration.</em></p>

## Dataset Preparation

Prepare the datasets under a common dataset root (for example, `datasets/`) using one of the following directory structures.

### NH-HAZE, Dense-HAZE, O-HAZE, and RW2AH

These datasets follow the same structure as `RW2AH`:

```text
datasets/
└── <dataset-name>/             # NH-HAZE, Dense-HAZE, O-HAZE, or RW2AH
    ├── train/
    │   ├── clean/
    │   │   ├── <image-id>.png
    │   │   └── ...
    │   └── hazy/
    │       ├── <image-id>.png
    │       └── ...
    └── test/
        ├── clean/
        │   ├── <image-id>.png
        │   └── ...
        └── hazy/
            ├── <image-id>.png
            └── ...
```

Each hazy image must have a clean reference with the same filename in the corresponding split. For example:

```text
RW2AH/train/hazy/4-0011-05.png
RW2AH/train/clean/4-0011-05.png
```

### RESIDE Indoor and Outdoor

Both `reside-indoor` and `reside-outdoor` follow the RESIDE directory structure:

```text
datasets/
└── <dataset-name>/             # reside-indoor or reside-outdoor
    ├── train/
    │   ├── gt/
    │   │   ├── <image-id>.jpg
    │   │   └── ...
    │   └── hazy/
    │       ├── <image-id>_<atmospheric-light>_<beta>.jpg
    │       └── ...
    └── test/
        ├── gt/
        │   ├── <image-id>.png
        │   └── ...
        └── hazy/
            ├── <image-id>_<atmospheric-light>_<beta>.jpg
            └── ...
```

The prefix of each hazy image filename identifies its corresponding ground-truth image. A ground-truth image may therefore be paired with multiple hazy images. For example:

```text
reside-outdoor/train/hazy/0861_0.95_0.04.jpg
reside-outdoor/train/gt/0861.jpg
```

Image extensions may differ between dataset releases; preserve the original files while keeping the directory and pairing conventions above.

## Training

HNDiff is trained in three consecutive stages. The FocalNet implementation on RESIDE Indoor (ITS) is provided as a reference; other restoration backbones and datasets follow the same three-stage procedure.

Before starting, review all three training scripts and update their dataset, output, and pretrained-model paths for your local environment. In particular, configure `data_path` and `dir_path` in every script, then ensure that the checkpoint paths used by Stages 2 and 3 point to the outputs of the preceding stages. The default paths are examples only and should not be assumed to match your setup.

Run the scripts from the project root in the following order:

### Stage 1: Learn the restoration network and latent encoder

Stage 1 jointly trains the FocalNet restoration network and the clean-image latent encoder:

```bash
torchrun --standalone --nproc_per_node=1 src/FocalNet/train_stage1_its.py \
    --data_path /path/to/reside-indoor \
    --dir_path /path/to/experiments/FocalNet/reside-indoor/stage1
```

### Stage 2: Train the haze-conditioned diffusion network

Stage 2 trains the diffusion network to predict the latent representation from a hazy input. Set `model_le_path` to the latent-encoder checkpoint produced in Stage 1:

```bash
torchrun --standalone --nproc_per_node=1 src/FocalNet/train_stage2_its.py \
    --data_path /path/to/reside-indoor \
    --dir_path /path/to/experiments/FocalNet/reside-indoor/stage2 \
    --model_le_path /path/to/experiments/FocalNet/reside-indoor/stage1/best_dm_FocalNetPriorV5.pth
```

### Stage 3: Joint fine-tuning

Stage 3 initializes the restoration network from Stage 1 and the diffusion network from Stage 2, then jointly fine-tunes the complete dehazing model. Set `model_path` and `model_dm_path` to the corresponding checkpoints:

```bash
torchrun --standalone --nproc_per_node=1 src/FocalNet/train_stage3_its.py \
    --data_path /path/to/reside-indoor \
    --dir_path /path/to/experiments/FocalNet/reside-indoor/stage3 \
    --model_path /path/to/experiments/FocalNet/reside-indoor/stage1/best_FocalNetPriorV5.pth \
    --model_dm_path /path/to/experiments/FocalNet/reside-indoor/stage2/last_FocalNetPriorV5.pth
```

For multi-GPU training, change `--nproc_per_node` to the number of GPUs to use. When adapting the pipeline to another backbone or dataset, select the corresponding three training scripts and preserve the same Stage 1 → Stage 2 → Stage 3 checkpoint dependency.

## Testing

We provide dataset-specific evaluation scripts for all supported restoration backbones: **ConvIR**, **FocalNet**, and **SGDN**. Each model can be evaluated on **RESIDE Indoor (ITS)**, **RESIDE Outdoor (OTS)**, **NH-HAZE**, **Dense-HAZE**, **O-HAZE**, and **RW2AH**.

### Pretrained Models

Pretrained weights for every model–dataset combination are available from Google Drive:

> **Download:** [HNDiff Pretrained Models](https://drive.google.com/drive/folders/1FOXemD4AK2U71ADdBikSFGHD1q9A_FXq?usp=sharing)

After downloading the weights, place or extract them under `weights/`. Each experiment requires two checkpoints: the restoration network specified by `model_path` and the haze-conditioned diffusion network specified by `model_dm_path`. A recommended layout is:

```text
weights/
├── ConvIR/
│   └── <dataset>/
│       ├── <restoration-checkpoint>.pth
│       └── <diffusion-checkpoint>.pth
├── FocalNet/
│   └── <dataset>/
│       ├── <restoration-checkpoint>.pth
│       └── <diffusion-checkpoint>.pth
└── SGDN/
    └── <dataset>/
        ├── <restoration-checkpoint>.pth
        └── <diffusion-checkpoint>.pth
```

### Evaluation Scripts

Select the directory corresponding to the desired backbone and run its dataset-specific script:

| Dataset | ConvIR | FocalNet | SGDN |
| --- | --- | --- | --- |
| RESIDE Indoor (ITS) | `src/ConvIR/predict_its.py` | `src/FocalNet/predict_its.py` | `src/SGDN/predict_its.py` |
| RESIDE Outdoor (OTS) | `src/ConvIR/predict_ots.py` | `src/FocalNet/predict_ots.py` | `src/SGDN/predict_ots.py` |
| NH-HAZE | `src/ConvIR/predict_nhhaze.py` | `src/FocalNet/predict_nhhaze.py` | `src/SGDN/predict_nhhaze.py` |
| Dense-HAZE | `src/ConvIR/predict_densehaze.py` | `src/FocalNet/predict_densehaze.py` | `src/SGDN/predict_densehaze.py` |
| O-HAZE | `src/ConvIR/predict_ohaze.py` | `src/FocalNet/predict_ohaze.py` | `src/SGDN/predict_ohaze.py` |
| RW2AH | `src/ConvIR/predict_rw2ah.py` | `src/FocalNet/predict_rw2ah.py` | `src/SGDN/predict_rw2ah.py` |

Before evaluation, set the following paths either in the selected script or through its command-line arguments:

- `data_path`: root directory containing the prepared datasets (for example, `/path/to/datasets`).
- `dir_path`: directory in which restored images will be saved.
- `model_path`: checkpoint for the restoration network.
- `model_dm_path`: checkpoint for the haze-conditioned diffusion network.

For example, evaluate FocalNet on RESIDE Indoor as follows:

```bash
python src/FocalNet/predict_its.py \
    --data_path /path/to/datasets \
    --dir_path ./results/FocalNet/ITS \
    --model_path ./weights/FocalNet/reside-indoor/best_FocalNetPriorV5.pth \
    --model_dm_path ./weights/FocalNet/reside-indoor/best_dm_FocalNetPriorV5.pth
```

To evaluate another configuration, replace the script and checkpoint paths with the matching model–dataset pair from the table above. The evaluation script restores every image in the test split, saves the predictions under `dir_path`, and reports the average PSNR and SSIM scores.

## Quantitative Results

<p align="center">
  <img src="assets/HNDiff_results.png" alt="Quantitative comparison on benchmark dehazing datasets" width="100%">
</p>
<p align="center"><em>Quantitative comparison on six benchmark dehazing datasets. The best results are highlighted in bold.</em></p>

## Citation

If you find HNDiff useful in your research, please cite our paper:

```bibtex
@inproceedings{he2026hndiff,
  title     = {HNDiff: Haze-Noise Diffusion for Image Dehazing},
  author    = {He, Jin-Ting and Tsai, Fu-Jen and Peng, Yan-Tsung and Chen, Min-Hung and Lin, Chia-Wen and Lin, Yen-Yu},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```

## Related Low-Level Vision Works

You may also be interested in our previous work on low-level vision:

- **BlurDM: A Blur Diffusion Model for Image Deblurring** — *NeurIPS 2025* · [Paper](https://jin-ting-he.github.io/Blur-Diffusion-Model/)

- **Domain-adaptive Video Deblurring via Test-time Blurring** — *ECCV 2024* · [Paper](https://arxiv.org/abs/2407.09059)
