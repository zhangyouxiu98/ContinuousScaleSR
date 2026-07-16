# Disease-Aware Continuous-Scale Latent Diffusion Super-Resolution

[![Python 3.8](https://img.shields.io/badge/python-3.8-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 1.7](https://img.shields.io/badge/pytorch-1.7-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Single-model continuous-scale super-resolution (2x-4x) with disease-aware training for UAV-based rice disease monitoring.**

Built on [StableSR](https://github.com/IceClear/StableSR) and [latent-diffusion](https://github.com/CompVis/latent-diffusion).

---

## Key Features

| Feature | Description | Inference Overhead |
|---|---|---|
| **Continuous-Scale SR** | One model covers scale in [2.0, 4.0] - no separate 2x/3x/4x models needed | 0 |
| **Disease-Weighted Loss** | Mask-guided MSE focuses reconstruction on disease regions | 0 |
| **Boundary Preservation** | Sobel edge loss preserves lesion boundaries and leaf vein texture | Training only |

> **Core design principle**: Disease masks only affect the loss function, never the model architecture. Inference requires no mask - zero extra cost.

---

## Architecture

```
HR Image (512x512)
    |
    +-->  VQ-VAE Encoder (frozen)  -->  HR Latent z (3, 128, 128)
    |
    +-->  Online Degradation (scale S ~ U(2,4))  -->  LR (512/S, 512/S)
              |
              +-->  Adaptive LR Encoder  -->  LR Feature (3, 128, 128)
              |
              +-->  Fourier Scale Embedding  -->  Scale Map (1, 128, 128)

    Concat: [Noisy z(3) + LR Feature(3) + Scale Map(1)]  ->  UNet(7ch, 128x128)
      |
      v
    DDIM Sampling  ->  Clean Latent  ->  VQ-VAE Decoder  ->  SR Image (512x512)
```

**UNet**: 113.6M params, `model_channels=160`, `channel_mult=[1,2,2,4]`, attention at 16x16 and 8x8.

### Two-Stage Training Pipeline

```
Stage 1: General Agricultural Fine-tuning
  Base: StableSR 4x checkpoint
  Data: UAV aerial images (no masks)
  Model: ContinuousScaleSR (UNet 7ch)
  Loss: L_diffusion

Stage 2: Disease-Aware Fine-tuning
  Base: Stage 1 checkpoint
  Data: Rice disease images + masks (4 classes)
  Model: DiseaseWeightedContinuousScaleSR (same architecture)
  Loss: L_diffusion + 0.1*L_edge + 0.5*L_disease
```

---

## Environment Setup

```bash
# Create conda environment
conda env create -f environment.yaml
conda activate ldm_ori

# Install editable packages
pip install -e git+https://github.com/CompVis/taming-transformers.git@master#egg=taming-transformers
pip install -e git+https://github.com/openai/CLIP.git@main#egg=clip
pip install -e .
```

**Requirements**: Python 3.8, PyTorch 1.7, CUDA 11.0, PyTorch Lightning 1.4.2, OmegaConf 2.1.1, OpenCV, einops.

---

## Training

### Stage 1: Continuous-Scale SR

```bash
# Continuous-scale model (2.0x-4.0x)
python main.py --base configs/bsr_sr/config_continuous_sr.yaml \
    -t --gpus 0, --train --scale_lr False
```

Other fixed-scale baselines:

```bash
# Fixed 4x (simple degradation)
python main.py --base configs/bsr_sr/config_sr_finetune_4x.yaml \
    -t --gpus 0, --train --scale_lr False

# Fixed 2x (paired data, trainable LR encoder)
python main.py --base configs/bsr_sr/config_sr_finetune_2x_paired.yaml \
    -t --gpus 0, --train --scale_lr False

# Fixed 4x (paired data)
python main.py --base configs/bsr_sr/config_sr_finetune_4x_paired.yaml \
    -t --gpus 0, --train --scale_lr False
```

### Stage 2: Disease-Aware Fine-tuning

```bash
python main.py --base configs/bsr_sr/config_disease_sr.yaml \
    -t --gpus 0, --train --scale_lr False
```

**Important**: Update dataset paths (`gt_path`, `gt_dir`, `mask_dir`) in the config YAML files to point to your data.

---

## Inference

### Continuous-scale SR (2.0x-4.0x)

```bash
# Single scale
python scripts/infer_continuous_sr.py \
    --config configs/bsr_sr/config_continuous_sr.yaml \
    --ckpt logs/best.ckpt \
    --init-img path/to/input \
    --scale 4.0 \
    --outdir outputs/sr_x4

# Scale sweep (2.0 to 4.0, step 0.25)
python scripts/infer_continuous_sr.py \
    --config configs/bsr_sr/config_continuous_sr.yaml \
    --ckpt logs/best.ckpt \
    --init-img path/to/input \
    --scale 2.0 4.0 0.25 \
    --outdir outputs/sr_sweep
```

Options: `--ddim_steps 200` (default), `--ddim_eta 1.0`, `--color_fix` (AdaIN color correction).

### Fixed-scale SR (4x)

```bash
python scripts/sr_val_ddim_realsr.py \
    --config configs/bsr_sr/config_sr_finetune.yaml \
    --ckpt CKPT_PATH \
    --outdir OUTPUT_PATH \
    --ddim_steps 200 \
    --init-img INPUT_PATH \
    --ddim_eta 1.0 \
    --color_fix
```

### Evaluation

```bash
# Scale generalization evaluation
python scripts/eval_scale_generalization.py \
    --config configs/bsr_sr/config_continuous_sr.yaml \
    --ckpt CKPT_PATH \
    --test-dir TEST_DIR \
    --outdir OUTPUT_DIR

# Multi-model comparison (PSNR/SSIM/LPIPS)
python scripts/eval_compare_models.py
```

### Offline LR Preprocessing

```bash
python scripts/preprocess_lr.py \
    --hr_dir path/to/HR \
    --lr_dir path/to/LR \
    --scale 4 \
    --blur_sigma 0.2 2.0 \
    --noise_sigma 1.0 15.0 \
    --jpeg_q 60 96
```

---

## Project Structure

```
├── configs/bsr_sr/                     # Training configs (6 YAML files)
│   ├── config_continuous_sr.yaml       # Stage 1: Continuous-scale SR
│   ├── config_disease_sr.yaml          # Stage 2: Disease-aware SR
│   ├── config_sr_finetune.yaml         # Fixed 4x (RealESRGAN degradation)
│   ├── config_sr_finetune_4x.yaml      # Fixed 4x (simple degradation)
│   ├── config_sr_finetune_2x_paired.yaml  # Fixed 2x (paired data)
│   └── config_sr_finetune_4x_paired.yaml  # Fixed 4x (paired data)
├── ldm/
│   ├── models/diffusion/
│   │   ├── ddpm.py                     # All model classes
│   │   └── ddim.py                     # DDIM sampler
│   ├── modules/encoders/
│   │   └── lr_encoder.py               # AdaptiveLREncoder, FourierScaleEmbedding, LRConvEncoder
│   ├── modules/diffusionmodules/
│   │   └── openaimodel.py              # UNetModel
│   ├── models/autoencoder.py           # VQ-VAE (first stage)
│   └── data/                           # Custom datasets
│       ├── continuous_sr_dataset.py    # ContinuousSRDataset
│       ├── disease_sr_dataset.py       # DiseaseSRDataset (HR + mask)
│       ├── simple.py                   # SimpleHRDataset
│       └── sr_dataset.py               # PairedSRDataset
├── basicsr/data/                       # BasicSR utilities (degradation, transforms)
├── scripts/                            # Inference & evaluation scripts
│   ├── infer_continuous_sr.py          # Continuous-scale inference
│   ├── sr_val_ddim_realsr.py           # Fixed-scale inference
│   ├── eval_scale_generalization.py    # Scale generalization eval
│   ├── eval_compare_models.py          # Multi-model comparison
│   ├── preprocess_lr.py                # Offline HR->LR degradation
│   └── finetune_vqgan_decoder.py       # VQ-VAE decoder domain adaptation
├── docs/
│   ├── experiment_plan.md              # Full experiment plan
│   └── results.md                      # Experimental results & tables
├── main.py                             # Training entry point
├── environment.yaml                    # Conda environment
└── CLAUDE.md                           # AI assistant guidance
```

---

## Pretrained Models

| Model | Link | Description |
|---|---|---|
| StableSR 4x (base) | [HuggingFace](https://huggingface.co/Iceclear/StableSR/resolve/main/ldmsr4x_finetune_119.ckpt) / [OpenXLab](https://download.openxlab.org.cn/models/Iceclear/StableSR/weight//ldmsr4x_finetune_119.ckpt) | Starting checkpoint for all training |
| VQ-VAE (original) | Download via `scripts/download_first_stages.sh` | Frozen first-stage encoder/decoder |
| VQ-VAE (finetuned) | `checkpoints/vqgan_finetune/` | Domain-adapted for UAV agricultural images |

Update checkpoint paths in config YAML files to match your local setup.

---

## Acknowledgement

This project is built on:

- [StableSR](https://github.com/IceClear/StableSR) - Diffusion-based blind super-resolution
- [latent-diffusion](https://github.com/CompVis/latent-diffusion) - High-resolution image synthesis
- [BasicSR](https://github.com/XPixelGroup/BasicSR) - Image restoration toolbox

## Citation

If you use this work, please cite:

```bibtex
@misc{disease-aware-continuous-ldm-sr,
  title   = {Disease-Aware Continuous-Scale Latent Diffusion Super-Resolution for UAV-based Rice Disease Monitoring},
  author  = {},
  year    = {2026},
}
```
