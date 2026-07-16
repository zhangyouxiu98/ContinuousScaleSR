---
name: vqvae-checkpoint-paths
description: Which configs use which VQ-VAE checkpoint (original vs finetuned)
metadata:
  type: project
---

Currently only `config_continuous_sr.yaml` uses the finetuned VQ-VAE at `checkpoints/vqgan_finetune/vq-f4-finetuned_best.ckpt`. All other SR configs still point to the original `models/first_stage_models/model.ckpt`.

**Why:** User is testing the finetuned VQ-VAE with continuous-scale SR before rolling it out to all configs.
**How to apply:** When user wants to switch other configs to the finetuned VQ-VAE, update `first_stage_config.params.ckpt_path` in each config file.
