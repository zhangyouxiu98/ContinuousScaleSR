"""
Compare 3 fine-tuned SR models using real paired test sets.

Test data:
  - data_2/test/HR + data_2/test/LR  →  2x model + Continuous @ 2.0x
  - data_4/test/HR + data_4/test/LR  →  4x model + Continuous @ 4.0x

Metrics: PSNR, SSIM, LPIPS

Usage:
  python scripts/eval_compare_models.py
  python scripts/eval_compare_models.py --num_samples 20 --ddim_steps 50   # quick
"""
import sys, os, argparse
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from basicsr.metrics import calculate_niqe


# ===========================================================================
#  Metrics
# ===========================================================================

def compute_psnr(pred, gt):
    mse = F.mse_loss(pred, gt)
    return float('inf') if mse == 0 else 20 * torch.log10(1.0 / torch.sqrt(mse)).item()


def compute_ssim(pred, gt, window_size=11):
    """SSIM on luminance channel only."""
    if pred.shape[1] == 3:
        pred_y = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
        gt_y   = 0.299 * gt[:, 0:1] + 0.587 * gt[:, 1:2] + 0.114 * gt[:, 2:3]
        pred, gt = pred_y, gt_y

    mu1 = F.avg_pool2d(pred, window_size, 1, 0)
    mu2 = F.avg_pool2d(gt,   window_size, 1, 0)
    mu1_sq, mu2_sq = mu1.pow(2), mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.avg_pool2d(pred * pred, window_size, 1, 0) - mu1_sq
    sigma2_sq = F.avg_pool2d(gt * gt,       window_size, 1, 0) - mu2_sq
    sigma12   = F.avg_pool2d(pred * gt,     window_size, 1, 0) - mu1_mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()


try:
    import lpips
    _lpips_fn = lpips.LPIPS(net='alex').cuda()
    HAS_LPIPS = True
except ImportError:
    _lpips_fn = None
    HAS_LPIPS = False


# ===========================================================================
#  Model loaders
# ===========================================================================

def load_model(config_path, ckpt_path, vqvae_ckpt=None):
    config = OmegaConf.load(config_path)
    if vqvae_ckpt:
        config.model.params.first_stage_config.params.ckpt_path = vqvae_ckpt
    sd = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    model = instantiate_from_config(config.model)
    model.load_state_dict(sd, strict=False)
    model.cuda().eval()
    return model


# ===========================================================================
#  Inference — one image at a time (B=1)
# ===========================================================================

@torch.no_grad()
def infer_standard(model, lr_01):
    """Standard SR model (2x or 4x paired).

    lr_01: (1, 3, H, W) in [0,1]
    Returns: (1, 3, 512, 512) in [0,1]
    """
    sampler = DDIMSampler(model)
    shape = (model.channels, model.image_size, model.image_size)  # (3, 128, 128)

    # Normalize to [-1,1] then get_learned_conditioning
    cond = model.get_learned_conditioning((lr_01 * 2 - 1).cuda())
    samples, _ = sampler.sample(200, 1, shape, cond, verbose=False, eta=1.0)
    sr = model.decode_first_stage(samples)
    sr = (sr + 1.0) / 2.0
    return torch.clamp(sr, 0, 1)


@torch.no_grad()
def infer_continuous(model, lr_01, scale_val):
    """Continuous-scale SR model.

    lr_01: (1, 3, H, W) in [0,1] — variable size
    scale_val: float, e.g. 2.0 or 4.0
    Returns: (1, 3, 512, 512) in [0,1]
    """
    sampler = DDIMSampler(model)
    shape = (model.channels, model.image_size, model.image_size)

    # AdaptiveLREncoder — forward pass with gradients disabled
    feat = model.cond_stage_model(lr_01.cuda())  # (1, 3, 128, 128)

    # Scale embedding
    if model.scale_embedding is not None:
        scale_t = torch.tensor([scale_val], device=feat.device, dtype=torch.float32)
        scale_map = model.scale_embedding(scale_t)  # (1, 1, 128, 128)
        cond = torch.cat([feat, scale_map], dim=1)  # (1, 4, 128, 128)
    else:
        cond = feat

    samples, _ = sampler.sample(200, 1, shape, cond, verbose=False, eta=1.0)
    sr = model.decode_first_stage(samples)
    sr = (sr + 1.0) / 2.0
    return torch.clamp(sr, 0, 1)


# ===========================================================================
#  Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ddim_steps", type=int, default=200)
    parser.add_argument("--num_samples", type=int, default=0,
                        help="Limit test images (0 = use all)")
    parser.add_argument("--outdir", type=str, default="outputs/eval_compare_real")
    parser.add_argument("--save_images", action="store_true", default=True,
                        help="Save SR output images (default: True)")
    parser.add_argument("--save_inputs", action="store_true", default=False,
                        help="Also save LR input and GT for comparison")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    # ── Model definitions ──
    # Finetuned VQ-VAE
    VQ_FINETUNED = "checkpoints/vqgan_finetune/vq-f4-finetuned_best.ckpt"
    VQ_ORIGINAL   = "models/first_stage_models/model.ckpt"

    MODELS = [
        # ── Finetuned VQ-VAE ──
        {
            "name": "2x-FT-VQ",
            "config": "configs/bsr_sr/config_sr_finetune_2x_paired.yaml",
            "ckpt": "logs/2026-06-08T10-22-32_config_sr_finetune_2x_paired_FT-VQ/checkpoints/epoch=000143.ckpt",
            "type": "standard",
            "test_hr": "E:/zjl/SR/data_2/test/HR",
            "test_lr": "E:/zjl/SR/data_2/test/LR",
            "scale": 2.0,
            "vqvae": VQ_FINETUNED,
        },
        {
            "name": "Continuous-FT-VQ",
            "config": "configs/bsr_sr/config_continuous_sr.yaml",
            "ckpt": "logs/2026-06-07T09-43-09_config_continuous_sr_FT-VQ/checkpoints/epoch=000142.ckpt",
            "type": "continuous",
            "vqvae": VQ_FINETUNED,
            "test_sets": [
                {"hr": "E:/zjl/SR/data_2/test/HR", "lr": "E:/zjl/SR/data_2/test/LR", "scale": 2.0},
                {"hr": "E:/zjl/SR/data_4/test/HR", "lr": None, "scale": 2.5},
                {"hr": "E:/zjl/SR/data_4/test/HR", "lr": None, "scale": 3.0},
                {"hr": "E:/zjl/SR/data_4/test/HR", "lr": None, "scale": 3.5},
                {"hr": "E:/zjl/SR/data_4/test/HR", "lr": "E:/zjl/SR/data_4/test/LR", "scale": 4.0},
            ],
        },
        {
            "name": "4x-FT-VQ",
            "config": "configs/bsr_sr/config_sr_finetune_4x_paired.yaml",
            "ckpt": "logs/2026-06-10T00-16-18_config_sr_finetune_4x_paired_FT-VQ/checkpoints/epoch=000143.ckpt",
            "type": "standard",
            "test_hr": "E:/zjl/SR/data_4/test/HR",
            "test_lr": "E:/zjl/SR/data_4/test/LR",
            "scale": 4.0,
            "vqvae": VQ_FINETUNED,
        },
        # ── Original VQ-VAE ──
        {
            "name": "2x-Ori-VQ",
            "config": "configs/bsr_sr/config_sr_finetune_2x_paired.yaml",
            "ckpt": "logs/2026-06-03T00-38-44_config_sr_finetune_2x_paired_Ori-VQ/checkpoints/epoch=000133.ckpt",
            "type": "standard",
            "test_hr": "E:/zjl/SR/data_2/test/HR",
            "test_lr": "E:/zjl/SR/data_2/test/LR",
            "scale": 2.0,
            "vqvae": VQ_ORIGINAL,
        },
        {
            "name": "Continuous-Ori-VQ",
            "config": "configs/bsr_sr/config_continuous_sr.yaml",
            "ckpt": "logs/2026-06-03T23-29-49_config_continuous_sr_Ori-VQ/checkpoints/epoch=000136.ckpt",
            "type": "continuous",
            "vqvae": VQ_ORIGINAL,
            "test_sets": [
                {"hr": "E:/zjl/SR/data_2/test/HR", "lr": "E:/zjl/SR/data_2/test/LR", "scale": 2.0},
                {"hr": "E:/zjl/SR/data_4/test/HR", "lr": None, "scale": 2.5},
                {"hr": "E:/zjl/SR/data_4/test/HR", "lr": None, "scale": 3.0},
                {"hr": "E:/zjl/SR/data_4/test/HR", "lr": None, "scale": 3.5},
                {"hr": "E:/zjl/SR/data_4/test/HR", "lr": "E:/zjl/SR/data_4/test/LR", "scale": 4.0},
            ],
        },
        {
            "name": "4x-Ori-VQ",
            "config": "configs/bsr_sr/config_sr_finetune_4x_paired.yaml",
            "ckpt": "logs/2026-06-02T04-12-09_config_sr_finetune_4x_paired_Ori-VQ/checkpoints/epoch=000128.ckpt",
            "type": "standard",
            "test_hr": "E:/zjl/SR/data_4/test/HR",
            "test_lr": "E:/zjl/SR/data_4/test/LR",
            "scale": 4.0,
            "vqvae": VQ_ORIGINAL,
        },
    ]

    results = {}

    for mcfg in MODELS:
        print(f"\n{'='*60}")
        print(f"Loading: {mcfg['name']} ({mcfg['type']})")
        print(f"{'='*60}")

        model = load_model(mcfg["config"], mcfg["ckpt"], vqvae_ckpt=mcfg.get("vqvae"))
        torch.cuda.empty_cache()

        # Resolve test configs
        if mcfg["type"] == "continuous":
            test_sets = mcfg["test_sets"]
        else:
            test_sets = [{"hr": mcfg["test_hr"], "lr": mcfg["test_lr"], "scale": mcfg["scale"]}]

        for ts in test_sets:
            scale = ts["scale"]
            label = f"{mcfg['name']} @ {scale:.1f}x"
            print(f"\n  --- {label} ---")

            # Load paired file list
            hr_dir = Path(ts["hr"])
            lr_dir = Path(ts["lr"]) if ts.get("lr") else None
            paired = sorted(hr_dir.glob("*.jpg")) + sorted(hr_dir.glob("*.png"))
            paired = [p.name for p in paired]
            if args.num_samples > 0:
                paired = paired[:args.num_samples]
            lr_mode = "real" if lr_dir else f"bicubic @ {scale:.1f}x"
            print(f"  {len(paired)} images, LR: {lr_mode}")

            psnr_list, ssim_list = [], []
            niqe_list = []
            lpips_list = [] if HAS_LPIPS else None

            for fname in tqdm(paired, desc=f"  Infer {scale:.1f}x"):
                hr_path = hr_dir / fname

                # Load HR → [0,1] float tensor
                hr_img = np.array(Image.open(hr_path).convert("RGB")).astype(np.float32) / 255.0
                hr = torch.from_numpy(hr_img).permute(2, 0, 1).unsqueeze(0).cuda()  # (1,3,512,512)

                if lr_dir:
                    # Use real pre-computed LR
                    lr_path = lr_dir / fname
                    if not lr_path.exists():
                        continue
                    lr_img = np.array(Image.open(lr_path).convert("RGB")).astype(np.float32) / 255.0
                    lr = torch.from_numpy(lr_img).permute(2, 0, 1).unsqueeze(0)
                else:
                    # Online bicubic downsample from HR
                    lr_h = int(512 / scale)
                    lr = F.interpolate(hr, size=(lr_h, lr_h), mode='bicubic', align_corners=False).cpu()

                try:
                    if mcfg["type"] == "continuous":
                        sr = infer_continuous(model, lr, scale)
                    else:
                        sr = infer_standard(model, lr)

                    psnr_list.append(compute_psnr(sr, hr))
                    ssim_list.append(compute_ssim(sr, hr))
                    niqe_list.append(
                        calculate_niqe(
                            (sr[0].cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8),
                            0, input_order='HWC', convert_to='y'))
                    if HAS_LPIPS:
                        lpips_list.append(_lpips_fn(sr, hr).item())

                    # Save SR output image
                    if args.save_images:
                        safe_label = label.replace(" ", "_").replace("@", "at").replace(".", "p")
                        out_dir = os.path.join(args.outdir, "images", safe_label)
                        os.makedirs(out_dir, exist_ok=True)
                        sr_np = (sr[0].cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
                        Image.fromarray(sr_np).save(os.path.join(out_dir, fname))
                        # Optionally save LR + GT
                        if args.save_inputs:
                            lr_np = (lr[0].cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
                            Image.fromarray(lr_np).save(os.path.join(out_dir, f"{Path(fname).stem}_LR.png"))
                            gt_np = (hr[0].cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
                            Image.fromarray(gt_np).save(os.path.join(out_dir, f"{Path(fname).stem}_GT.png"))

                except Exception as e:
                    print(f"    Error on {fname}: {e}")
                    continue

            if not psnr_list:
                print(f"  WARNING: No successful inferences for {label}")
                continue

            psnr_mean = np.mean(psnr_list)
            ssim_mean = np.mean(ssim_list)
            niqe_mean = np.mean(niqe_list)
            print(f"  => PSNR={psnr_mean:.2f}  SSIM={ssim_mean:.4f}  NIQE={niqe_mean:.2f}", end="")
            if HAS_LPIPS:
                lpips_mean = np.mean(lpips_list)
                print(f"  LPIPS={lpips_mean:.4f}")
            else:
                print()

            results[label] = {
                "PSNR": round(psnr_mean, 2),
                "SSIM": round(ssim_mean, 4),
                "NIQE": round(niqe_mean, 2),
            }
            if HAS_LPIPS:
                results[label]["LPIPS"] = round(lpips_mean, 4)

    # ── Print final table ──
    print(f"\n{'='*80}")
    print("FINAL RESULTS (real paired test sets)")
    print(f"{'='*80}")
    header = f"{'Model':<28} {'PSNR':>7} {'SSIM':>7} {'NIQE':>7}"
    if HAS_LPIPS:
        header += f" {'LPIPS':>7}"
    print(header)
    print("-" * len(header))

    for name, m in results.items():
        line = f"{name:<28} {m['PSNR']:>7.2f} {m['SSIM']:>7.4f} {m['NIQE']:>7.2f}"
        if HAS_LPIPS:
            line += f" {m['LPIPS']:>7.4f}"
        print(line)

    # Save
    result_path = os.path.join(args.outdir, "results.txt")
    with open(result_path, "w") as f:
        f.write(header + "\n" + "-" * len(header) + "\n")
        for name, m in results.items():
            line = f"{name:<28} {m['PSNR']:>7.2f} {m['SSIM']:>7.4f} {m['NIQE']:>7.2f}"
            if HAS_LPIPS:
                line += f" {m['LPIPS']:>7.4f}"
            f.write(line + "\n")
    print(f"\nSaved to {result_path}")


if __name__ == "__main__":
    main()
