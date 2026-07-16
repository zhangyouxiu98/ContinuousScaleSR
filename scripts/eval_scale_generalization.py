"""
Scale Generalization Evaluation for Continuous-Scale LDM-SR.

Tests the model on scale values it was NOT trained on,
proving that it learns a continuous scale space.

Usage:
    python scripts/eval_scale_generalization.py \
        --config configs/bsr_sr/config_continuous_sr.yaml \
        --ckpt logs/.../checkpoints/xxx.ckpt \
        --test-dir E:/zjl/SR/LDM-SRtuning-main/img_test \
        --outdir outputs/scale_gen_eval
"""
import argparse, os, json
import numpy as np
import torch
import torchvision
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm
from einops import rearrange
from pytorch_lightning import seed_everything

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler


def calc_psnr(img1, img2):
    """PSNR between two numpy arrays in [0, 255]."""
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return 100.0
    return 20 * np.log10(255.0 / np.sqrt(mse))


def calc_ssim(img1, img2):
    """SSIM between two numpy arrays in [0, 255]."""
    from skimage.metrics import structural_similarity as ssim
    return ssim(img1, img2, data_range=255, channel_axis=2)


def load_model_from_config(config, ckpt):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu")
    if "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")
    sd = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    if len(m) > 0:
        print(f"  Missing keys: {len(m)}")
    model.cuda()
    model.eval()
    return model


def load_img(path):
    image = Image.open(path).convert("RGB")
    image = np.array(image).astype(np.float32) / 255.0
    image = image[None].transpose(0, 3, 1, 2)
    image = torch.from_numpy(image)
    return 2. * image - 1.


def super_resolve(model, lr_tensor, scale, ddim_steps=200, ddim_eta=1.0):
    """Run SR inference at a specific scale."""
    device = next(model.parameters()).device
    lr_tensor = lr_tensor.to(device)

    lr_feat = model.cond_stage_model(lr_tensor)
    scale_t = torch.tensor([scale]).to(device)
    scale_map = model.scale_embedding(scale_t)
    cond = torch.cat([lr_feat, scale_map], dim=1)

    sampler = DDIMSampler(model)
    sampler.make_schedule(ddim_num_steps=ddim_steps, ddim_eta=ddim_eta, verbose=False)

    h, w = lr_tensor.shape[2:]
    latent_h = int(round(h * scale / 4))
    latent_w = int(round(w * scale / 4))

    samples, _ = sampler.sample(
        ddim_steps, 1,
        (3, latent_h, latent_w),
        cond, eta=ddim_eta, verbose=False,
    )
    hr = model.decode_first_stage(samples)
    hr = torch.clamp((hr + 1.0) / 2.0, min=0.0, max=1.0)
    return hr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--test-dir", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="outputs/scale_gen_eval")
    parser.add_argument("--ddim_steps", type=int, default=200)
    parser.add_argument("--ddim_eta", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input_size", type=int, default=512)
    opt = parser.parse_args()

    seed_everything(opt.seed)
    config = OmegaConf.load(opt.config)
    model = load_model_from_config(config, opt.ckpt)

    # unseen scales
    test_scales = [2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0]

    test_dir = opt.test_dir
    img_files = sorted([f for f in os.listdir(test_dir)
                        if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))])
    img_paths = [os.path.join(test_dir, f) for f in img_files]

    os.makedirs(opt.outdir, exist_ok=True)
    results = {"test_scales": test_scales, "images": []}

    print(f"Test images: {len(img_paths)}")
    print(f"Test scales: {test_scales}")

    transform_hr = torchvision.transforms.Resize(opt.input_size)

    with torch.no_grad():
        with model.ema_scope():
            for img_path in tqdm(img_paths, desc="Evaluating"):
                basename = os.path.splitext(os.path.basename(img_path))[0]
                hr_gt = load_img(img_path).cuda()
                hr_gt = transform_hr(hr_gt)

                img_result = {"name": basename, "scales": {}}

                for scale in test_scales:
                    lr_size = int(round(opt.input_size / scale))
                    lr = torch.nn.functional.interpolate(
                        hr_gt, size=(lr_size, lr_size),
                        mode='bicubic', antialias=True)

                    hr_sr = super_resolve(model, lr, scale,
                                          ddim_steps=opt.ddim_steps,
                                          ddim_eta=opt.ddim_eta)

                    hr_sr_resized = torch.nn.functional.interpolate(
                        hr_sr, size=(opt.input_size, opt.input_size),
                        mode='bicubic')

                    gt_np = (hr_gt[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                    sr_np = (hr_sr_resized[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

                    psnr = calc_psnr(sr_np, gt_np)
                    try:
                        ssim = calc_ssim(sr_np, gt_np)
                    except Exception:
                        ssim = float('nan')

                    img_result["scales"][str(scale)] = {
                        "psnr": round(psnr, 3),
                        "ssim": round(ssim, 4),
                    }

                    out_dir = os.path.join(opt.outdir, f"x{scale:.1f}")
                    os.makedirs(out_dir, exist_ok=True)
                    Image.fromarray(sr_np).save(os.path.join(out_dir, f"{basename}.png"))

                results["images"].append(img_result)

    # summary
    print("\n" + "=" * 60)
    print("Scale Generalization Results")
    print("=" * 60)
    print(f"{'Scale':<8} {'PSNR(dB)':<12} {'SSIM':<10}")
    print("-" * 30)

    summary = {}
    for scale in test_scales:
        psnrs = [img["scales"][str(scale)]["psnr"] for img in results["images"]]
        ssims = [img["scales"][str(scale)]["ssim"] for img in results["images"]]
        avg_psnr = np.mean(psnrs)
        avg_ssim = np.mean(ssims)
        summary[str(scale)] = {"psnr_avg": round(avg_psnr, 3), "ssim_avg": round(avg_ssim, 4)}
        tag = "" if scale in [2.0, 3.0, 4.0] else " (unseen)"
        print(f"x{scale:<6.1f} {avg_psnr:<12.3f} {avg_ssim:<10.4f}{tag}")

    results["summary"] = summary

    json_path = os.path.join(opt.outdir, "results.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {json_path}")


if __name__ == "__main__":
    main()
