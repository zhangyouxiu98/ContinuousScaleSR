"""
Continuous-Scale SR Inference Script.

Supports arbitrary scale ∈ [2.0, 4.0] at inference time.
The same model handles 2x, 2.5x, 3.2x, 4x, etc. — no separate models needed.

Usage:
    # Single scale
    python scripts/infer_continuous_sr.py \
        --config configs/bsr_sr/config_continuous_sr.yaml \
        --ckpt logs/.../checkpoints/xxx.ckpt \
        --init-img E:/zjl/SR/LDM-SRtuning-main/img_test \
        --scale 2.5 --outdir outputs/sr_x2.5

    # Scale sweep
    python scripts/infer_continuous_sr.py \
        --config configs/bsr_sr/config_continuous_sr.yaml \
        --ckpt logs/.../checkpoints/xxx.ckpt \
        --init-img E:/zjl/SR/LDM-SRtuning-main/img_test \
        --scale 2.0 4.0 0.25 --outdir outputs/sr_sweep
        (evaluates 2.0, 2.25, 2.5, ..., 4.0)
"""
import argparse, os, math, time
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm
from pytorch_lightning import seed_everything

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler


def load_model(config, ckpt):
    print(f"Loading {ckpt}...")
    pl_sd = torch.load(ckpt, map_location="cpu")
    if "global_step" in pl_sd:
        print(f"  Global Step: {pl_sd['global_step']}")
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(pl_sd["state_dict"], strict=False)
    if len(m) > 0:
        print(f"  Missing: {len(m)} keys (expected: encoder + scale_emb)")
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device).eval()
    return model


def load_img(path):
    img = Image.open(path).convert("RGB")
    img = np.array(img).astype(np.float32) / 255.0
    img = torch.from_numpy(img).unsqueeze(0).permute(0, 3, 1, 2)
    return 2.0 * img - 1.0


def tensor_to_img(t):
    t = torch.clamp((t + 1.0) / 2.0, 0, 1)
    t = (t[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(t)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--init-img", type=str, required=True,
                        help="Input image or directory")
    parser.add_argument("--outdir", type=str, default="outputs/continuous_sr")
    parser.add_argument("--scale", type=float, nargs='+', default=[2.5],
                        help="Scale(s). 1 val: single. 3 vals: start stop step.")
    parser.add_argument("--ddim_steps", type=int, default=200)
    parser.add_argument("--ddim_eta", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--color_fix", action="store_true",
                        help="AdaIN color correction")
    opt = parser.parse_args()

    seed_everything(opt.seed)
    config = OmegaConf.load(opt.config)
    model = load_model(config, opt.ckpt)
    device = next(model.parameters()).device

    # Parse scales
    if len(opt.scale) == 3:
        s_start, s_stop, s_step = opt.scale
        scales = [round(s_start + i * s_step, 3)
                  for i in range(int((s_stop - s_start) / s_step) + 1)]
    else:
        scales = opt.scale

    # Collect input images
    in_path = opt.init_img
    if os.path.isdir(in_path):
        img_files = sorted([f for f in os.listdir(in_path)
                            if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))])
        img_paths = [os.path.join(in_path, f) for f in img_files]
    else:
        img_paths = [in_path]

    print(f"Scales: {scales}")
    print(f"Images: {len(img_paths)}")

    sampler = DDIMSampler(model)
    # Use max scale steps since latent shape varies per scale — remake schedule per scale
    # (DDIMSampler.sample handles variable shapes internally)

    with torch.no_grad():
        with model.ema_scope():
            for scale in scales:
                out_scale_dir = os.path.join(opt.outdir, f"x{scale:.2f}")
                os.makedirs(out_scale_dir, exist_ok=True)

                sampler.make_schedule(ddim_num_steps=opt.ddim_steps,
                                     ddim_eta=opt.ddim_eta, verbose=False)

                for img_path in tqdm(img_paths, desc=f"x{scale:.2f}"):
                    basename = os.path.splitext(os.path.basename(img_path))[0]
                    hr = load_img(img_path).to(device)
                    _, _, H, W = hr.shape

                    # Generate LR at target scale
                    lr_h, lr_w = int(round(H / scale)), int(round(W / scale))
                    lr = torch.nn.functional.interpolate(
                        hr, size=(lr_h, lr_w), mode='bicubic', antialias=True)

                    # Encode conditioning (same as training forward)
                    lr_feat = model.cond_stage_model(lr)
                    scale_t = torch.tensor([scale]).to(device)
                    scale_map = model.scale_embedding(scale_t)
                    cond = torch.cat([lr_feat, scale_map], dim=1)

                    # Latent shape: HR / 4
                    latent_h, latent_w = H // 4, W // 4
                    shape = (3, latent_h, latent_w)

                    # Resize conditioning to match latent spatial size
                    if cond.shape[2:] != (latent_h, latent_w):
                        cond = torch.nn.functional.interpolate(
                            cond, size=(latent_h, latent_w), mode='bilinear', align_corners=False)

                    samples, _ = sampler.sample(
                        opt.ddim_steps, 1, shape, cond,
                        eta=opt.ddim_eta, verbose=False,
                    )

                    sr = model.decode_first_stage(samples)

                    if opt.color_fix:
                        lr_up = torch.nn.functional.interpolate(
                            lr, size=(H, W), mode='bicubic')
                        sr = adaptive_instance_normalization(sr, lr_up)

                    sr_img = tensor_to_img(sr)
                    sr_img.save(os.path.join(out_scale_dir, f"{basename}.png"))

    print(f"\nDone. Results: {opt.outdir}")


def adaptive_instance_normalization(content, style):
    """AdaIN color correction."""
    def calc_mean_std(feat, eps=1e-5):
        b, c = feat.size()[:2]
        feat_var = feat.view(b, c, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(b, c, 1, 1)
        feat_mean = feat.view(b, c, -1).mean(dim=2).view(b, c, 1, 1)
        return feat_mean, feat_std

    style_mean, style_std = calc_mean_std(style)
    content_mean, content_std = calc_mean_std(content)
    return (content - content_mean) / content_std * style_std + style_mean


if __name__ == "__main__":
    main()
