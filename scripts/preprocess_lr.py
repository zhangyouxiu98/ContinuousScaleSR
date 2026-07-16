
"""
Offline degradation: HR → Gaussian Blur → Downsample (4x) → Gaussian Noise → JPEG → LR

Reads HR images from a folder, applies the degradation pipeline,
and saves LR images to an output folder (mirroring the directory structure).

Why offline?
- Uses OpenCV JPEG (fast C implementation) instead of DiffJPEG (slow GPU simulation)
- Degradation done once, not repeated every epoch
- Training loads pre-computed HR/LR pairs via PairedImageDataset
"""

import argparse
import cv2
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm


def gaussian_blur(img, sigma):
    """Apply Gaussian blur with random sigma."""
    ksize = int(2 * int(4 * sigma + 0.5) + 1)
    ksize = min(ksize, 21)
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def downsample_Nx(img, scale):
    """Downsample by factor N using bicubic interpolation."""
    h, w = img.shape[:2]
    return cv2.resize(img, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)


def add_gaussian_noise(img, sigma):
    """Add Gaussian noise (sigma in [0,1] pixel value range)."""
    noise = np.random.randn(*img.shape) * sigma
    noisy = img.astype(np.float32) + noise.astype(np.float32)
    return np.clip(noisy, 0, 255)


def jpeg_compress(img, quality):
    """Apply JPEG compression artifacts using OpenCV."""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode('.jpg', img, encode_param)
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def process_one(img_path, out_path, args):
    """Apply full degradation pipeline to a single image."""
    # Read as BGR (OpenCV default), uint8 [0, 255]
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"  SKIP: cannot read {img_path}")
        return

    # ---- Step 1: Gaussian Blur ----
    blur_sigma = args.blur_sigma[0] if args.fixed else np.random.uniform(*args.blur_sigma)
    img = gaussian_blur(img, blur_sigma)

    # ---- Step 2: Downsample Nx ----
    img = downsample_Nx(img, args.scale)

    # ---- Step 3: Gaussian Noise ----
    noise_sigma = args.noise_sigma[0] if args.fixed else np.random.uniform(*args.noise_sigma)
    img = add_gaussian_noise(img, noise_sigma)

    # ---- Step 4: JPEG Compression ----
    jpeg_q = args.jpeg_q[0] if args.fixed else np.random.randint(*args.jpeg_q)
    img = jpeg_compress(img, jpeg_q)

    # Save
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main():
    parser = argparse.ArgumentParser(description="Offline HR→LR degradation")
    parser.add_argument("--hr_dir", type=str, required=True,
                        help="Path to HR image folder")
    parser.add_argument("--lr_dir", type=str, required=True,
                        help="Path to output LR image folder")
    parser.add_argument("--blur_sigma", type=float, nargs=2, default=[0.2, 2.0],
                        help="Gaussian blur sigma range [min, max]")
    parser.add_argument("--noise_sigma", type=float, nargs=2, default=[1.0, 15.0],
                        help="Gaussian noise sigma range [min, max] (in 0-255 scale)")
    parser.add_argument("--jpeg_q", type=int, nargs=2, default=[60, 96],
                        help="JPEG quality range [min, max] (exclusive upper)")
    parser.add_argument("--fixed", action="store_true",
                        help="Use fixed parameters (min value only, no randomness)")
    parser.add_argument("--ext", type=str, default="jpg",
                        help="Image file extension")
    parser.add_argument("--scale", type=int, default=4,
                        help="Downsample factor (2 or 4)")
    args = parser.parse_args()

    hr_dir = Path(args.hr_dir)
    lr_dir = Path(args.lr_dir)
    lr_dir.mkdir(parents=True, exist_ok=True)

    # Collect all HR images
    all_files = sorted(hr_dir.glob(f"*.{args.ext}"))
    if not all_files:
        all_files = sorted(hr_dir.glob(f"*.png"))
    if not all_files:
        all_files = sorted(hr_dir.glob(f"*.bmp"))

    print(f"HR dir:  {hr_dir.resolve()}")
    print(f"LR dir:  {lr_dir.resolve()}")
    print(f"Images:  {len(all_files)}")
    print(f"{args.scale}x down: {all_files[0].stem}  →  (h//{args.scale}, w//{args.scale})")
    if args.fixed:
        print(f"Params:  blur={args.blur_sigma[0]:.1f}, noise={args.noise_sigma[0]:.1f}, jpeg={args.jpeg_q[0]}")
    else:
        print(f"Params:  blur∈{args.blur_sigma}, noise∈{args.noise_sigma}, jpeg∈{args.jpeg_q}")

    for f in tqdm(all_files, desc="Degrading"):
        out_path = lr_dir / f.name
        process_one(f, out_path, args)

    print(f"\nDone. {len(all_files)} LR images saved to {lr_dir.resolve()}")


if __name__ == "__main__":
    main()