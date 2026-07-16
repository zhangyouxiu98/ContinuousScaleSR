"""
Continuous-scale SR dataset with online degradation.

Degradation pipeline (CPU, numpy/OpenCV):
    HR → Gaussian Blur → Downsample(scale S) → Gaussian Noise → JPEG → LR

Each iteration samples scale S ~ Uniform(scale_min, scale_max).
LR images have variable sizes → custom collate returns lists.
"""
import cv2
import numpy as np
import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset


def imread_safe(path):
    """Read image with cv2, works with non-ASCII paths on Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        img = np.zeros((512, 512, 3), dtype=np.uint8)
    return img


def gaussian_blur(img, sigma):
    ksize = int(2 * int(4 * sigma + 0.5) + 1)
    ksize = min(ksize, 21)
    if ksize % 2 == 0:
        ksize += 1
    if ksize < 3:
        ksize = 3
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def downsample(img, scale):
    h, w = img.shape[:2]
    new_h, new_w = int(round(h / scale)), int(round(w / scale))
    new_h = max(new_h, 1)
    new_w = max(new_w, 1)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def add_gaussian_noise(img, sigma):
    noise = np.random.randn(*img.shape).astype(np.float32) * sigma
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def jpeg_compress(img, quality):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode('.jpg', img, encode_param)
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def degrade(hr_img, scale, blur_range, noise_range, jpeg_range, val=False):
    """Apply degradation pipeline. Returns LR uint8 BGR image."""
    # ---- Step 1: Gaussian Blur ----
    if val:
        blur_sigma = blur_range[0]
        noise_sigma = noise_range[0]
        jpeg_q = jpeg_range[0]
    else:
        blur_sigma = random.uniform(*blur_range)
        noise_sigma = random.uniform(*noise_range)
        jpeg_q = random.randint(*jpeg_range)

    img = gaussian_blur(hr_img, blur_sigma)

    # ---- Step 2: Downsample by scale S ----
    img = downsample(img, scale)

    # ---- Step 3: Gaussian Noise (sigma in 0-255 scale) ----
    img = add_gaussian_noise(img, noise_sigma)

    # ---- Step 4: JPEG Compression ----
    img = jpeg_compress(img, jpeg_q)

    return img


class ContinuousSRDataset(Dataset):
    """HR-only dataset with online random-scale degradation.

    Each __getitem__:
        1. Loads a 512×512 HR image
        2. Samples scale ~ Uniform(2, 4) (or Uniform(scale_min, scale_max))
        3. Applies degradation pipeline
        4. Returns HR tensor + LR tensor + scale value

    Args:
        opt (dict): Config with keys:
            gt_dir (str): Path to HR image folder.
            scale_min (float): Minimum scale (default 2.0).
            scale_max (float): Maximum scale (default 4.0).
            blur_sigma (list): [min, max] for blur sigma.
            noise_sigma (list): [min, max] for noise sigma (0-255).
            jpeg_quality (list): [min, max) for JPEG quality.
            split (str): 'train' or 'val'.
            val_ratio (float): validation fraction.
            image_type (str): file extension.
            discrete_scales (list): If set, sample from these fixed scales.
    """

    def __init__(self, opt):
        super().__init__()
        gt_dir = str(opt['gt_dir'])
        image_type = opt.get('image_type', 'jpg')
        split = opt.get('split', 'train')
        val_ratio = opt.get('val_ratio', 0.1)

        self.scale_min = opt.get('scale_min', 2.0)
        self.scale_max = opt.get('scale_max', 4.0)
        self.blur_range = opt.get('blur_sigma', [0.5, 2.0])
        self.noise_range = opt.get('noise_sigma', [1, 15])
        self.jpeg_range = opt.get('jpeg_quality', [60, 96])
        self.discrete_scales = opt.get('discrete_scales', None)
        self.is_val = (split == 'val')

        # Collect all HR paths
        all_paths = sorted(
            str(x) for x in Path(gt_dir).glob(f'*.{image_type}')
        )

        # Train/val split
        n_val = int(len(all_paths) * val_ratio)
        if split == 'val':
            self.paths = all_paths[:n_val]
        else:
            self.paths = all_paths[n_val:]

        print(f"ContinuousSRDataset ({split}): {len(self.paths)} images, "
              f"scale∈[{self.scale_min}, {self.scale_max}]"
              + (f", discrete={self.discrete_scales}" if self.discrete_scales else ""))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]

        # Load HR (BGR, uint8)
        hr = imread_safe(path)
        if hr.shape[0] != 512 or hr.shape[1] != 512:
            hr = cv2.resize(hr, (512, 512), interpolation=cv2.INTER_CUBIC)

        # Sample scale
        if self.discrete_scales is not None:
            scale = float(random.choice(self.discrete_scales))
        else:
            scale = random.uniform(self.scale_min, self.scale_max)

        # Degrade
        lr = degrade(hr, scale,
                     self.blur_range, self.noise_range, self.jpeg_range,
                     val=self.is_val)

        # BGR→RGB, uint8→float32[0,1]
        hr = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lr = cv2.cvtColor(lr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # HWC→CHW, to tensor
        hr = torch.from_numpy(hr).permute(2, 0, 1).float()
        lr = torch.from_numpy(lr.copy()).permute(2, 0, 1).float()

        return {"image": hr, "LR": lr, "scale": scale}


def continuous_collate_fn(batch):
    """Collate function for variable-size LR images.

    HR images are all 512×512 → stack normally.
    LR images have different sizes → keep as list.
    Scale values → stack to 1D tensor.
    """
    hr_list = []
    lr_list = []
    scale_list = []

    for item in batch:
        hr_list.append(item["image"])          # (3, 512, 512)
        lr_list.append(item["LR"])             # (3, H_i, W_i)  varying
        scale_list.append(item["scale"])       # float

    return {
        "image": torch.stack(hr_list, dim=0),   # (B, 3, 512, 512)
        "LR": lr_list,                           # list of (3, H_i, W_i)
        "scale": torch.tensor(scale_list),       # (B,)
    }