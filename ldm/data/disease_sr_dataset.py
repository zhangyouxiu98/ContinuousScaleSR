"""
Disease-aware SR dataset: HR + mask + online continuous-scale degradation.

Each __getitem__ returns:
    {"image": HR_tensor, "mask": mask_tensor, "scale": S}

Mask format: single-channel PNG, 0=background, 1-4=disease classes.
Only used by loss function — does NOT enter the model.
"""
import cv2
import numpy as np
import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from ldm.data.continuous_sr_dataset import degrade, imread_safe


class DiseaseSRDataset(Dataset):
    """HR + disease mask dataset with online random-scale degradation.

    Args:
        opt (dict): Config with keys:
            gt_dir (str): Path to HR image folder.
            mask_dir (str): Path to mask folder (PNG grayscale, same filenames).
            scale_min/max (float): Scale range (default 2.0, 4.0).
            blur_sigma, noise_sigma, jpeg_quality: Degradation ranges.
            split (str): 'train' or 'val'.
            val_ratio (float): validation fraction.
            image_type (str): HR file extension (default 'jpg').
            mask_type (str): Mask file extension (default 'png').
    """

    def __init__(self, opt):
        super().__init__()
        gt_dir = str(opt['gt_dir'])
        mask_dir = str(opt['mask_dir'])
        image_type = opt.get('image_type', 'jpg')
        mask_type = opt.get('mask_type', 'png')
        split = opt.get('split', 'train')
        val_ratio = opt.get('val_ratio', 0.1)

        self.scale_min = opt.get('scale_min', 2.0)
        self.scale_max = opt.get('scale_max', 4.0)
        self.blur_range = opt.get('blur_sigma', [0.5, 2.0])
        self.noise_range = opt.get('noise_sigma', [1, 15])
        self.jpeg_range = opt.get('jpeg_quality', [60, 96])
        self.is_val = (split == 'val')

        # Find paired HR + mask files by name
        gt_names = set(f.stem for f in Path(gt_dir).glob(f'*.{image_type}'))
        mask_names = set(f.stem for f in Path(mask_dir).glob(f'*.{mask_type}'))
        paired = sorted(gt_names & mask_names)

        n_val = int(len(paired) * val_ratio)
        if split == 'val':
            self.stems = paired[:n_val]
        else:
            self.stems = paired[n_val:]

        self.gt_dir = gt_dir
        self.mask_dir = mask_dir
        self.image_type = image_type
        self.mask_type = mask_type

        print(f"DiseaseSRDataset ({split}): {len(self.stems)} pairs (HR+mask)"
              f", scale∈[{self.scale_min}, {self.scale_max}]")

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, index):
        stem = self.stems[index]

        # Load HR
        hr_path = os.path.join(self.gt_dir, f"{stem}.{self.image_type}")
        hr = imread_safe(hr_path)
        if hr.shape[0] != 512 or hr.shape[1] != 512:
            hr = cv2.resize(hr, (512, 512), interpolation=cv2.INTER_CUBIC)

        # Load mask (grayscale, keep raw values: 0-4)
        mask_path = os.path.join(self.mask_dir, f"{stem}.{self.mask_type}")
        mask = imread_safe(mask_path)
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        if mask.shape[0] != 512 or mask.shape[1] != 512:
            mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)

        # Sample scale
        scale = random.uniform(self.scale_min, self.scale_max)

        # Degrade HR → LR
        lr = degrade(hr, scale, self.blur_range, self.noise_range, self.jpeg_range,
                     val=self.is_val)

        # BGR→RGB, uint8→float32[0,1]
        hr = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lr = cv2.cvtColor(lr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # HWC→CHW, to tensor
        hr = torch.from_numpy(hr).permute(2, 0, 1).float()
        lr = torch.from_numpy(lr.copy()).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)  # (1, 512, 512)

        return {"image": hr, "LR": lr, "scale": scale, "mask": mask}


def disease_collate_fn(batch):
    """Same as continuous_collate_fn, plus masks are stacked (same size 512x512)."""
    hr_list, lr_list, scale_list, mask_list = [], [], [], []
    for item in batch:
        hr_list.append(item["image"])
        lr_list.append(item["LR"])
        scale_list.append(item["scale"])
        mask_list.append(item["mask"])
    return {
        "image": torch.stack(hr_list, dim=0),
        "LR": lr_list,
        "scale": torch.tensor(scale_list),
        "mask": torch.stack(mask_list, dim=0),  # (B, 1, 512, 512)
    }
