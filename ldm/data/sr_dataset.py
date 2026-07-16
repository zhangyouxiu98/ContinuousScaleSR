"""
Minimal paired HR/LR dataset for SR training — following EVADM's approach.
Uses direct PIL.Image.open() + basic np conversion, no BasicSR heavy machinery.
"""
import os
import random
import numpy as np
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset


class PairedSRDataset(Dataset):
    """Reads pre-computed HR (gt) / LR paired images from separate folders.

    Folder structure:
        gt_dir/xxx.jpg   (e.g., 512x512)
        lq_dir/xxx.jpg   (e.g., 128x128, 4x downsized)

    Returns: {"image": HR_tensor, "LR_image": LR_tensor}  in [-1, 1]

    Args:
        opt (dict): Config with keys:
            gt_dir (str): Path to HR folder.
            lq_dir (str): Path to LR folder.
            split (str): 'train' or 'val'.
            val_ratio (float): Fraction for val (default 0.1).
            image_type (str): File extension (default 'jpg').
    """

    def __init__(self, opt):
        super().__init__()
        gt_dir = str(opt['gt_dir'])
        lq_dir = str(opt['lq_dir'])
        image_type = opt.get('image_type', 'jpg')
        split = opt.get('split', 'train')
        val_ratio = opt.get('val_ratio', 0.1)
        self.lr_target_size = opt.get('lr_target_size', None)  # for 2x: resize LR 256→128

        # Find paired files by name
        gt_names = set(f.name for f in Path(gt_dir).glob(f'*.{image_type}'))
        lq_names = set(f.name for f in Path(lq_dir).glob(f'*.{image_type}'))
        paired = sorted(gt_names & lq_names)

        # Train/val split
        n_val = int(len(paired) * val_ratio)
        if split == 'val':
            self.names = paired[:n_val]
        else:
            self.names = paired[n_val:]

        self.gt_dir = gt_dir
        self.lq_dir = lq_dir

        print(f"PairedSRDataset ({split}): {len(self.names)} pairs" +
              (f", lr_target_size={self.lr_target_size}" if self.lr_target_size else ""))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]

        # Simple PIL read — fast enough with num_workers=0
        hr = Image.open(os.path.join(self.gt_dir, name)).convert('RGB')
        lr = Image.open(os.path.join(self.lq_dir, name)).convert('RGB')

        # For 2x: LR (256) needs to match UNet latent size (128) for concat
        if self.lr_target_size is not None:
            lr = lr.resize((self.lr_target_size, self.lr_target_size), Image.BICUBIC)

        hr = np.array(hr).astype(np.float32)
        lr = np.array(lr).astype(np.float32)

        # Normalize to [-1, 1]
        hr = hr / 127.5 - 1.0
        lr = lr / 127.5 - 1.0

        # LatentDiffusion.get_input expects these keys:
        #   batch["image"]   → HR (first_stage_key)
        #   batch["LR_image"] → LR (cond_stage_key)
        return {"image": hr, "LR_image": lr}
