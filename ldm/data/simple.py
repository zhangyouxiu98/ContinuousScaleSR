"""
Minimal datasets for HR images and pre-computed HR/LR pairs.
"""
import cv2
import numpy as np
import os
import random
import torch
from torch.utils import data as data
from pathlib import Path

from basicsr.data.transforms import augment
from basicsr.utils import FileClient, imfrombytes, img2tensor


def _resolve_paths(opt):
    """Convert OmegaConf paths to plain Python list of strings."""
    raw = opt['gt_path']
    if hasattr(raw, '__iter__') and not isinstance(raw, str):
        return [str(p) for p in raw]
    return [str(raw)]


def _split_paths(paths, split, val_ratio):
    """Split paths into train/val subsets."""
    n_val = int(len(paths) * val_ratio)
    if split == 'val':
        return paths[:n_val]
    else:
        return paths[n_val:]


def _crop_pad(img, crop_size):
    """Crop or pad image to exactly crop_size x crop_size."""
    h, w = img.shape[0:2]
    if h < crop_size or w < crop_size:
        pad_h = max(0, crop_size - h)
        pad_w = max(0, crop_size - w)
        img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    if img.shape[0] > crop_size or img.shape[1] > crop_size:
        h, w = img.shape[0:2]
        top = random.randint(0, h - crop_size)
        left = random.randint(0, w - crop_size)
        img = img[top:top + crop_size, left:left + crop_size, ...]
    return img


class SimpleHRDataset(data.Dataset):
    """HR-only dataset. Degradation is done on-the-fly in the model.

    Args:
        opt (dict): Config with keys:
            gt_path (str or list): Path(s) to HR images.
            crop_size (int): Crop size (default 512).
            image_type (str): Image extension (default 'jpg').
            split (str): 'train' or 'val'.
            val_ratio (float): Fraction for validation (default 0.1).
            use_hflip (bool): Horizontal flip augmentation.
            use_rot (bool): Rotation augmentation.
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.file_client = None
        self.crop_size = opt.get('crop_size', 512)
        image_type = opt.get('image_type', 'jpg')
        split = opt.get('split', 'train')
        val_ratio = opt.get('val_ratio', 0.1)

        gt_paths = _resolve_paths(opt)
        all_paths = []
        for p in gt_paths:
            all_paths.extend(sorted([str(x) for x in Path(p).glob(f'*.{image_type}')]))

        self.paths = _split_paths(all_paths, split, val_ratio)

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient('disk')

        gt_path = self.paths[index]
        retry = 3
        while retry > 0:
            try:
                img_bytes = self.file_client.get(gt_path, 'gt')
            except (IOError, OSError):
                index = random.randint(0, len(self) - 1)
                gt_path = self.paths[index]
            else:
                break
            finally:
                retry -= 1
        img_gt = imfrombytes(img_bytes, float32=True)

        img_gt = augment(img_gt, self.opt.get('use_hflip', True), self.opt.get('use_rot', False))
        img_gt = _crop_pad(img_gt, self.crop_size)

        img_gt = img2tensor([img_gt], bgr2rgb=True, float32=True)[0]
        return {'gt': img_gt, 'gt_path': gt_path}

    def __len__(self):
        return len(self.paths)


class SimplePairedDataset(data.Dataset):
    """HR + pre-computed LR paired dataset. Fast, minimal overhead.

    Uses direct cv2.imread (no FileClient, no imfrombytes).
    Paired random crop on HR and LR (same region, accounting for scale).

    Args:
        opt (dict): Config with keys:
            gt_path, lq_path, crop_size, sf, image_type,
            split, val_ratio, use_hflip, use_rot.
    """

    def __init__(self, opt):
        super().__init__()
        self.crop_size = opt.get('crop_size', 512)
        self.sf = opt.get('sf', 4)
        self.use_hflip = opt.get('use_hflip', True)
        self.use_rot = opt.get('use_rot', False)
        image_type = opt.get('image_type', 'jpg')
        split = opt.get('split', 'train')
        val_ratio = opt.get('val_ratio', 0.1)

        # Resolve paths
        gt_raw = opt['gt_path']
        if hasattr(gt_raw, '__iter__') and not isinstance(gt_raw, str):
            gt_dir = str(gt_raw[0])
        else:
            gt_dir = str(gt_raw)

        lq_raw = opt['lq_path']
        if hasattr(lq_raw, '__iter__') and not isinstance(lq_raw, str):
            lq_dir = str(lq_raw[0])
        else:
            lq_dir = str(lq_raw)

        self.gt_dir = gt_dir
        self.lq_dir = lq_dir

        # Find paired files by name
        gt_files = set(f.name for f in Path(gt_dir).glob(f'*.{image_type}'))
        lq_files = set(f.name for f in Path(lq_dir).glob(f'*.{image_type}'))
        paired_names = sorted(gt_files & lq_files)

        # Train/val split
        n_val = int(len(paired_names) * val_ratio)
        if split == 'val':
            self.names = paired_names[:n_val]
        else:
            self.names = paired_names[n_val:]

    def __getitem__(self, index):
        name = self.names[index]

        # Direct cv2 read (BGR, uint8)
        img_gt = cv2.imread(os.path.join(self.gt_dir, name), cv2.IMREAD_COLOR)
        img_lq = cv2.imread(os.path.join(self.lq_dir, name), cv2.IMREAD_COLOR)

        if img_gt is None or img_lq is None:
            # Fallback: pick another random index (one level, no recursion)
            idx = random.randint(0, len(self) - 1)
            name = self.names[idx]
            img_gt = cv2.imread(os.path.join(self.gt_dir, name), cv2.IMREAD_COLOR)
            img_lq = cv2.imread(os.path.join(self.lq_dir, name), cv2.IMREAD_COLOR)
            if img_gt is None or img_lq is None:
                img_gt = np.zeros((self.crop_size, self.crop_size, 3), dtype=np.uint8)
                img_lq = np.zeros((self.crop_size // self.sf, self.crop_size // self.sf, 3), dtype=np.uint8)

        # ---- Augmentations (paired: same transform for both) ----
        # Horizontal flip
        if self.use_hflip and random.random() < 0.5:
            img_gt = cv2.flip(img_gt, 1)
            img_lq = cv2.flip(img_lq, 1)
        # 90-degree rotation
        if self.use_rot and random.random() < 0.5:
            img_gt = cv2.rotate(img_gt, cv2.ROTATE_90_CLOCKWISE)
            img_lq = cv2.rotate(img_lq, cv2.ROTATE_90_CLOCKWISE)

        # ---- Paired random crop ----
        crop_gt = self.crop_size
        crop_lq = crop_gt // self.sf
        h_gt, w_gt = img_gt.shape[:2]

        # Pad if smaller than crop size
        if h_gt < crop_gt or w_gt < crop_gt:
            pad_h = max(0, crop_gt - h_gt)
            pad_w = max(0, crop_gt - w_gt)
            img_gt = cv2.copyMakeBorder(img_gt, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            img_lq = cv2.copyMakeBorder(img_lq, 0, pad_h // self.sf, 0, pad_w // self.sf, cv2.BORDER_REFLECT_101)

        h_gt, w_gt = img_gt.shape[:2]
        top = random.randint(0, h_gt - crop_gt)
        left = random.randint(0, w_gt - crop_gt)
        img_gt = img_gt[top:top + crop_gt, left:left + crop_gt]
        img_lq = img_lq[top // self.sf:(top + crop_gt) // self.sf,
                        left // self.sf:(left + crop_gt) // self.sf]

        # ---- BGR→RGB, HWC→CHW, uint8→float32[0,1] ----
        img_gt = cv2.cvtColor(img_gt, cv2.COLOR_BGR2RGB)
        img_lq = cv2.cvtColor(img_lq, cv2.COLOR_BGR2RGB)

        img_gt = torch.from_numpy(img_gt).permute(2, 0, 1).float() / 255.0
        img_lq = torch.from_numpy(img_lq).permute(2, 0, 1).float() / 255.0

        return {'gt': img_gt, 'lq': img_lq}

    def __len__(self):
        return len(self.names)