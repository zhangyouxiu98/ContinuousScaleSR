"""
VQ-VAE f4 Decoder 微调脚本
========================
冻结 Encoder + Quantizer，只微调 Post_Quant_Conv + Decoder。
使用 L1 + Perceptual Loss，使 VQ-VAE 适应无人机农业图像域。

用法:
    python scripts/finetune_vqgan_decoder.py

配置: 修改 main() 中的默认参数，或用命令行覆盖。
"""
import os, sys, math, argparse, numpy as np
from PIL import Image
from glob import glob
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldm.util import instantiate_from_config


# ============================================================
# 数据集
# ============================================================
class GTImageDataset(Dataset):
    """加载目录中图像，resize 到固定尺寸，归一化到 [-1, 1]"""

    def __init__(self, img_dir, size=512, ext="jpg"):
        self.size = size
        patterns = [f"*.{ext}", "*.png", "*.bmp"]
        self.paths = []
        for pat in patterns:
            self.paths = sorted(glob(os.path.join(img_dir, pat)))
            if self.paths:
                break
        assert len(self.paths) > 0, f"No images found in {img_dir}"

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = img.resize((self.size, self.size), Image.BICUBIC)
        x = torch.from_numpy(np.array(img).astype(np.float32))
        x = x / 127.5 - 1.0
        x = x.permute(2, 0, 1)
        return x


# ============================================================
# Perceptual Loss
# ============================================================
class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            import lpips
            self.lpips_fn = lpips.LPIPS(net='vgg').eval()
            for p in self.lpips_fn.parameters():
                p.requires_grad = False
            self.use_lpips = True
            print("[PerceptualLoss] 使用 lpips 库")
        except ImportError:
            from torchvision import models
            vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features.eval()
            for p in vgg.parameters():
                p.requires_grad = False
            self.slice1 = nn.Sequential(*[vgg[i] for i in range(4)])
            self.slice2 = nn.Sequential(*[vgg[i] for i in range(4, 9)])
            self.slice3 = nn.Sequential(*[vgg[i] for i in range(9, 16)])
            self.use_lpips = False
            print("[PerceptualLoss] 使用 torchvision VGG16 特征")
            self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
            self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def forward(self, x, x_rec):
        if self.use_lpips:
            return self.lpips_fn(x, x_rec).mean()
        x = (x + 1.0) / 2.0
        x_rec = (x_rec + 1.0) / 2.0
        x = (x - self.mean) / self.std
        x_rec = (x_rec - self.mean) / self.std
        loss = 0.0
        h, h_rec = x, x_rec
        for sl in [self.slice1, self.slice2, self.slice3]:
            h, h_rec = sl(h), sl(h_rec)
            loss += F.l1_loss(h, h_rec)
        return loss


# ============================================================
# 核心微调逻辑
# ============================================================
class VQGANDecoderFinetuner:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.best_psnr = 0.0
        os.makedirs(args.output_dir, exist_ok=True)
        self.log_file = open(os.path.join(args.output_dir, "train_log.txt"), "w")
        print(f"Device: {self.device}")

        self._build_vqgan()
        self._setup_trainable_params()
        self.l1_loss = nn.L1Loss()
        self.perceptual_loss = VGGPerceptualLoss().to(self.device)
        self._build_dataloaders()
        self._build_optimizer()
        self.scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)
        self._log(f"Config: {vars(args)}")

    def _build_vqgan(self):
        self._log(f"\n加载 VQ-VAE: {self.args.vqgan_ckpt}")
        vqgan_config = OmegaConf.create({
            "target": "ldm.models.autoencoder.VQModelInterface",
            "params": {
                "ckpt_path": self.args.vqgan_ckpt,
                "embed_dim": 3,
                "n_embed": 8192,
                "ddconfig": {
                    "double_z": False, "z_channels": 3,
                    "resolution": self.args.image_size,
                    "in_channels": 3, "out_ch": 3, "ch": 128,
                    "ch_mult": [1, 2, 4], "num_res_blocks": 2,
                    "attn_resolutions": [], "dropout": 0.0,
                },
                "lossconfig": {"target": "torch.nn.Identity"},
            },
        })
        self.vqgan = instantiate_from_config(vqgan_config).to(self.device)

    def _setup_trainable_params(self):
        # 冻结 encoder + quant_conv + quantize
        for name, p in self.vqgan.named_parameters():
            if any(x in name for x in ['encoder', 'quant_conv', 'quantize']):
                p.requires_grad = False
            # post_quant_conv 和 decoder 保持可训练
        trainable = [n for n, p in self.vqgan.named_parameters() if p.requires_grad]
        t = sum(p.numel() for p in self.vqgan.parameters() if p.requires_grad)
        T = sum(p.numel() for p in self.vqgan.parameters())
        self._log(f"可训练: {t:,} / {T:,} ({100*t/T:.1f}%)")

    def _build_dataloaders(self):
        self._log(f"\n训练集: {self.args.train_dir}")
        self._log(f"验证集: {self.args.val_dir}")
        train_ds = GTImageDataset(self.args.train_dir, self.args.image_size)
        val_ds   = GTImageDataset(self.args.val_dir,   self.args.image_size)
        self.train_loader = DataLoader(train_ds, batch_size=self.args.batch_size,
                                       shuffle=True, num_workers=self.args.num_workers,
                                       pin_memory=True, drop_last=True)
        self.val_loader   = DataLoader(val_ds,   batch_size=self.args.batch_size,
                                       shuffle=False, num_workers=self.args.num_workers,
                                       pin_memory=True)
        self._log(f"训练: {len(train_ds)} images, {len(self.train_loader)} batches")
        self._log(f"验证: {len(val_ds)} images, {len(self.val_loader)} batches")

    def _build_optimizer(self):
        params = [p for p in self.vqgan.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=self.args.lr,
                                           betas=(0.9, 0.999), weight_decay=0.0)
        total_steps = len(self.train_loader) * self.args.epochs
        warmup_steps = len(self.train_loader) * self.args.warmup_epochs
        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _reconstruct(self, x):
        """x: (B,3,H,W) in [-1,1] → x_rec: same"""
        with torch.no_grad():
            h = self.vqgan.encoder(x)
            h = self.vqgan.quant_conv(h)
            quant, _, _ = self.vqgan.quantize(h)
        quant = self.vqgan.post_quant_conv(quant)
        return self.vqgan.decoder(quant)

    def train_epoch(self, epoch):
        self.vqgan.train()
        self.vqgan.encoder.eval()
        self.vqgan.quant_conv.eval()
        self.vqgan.quantize.eval()
        total_l1, total_perc, total_loss = 0.0, 0.0, 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.args.epochs}")
        for x in pbar:
            x = x.to(self.device, non_blocking=True)
            with autocast(enabled=self.args.use_amp):
                x_rec = self._reconstruct(x)
                l1 = self.l1_loss(x_rec, x)
                perc = self.perceptual_loss(x, x_rec)
                loss = l1 + self.args.perceptual_weight * perc
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.vqgan.parameters() if p.requires_grad], 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            total_l1 += l1.item()
            total_perc += perc.item()
            total_loss += loss.item()
            pbar.set_postfix(L1=f"{l1.item():.4f}", Perc=f"{perc.item():.4f}",
                             LR=f"{self.scheduler.get_last_lr()[0]:.2e}")
        n = len(self.train_loader)
        return total_l1/n, total_perc/n, total_loss/n

    @torch.no_grad()
    def validate(self):
        self.vqgan.eval()
        total_psnr, total_l1, count = 0.0, 0.0, 0
        for x in tqdm(self.val_loader, desc="Validating", leave=False):
            x = x.to(self.device, non_blocking=True)
            x_rec = self._reconstruct(x)
            mse = F.mse_loss(x_rec, x, reduction='none').mean(dim=[1,2,3])
            psnr = 20 * torch.log10(2.0 / torch.sqrt(mse + 1e-8))
            total_psnr += psnr.sum().item()
            total_l1 += F.l1_loss(x_rec, x).item() * x.size(0)
            count += x.size(0)
        return total_psnr/count, total_l1/count

    def save_checkpoint(self, epoch, psnr, is_best=False):
        # 完整 VQGAN (可直接被 LDM config 引用)
        path = os.path.join(self.args.output_dir, "vq-f4-finetuned.ckpt")
        torch.save({"state_dict": self.vqgan.state_dict()}, path)
        if is_best:
            best = os.path.join(self.args.output_dir, "vq-f4-finetuned_best.ckpt")
            torch.save({"state_dict": self.vqgan.state_dict()}, best)
            self._log(f"保存最佳模型: PSNR={psnr:.2f} dB")

    def _log(self, msg):
        print(msg)
        self.log_file.write(msg + "\n")
        self.log_file.flush()

    def run(self):
        self._log(f"\n{'='*60}\n开始微调 VQ-VAE Decoder\n{'='*60}")
        psnr, l1 = self.validate()
        self._log(f"初始 PSNR: {psnr:.4f} dB, L1: {l1:.6f}")

        for epoch in range(self.args.epochs):
            l1_avg, perc_avg, loss_avg = self.train_epoch(epoch)
            self._log(f"Epoch {epoch+1}/{self.args.epochs} | L1={l1_avg:.6f} Perc={perc_avg:.6f} Loss={loss_avg:.6f}")
            psnr, val_l1 = self.validate()
            is_best = psnr > self.best_psnr
            if is_best:
                self.best_psnr = psnr
            self._log(f"  Val PSNR={psnr:.4f} dB, L1={val_l1:.6f}"
                      + ("  *** BEST ***" if is_best else ""))
            if (epoch+1) % self.args.save_every == 0 or is_best:
                self.save_checkpoint(epoch, psnr, is_best)

        self._log(f"\n{'='*60}\n微调完成! Best PSNR={self.best_psnr:.4f} dB\n{'='*60}")
        self.log_file.close()


# ============================================================
# 命令行入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="VQ-VAE Decoder Fine-tuning")
    parser.add_argument("--vqgan_ckpt", type=str,
                        default="models/first_stage_models/model.ckpt")
    parser.add_argument("--train_dir", type=str,
                        default="E:/zjl/SR/data_4/HR")
    parser.add_argument("--val_dir", type=str,
                        default="E:/zjl/SR/data_4/test/HR")
    parser.add_argument("--output_dir", type=str,
                        default="checkpoints/vqgan_finetune")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--perceptual_weight", type=float, default=0.1)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--no_amp", action="store_true")
    args = parser.parse_args()
    args.use_amp = not args.no_amp

    print("=" * 60)
    print("VQ-VAE Decoder 微调")
    print("=" * 60)
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    print("=" * 60)

    trainer = VQGANDecoderFinetuner(args)
    trainer.run()


if __name__ == "__main__":
    main()
