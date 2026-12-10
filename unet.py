import math
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

def num_groups(ch: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1

def Norm(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups(ch), ch)

# sinusoidal embedding of the (scalar) c_noise for per sample
class SigmaEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:      # t: [B]
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        args = t[:, None].float() * freqs[None, :]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [B, dim]


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = Norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, out_ch)
        self.norm2 = Norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = (nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity())

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(emb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Single-head self-attention over spatial positions."""
    def __init__(self, ch: int):
        super().__init__()
        self.norm = Norm(ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        self.ch = ch

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        q = q.reshape(B, C, H * W).permute(0, 2, 1)     # [B, N, C]
        k = k.reshape(B, C, H * W)                       # [B, C, N]
        v = v.reshape(B, C, H * W).permute(0, 2, 1)      # [B, N, C]
        attn = torch.softmax((q @ k) / math.sqrt(C), dim=-1)
        out = (attn @ v).permute(0, 2, 1).reshape(B, C, H, W)
        return x + self.proj(out)


class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x, emb=None):
        return self.op(x)


class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x, emb=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.op(x)

class UNet(nn.Module):
    def __init__(self, img_channels=3, base=64, ch_mult=(1, 2, 2), num_res_blocks=2, emb_dim=256, label_dim=10,
                 attn_resolutions=(16,), img_resolution=32, dropout=0.0):
        super().__init__()
        self.label_dim = label_dim

        self.sig_embed = SigmaEmbed(base)
        self.noise_mlp = nn.Sequential(nn.Linear(base, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.class_mlp = nn.Linear(label_dim, emb_dim)

        self.conv_in = nn.Conv2d(img_channels, base, 3, padding=1)

        # ---- encoder ----
        self.down = nn.ModuleList()
        skip_chs = [base]
        cur = base
        res = img_resolution
        for i, mult in enumerate(ch_mult):
            out = base * mult
            for _ in range(num_res_blocks):
                layer = nn.ModuleList([ResBlock(cur, out, emb_dim, dropout)])
                cur = out
                if res in attn_resolutions:
                    layer.append(AttnBlock(cur))
                self.down.append(layer)
                skip_chs.append(cur)

            if i != len(ch_mult) - 1:
                self.down.append(nn.ModuleList([Down(cur)]))
                skip_chs.append(cur)
                res //= 2

        # ---- middle ----
        self.mid = nn.ModuleList([ResBlock(cur, cur, emb_dim, dropout), AttnBlock(cur), ResBlock(cur, cur, emb_dim, dropout)])

        # ---- decoder ----
        self.up = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            out = base * mult
            for _ in range(num_res_blocks + 1):
                layer = nn.ModuleList([ResBlock(cur + skip_chs.pop(), out, emb_dim, dropout)])
                cur = out
                if res in attn_resolutions:
                    layer.append(AttnBlock(cur))
                self.up.append(layer)

            if i != 0:
                self.up.append(nn.ModuleList([Up(cur)]))
                res *= 2

        self.norm_out = Norm(cur)
        self.conv_out = nn.Conv2d(cur, img_channels, 3, padding=1)

    def forward(self, x, c_noise, class_labels):
        emb = self.noise_mlp(self.sig_embed(c_noise))
        if class_labels is not None:
            emb = emb + self.class_mlp(class_labels.float())

        h = self.conv_in(x)
        skips = [h]
        for layer in self.down:
            if isinstance(layer[0], Down):
                h = layer[0](h)
            else:
                h = layer[0](h, emb)
                if len(layer) > 1:
                    h = layer[1](h)
            skips.append(h)

        h = self.mid[0](h, emb)
        h = self.mid[1](h)
        h = self.mid[2](h, emb)

        for layer in self.up:
            if isinstance(layer[0], Up):
                h = layer[0](h)
            else:
                h = torch.cat([h, skips.pop()], dim=1)
                h = layer[0](h, emb)
                if len(layer) > 1:
                    h = layer[1](h)

        return self.conv_out(F.silu(self.norm_out(h)))


class EDMPrecond(nn.Module):
    def __init__(self, unet: UNet, img_resolution=32, img_channels=3, label_dim=10, sigma_data=0.5, sigma_min=0.002, sigma_max=80.0):
        super().__init__()
        self.model = unet
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.sigma_data = sigma_data
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

    def forward(self, x, sigma, class_labels=None):
        if not torch.is_tensor(sigma):
            sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype)
        sigma = sigma.to(x.dtype).reshape(-1, 1, 1, 1)
        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = (sigma.log() / 4).flatten()
        Fx = self.model(c_in * x, c_noise, class_labels)
        return c_skip * x + c_out * Fx


def build_model(cfg) -> EDMPrecond:
    """Construct an EDMPrecond from a config object"""
    dropout = float(getattr(cfg, "dropout", 0.0))
    unet = UNet(
        img_channels=3, base=cfg.base_channels, ch_mult=tuple(cfg.ch_mult),
        num_res_blocks=cfg.num_res_blocks, emb_dim=cfg.emb_dim,
        label_dim=cfg.label_dim, attn_resolutions=tuple(cfg.attn_resolutions),
        img_resolution=32, dropout=dropout,
    )
    return EDMPrecond(unet, img_resolution=32, img_channels=3, label_dim=cfg.label_dim, sigma_data=cfg.sigma_data)
