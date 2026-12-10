import pickle
import sys

import torch

from config import TrainConfig
from unet import build_model


def load_dc(ckpt, dc_base=256, edm_repo="", device="cuda" if torch.cuda.is_available() else "cpu"):
    """Load the denoiser of a diffusion classifier.

    .pt  : a checkpoint written by train.py (our EDM U-Net, base width dc_base).
    .pkl : an NVlabs EDM pickle, e.g. the SongUNet models edm-cifar10-32x32-cond-vp.pkl or the
           CIFAR-100 model of Wang et al. (2023). Unpickling needs dnnlib/torch_utils from a clone
           of https://github.com/NVlabs/edm, passed as edm_repo.
    """
    if not ckpt.endswith(".pkl"):
        cfg = TrainConfig()
        cfg.base_channels = dc_base
        net = build_model(cfg).to(device)
        net.load_state_dict(torch.load(ckpt, map_location=device)["ema_state"])
        return net.eval()

    if edm_repo:
        sys.path.append(edm_repo)   # append, so NVlabs' train.py does not shadow ours
    with open(ckpt, "rb") as f:
        data = pickle.load(f)
    net = (data["ema"] if isinstance(data, dict) and "ema" in data else data).to(device).eval()
    # the pickled EMA net is frozen; victims fine-tune a copy of it, so make it trainable
    for p in net.parameters():
        p.requires_grad_(True)
    return net
