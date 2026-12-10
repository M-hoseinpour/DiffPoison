import argparse

from attacks.resnet.common import ResNet18
from config import TrainConfig
from models.ResNet import SmallResNet
from models.edm import load_dc
from unet import build_model


def millions(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dc-base", type=int, default=256)
    p.add_argument("--songunet-ckpt", default="", help="NVlabs CIFAR-10 EDM pickle (SongUNet)")
    p.add_argument("--c100-ckpt", default="", help="CIFAR-100 EDM pickle")
    p.add_argument("--edm-repo", default="./edm")
    p.add_argument("--rn-width", type=int, default=128, help="SmallResNet width (BadNets / Sleeper ResNet)")
    a = p.parse_args()

    cfg = TrainConfig()
    cfg.base_channels = a.dc_base
    print(f"DC  CIFAR-10 EDM U-Net (base {a.dc_base}): {millions(build_model(cfg)):7.2f} M")
    for name, ckpt in (("CIFAR-10 SongUNet", a.songunet_ckpt), ("CIFAR-100 EDM", a.c100_ckpt)):
        if ckpt:
            print(f"DC  {name:<26}: {millions(load_dc(ckpt, edm_repo=a.edm_repo, device='cpu')):7.2f} M")
    print(f"RN  ResNet-18 (10 classes)    : {millions(ResNet18(10)):7.2f} M")
    print(f"RN  ResNet-18 (100 classes)   : {millions(ResNet18(100)):7.2f} M")
    print(f"RN  SmallResNet (width {a.rn_width})  : {millions(SmallResNet(10, a.rn_width)):7.2f} M")


if __name__ == "__main__":
    main()
