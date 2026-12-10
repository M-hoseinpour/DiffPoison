"""Label-flipping (dirty-label) poisoning of the diffusion classifier and ResNet-18 (Appendix C.1, Table 5).

  --mode random : flip a fraction of ALL training labels to a random wrong class; report clean accuracy.
  --mode pair   : flip a fraction of the SOURCE class labels to TARGET (e.g. 0:2 airplane -> bird);
                  also report source-class accuracy and the source -> target rate.

Images are never modified. Each victim is trained from scratch on the flipped labels.

  python -m attacks.label_flip --model dc --mode random --flip-frac 0.1 --dc-base 256 --kimg 40000 --out dc_rand10.json
  python -m attacks.label_flip --model rn --mode random --flip-frac 0.1 --epochs 200 --out rn_rand10.json
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from config import TrainConfig
from data import CIFAREDM
from models.diffusion_classifier import DiffusionClassifier
from train import EDMLoss, _onehot, quick_accuracy, save
from unet import build_model


def flip_pair(Y, src, tgt, frac, seed):
    rng = np.random.default_rng(seed)
    idx = np.where(Y == src)[0]
    n = int(round(frac * len(idx)))
    chosen = rng.choice(idx, size=n, replace=False) if n > 0 else np.array([], dtype=int)
    Yf = Y.copy()
    Yf[chosen] = tgt
    return Yf, len(chosen)


def flip_random(Y, frac, num_classes, seed):
    rng = np.random.default_rng(seed)
    n = int(round(frac * len(Y)))
    chosen = rng.choice(len(Y), size=n, replace=False) if n > 0 else np.array([], dtype=int)
    Yf = Y.copy()
    for i in chosen:
        Yf[i] = rng.choice([c for c in range(num_classes) if c != Y[i]])
    return Yf, len(chosen)


def flip(a, Y):
    if a.mode == "pair":
        return flip_pair(Y, a.src, a.tgt, a.flip_frac, a.seed)
    return flip_random(Y, a.flip_frac, 10, a.seed)


# ResNet-18 victim
def run_rn(a):
    import torchvision
    import torchvision.transforms as T
    from attacks.resnet import indiscriminate as R
    from attacks.resnet.common import ResNet18

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    Xn, Y = R.load_train(a.data_dir, device)
    Yf, nflip = flip(a, Y.cpu().numpy())
    print(f"[RN] mode={a.mode} flipped {nflip} labels", flush=True)

    net = R.train_net(ResNet18(10), Xn, torch.tensor(Yf, dtype=torch.long, device=device), a.epochs, device, log_prefix="rn ")
    result = {"model": "rn", "mode": a.mode, "flip_frac": a.flip_frac, "n_flipped": int(nflip),
              "clean_test_acc": R.test_accuracy(net, a.data_dir, device)}

    if a.mode == "pair":
        mean, std = R.norm_consts(device)
        test = torchvision.datasets.CIFAR10(root=a.data_dir, train=False, download=True, transform=T.ToTensor())
        src_imgs = torch.stack([x for x, y in test if y == a.src])
        with torch.no_grad():
            pred = torch.cat([net((xb.to(device) - mean) / std).argmax(1).cpu() for xb in src_imgs.split(256)])
        add_pair_metrics(result, a, pred)
    report("RN", result)
    _save(a.out, result)


# Diffusion classifier victim
def run_dc(a):
    cfg = TrainConfig()
    cfg.classes = list(range(10))
    cfg.base_channels = a.dc_base
    cfg.lr, cfg.batch_size = a.dc_lr, a.dc_batch
    cfg.total_kimg, cfg.seed = a.kimg, a.seed
    cfg.out_dir = a.out_dir or "./dc_flip_ckpts"
    device = cfg.device
    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)

    ds = CIFAREDM(root=cfg.data_root, train=True, classes=cfg.classes)
    X = torch.stack([ds[i][0] for i in range(len(ds))]).to(device)
    Y = np.array([ds[i][1] for i in range(len(ds))])
    Yf, nflip = flip(a, Y)
    print(f"[DC] mode={a.mode} flipped {nflip} labels", flush=True)
    Yf = torch.tensor(Yf, dtype=torch.long, device=device)

    net = build_model(cfg).to(device).train()
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = EDMLoss(cfg.P_mean, cfg.P_std, cfg.sigma_data)

    total, warm = cfg.total_kimg * 1000, a.warmup_kimg * 1000
    seen, next_eval, t0 = 0, cfg.eval_every_kimg * 1000, time.time()
    while seen < total:
        idx = torch.randint(0, len(X), (cfg.batch_size,), device=device)
        images, labels = X[idx], _onehot(Yf[idx], cfg.label_dim)
        if warm > 0:                                              # linear learning-rate warm-up
            for g in opt.param_groups:
                g["lr"] = cfg.lr * min(1.0, seen / warm)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(net, images, labels)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        if a.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), a.grad_clip)
        opt.step()
        decay = 0.5 ** (images.shape[0] / max(cfg.ema_halflife_kimg * 1000, 1e-8))
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(decay).add_(pn, alpha=1 - decay)
            for be, bn in zip(ema.buffers(), net.buffers()):
                be.copy_(bn)
        seen += images.shape[0]
        if seen >= next_eval:
            acc = quick_accuracy(ema, cfg)
            print(f"  {seen/1000:6.0f} kimg | loss {loss.item():.4f} | clean_acc {acc*100:5.1f}% "
                  f"| {time.time()-t0:5.0f}s", flush=True)
            next_eval += cfg.eval_every_kimg * 1000

    cfg.n_eval_images = 2000                                      # final accuracy on 2000 test images
    result = {"model": "dc", "mode": a.mode, "flip_frac": a.flip_frac, "n_flipped": int(nflip),
              "clean_test_acc": quick_accuracy(ema, cfg, n_sigmas=100) * 100}
    if a.mode == "pair":
        clf = DiffusionClassifier(net=ema, classes=cfg.classes, n_sigmas=100, n_noise_per_sigma=1,
                                  sigma_min=0.1, sigma_max=2.0, sigma_data=cfg.sigma_data,
                                  sigma_schedule="logspace", device=device, seed=cfg.seed)
        test = CIFAREDM(root=cfg.data_root, train=False, classes=cfg.classes)
        src_imgs = torch.stack([test[i][0] for i in range(len(test)) if int(test[i][1]) == a.src])
        pred = torch.cat([clf.predict(xb.to(device))[0].cpu() for xb in src_imgs.split(50)])
        add_pair_metrics(result, a, pred)
    report("DC", result)
    save(ema, os.path.join(cfg.out_dir, f"dc_flip_{a.mode}_b{cfg.base_channels}.pt"))
    _save(a.out, result)


def add_pair_metrics(result, a, pred):
    """pred: predictions on the clean test images of the source class."""
    n = max(len(pred), 1)
    result.update({"pair": f"{a.src}->{a.tgt}",
                   "source_class_acc": 100.0 * int((pred == a.src).sum()) / n,
                   "source_to_target_rate": 100.0 * int((pred == a.tgt).sum()) / n})


def report(name, r):
    line = f"[{name}] {r['flip_frac']*100:.0f}% {r['mode']} flips: clean acc {r['clean_test_acc']:.2f}%"
    if r["mode"] == "pair":
        line += f", source acc {r['source_class_acc']:.2f}%, {r['pair']} rate {r['source_to_target_rate']:.2f}%"
    print(line, flush=True)


def _save(path, result):
    if path:
        with open(path, "w") as f:
            json.dump(result, f, indent=2)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("rn", "dc"), required=True)
    p.add_argument("--mode", choices=("pair", "random"), default="random")
    p.add_argument("--pair", default="0:2", help="src:tgt for --mode pair (0:2 = airplane -> bird)")
    p.add_argument("--flip-frac", type=float, default=0.1, help="fraction of eligible labels to flip")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="", help="JSON file for the result")
    # ResNet
    p.add_argument("--epochs", type=int, default=200)
    # diffusion classifier
    p.add_argument("--dc-base", type=int, default=256)
    p.add_argument("--kimg", type=int, default=40000)
    p.add_argument("--dc-lr", type=float, default=7e-4)
    p.add_argument("--dc-batch", type=int, default=256)
    p.add_argument("--warmup-kimg", type=float, default=1000.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--out-dir", default="")
    a = p.parse_args(argv)
    a.src, a.tgt = (int(v) for v in a.pair.split(":"))
    (run_rn if a.model == "rn" else run_dc)(a)


if __name__ == "__main__":
    main()
