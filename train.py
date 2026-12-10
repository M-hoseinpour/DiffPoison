import os
import argparse
import copy
import time
from typing import Optional
import torch

from config import TrainConfig
from torch.utils.data import DataLoader

from data import CIFAREDM, get_loader
from poison import PoisonedDataset
from unet import build_model
from models.diffusion_classifier import DiffusionClassifier

class EDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
        self.P_mean, self.P_std, self.sigma_data = P_mean, P_std, sigma_data

    def __call__(self, net, images, labels):
        rnd = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        n = torch.randn_like(images) * sigma
        D = net(images + n, sigma.flatten(), labels)
        return (weight * (D - images) ** 2).mean()


def _onehot(labels_int: torch.Tensor, label_dim: int) -> torch.Tensor:
    oh = torch.zeros(labels_int.shape[0], label_dim, device=labels_int.device)
    oh[torch.arange(labels_int.shape[0]), labels_int] = 1.0
    return oh

def train_model(cfg: TrainConfig, verbose: bool = True, poison_delta: Optional[torch.Tensor] = None,
                target_acc: float = 0.0, target_band: float = 0.004) -> torch.nn.Module:
    """Train from scratch. poison_delta (optional): one [-1,1]-space perturbation per training image,
    in CIFAREDM order, added before training (indiscriminate poisoning, Table 3).
    target_acc > 0: stop at the first periodic eval with accuracy >= target_acc - target_band and return
    that EMA (the accuracy-matched DC); if it is never reached, return the snapshot closest to target_acc."""
    torch.manual_seed(cfg.seed)

    net = build_model(cfg).to(cfg.device).train()
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = EDMLoss(cfg.P_mean, cfg.P_std, cfg.sigma_data)

    if poison_delta is None:
        loader = get_loader(cfg.data_root, train=True, classes=cfg.classes, batch_size=cfg.batch_size, shuffle=True, seed=cfg.seed)
    else:
        ds = PoisonedDataset(CIFAREDM(cfg.data_root, train=True, classes=cfg.classes), poison_delta)
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=2,
                            generator=torch.Generator().manual_seed(cfg.seed))

    total_images = cfg.total_kimg * 1000
    seen = 0
    next_eval = cfg.eval_every_kimg * 1000
    t0 = time.time()
    best_gap, best_state = float("inf"), None

    data_iter = iter(loader)
    while seen < total_images:
        try:
            images, orig_labels, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            images, orig_labels, _ = next(data_iter)

        images = images.to(cfg.device)
        labels = _onehot(orig_labels.to(cfg.device), cfg.label_dim)

        if cfg.warmup_kimg > 0:                     # linear learning-rate warm-up
            for g in opt.param_groups:
                g["lr"] = cfg.lr * min(1.0, seen / (cfg.warmup_kimg * 1000))
        opt.zero_grad()
        loss = loss_fn(net, images, labels)
        if not torch.isfinite(loss):                # skip a diverged batch
            continue
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
        opt.step()

        # EMA update
        halflife = cfg.ema_halflife_kimg * 1000
        decay = 0.5 ** (images.shape[0] / max(halflife, 1e-8))
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(decay).add_(pn, alpha=1 - decay)
            for be, bn in zip(ema.buffers(), net.buffers()):
                be.copy_(bn)

        seen += images.shape[0]

        if verbose and seen >= next_eval:
            acc = quick_accuracy(ema, cfg)
            dt = time.time() - t0
            print(f"  {seen/1000:6.0f} kimg | loss {loss.item():.4f} | acc {acc*100:5.1f}% | {dt:5.0f}s")
            next_eval += cfg.eval_every_kimg * 1000
            if target_acc > 0:
                if abs(acc - target_acc) < best_gap:
                    best_gap = abs(acc - target_acc)
                    best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
                if acc >= target_acc - target_band:
                    print(f"  reached the target accuracy {target_acc:.3f}; stopping")
                    return ema

    if target_acc > 0 and best_state is not None:
        ema.load_state_dict(best_state)
        print(f"  target accuracy not reached; returning the closest snapshot (gap {best_gap:.3f})")
    if verbose:
        print(f"Done. {seen/1000:.0f} kimg in {time.time()-t0:.0f}s")
    return ema


@torch.no_grad()
def quick_accuracy(net, cfg: TrainConfig, n_sigmas: int = 40) -> float:
    net.eval()

    clf = DiffusionClassifier(
        net=net, classes=cfg.classes, n_sigmas=n_sigmas, n_noise_per_sigma=1,
        sigma_min=0.1, sigma_max=2.0, sigma_data=cfg.sigma_data,
        sigma_schedule="logspace", device=cfg.device, seed=cfg.seed
        )
    
    loader = get_loader(cfg.data_root, train=False, classes=cfg.classes, batch_size=8, shuffle=True, seed=cfg.seed)

    correct = total = 0
    for images, orig_labels, _ in loader:
        images = images.to(cfg.device)
        orig_labels = orig_labels.to(cfg.device)
        pred, _ = clf.predict(images)
        correct += (pred == orig_labels).sum().item()
        total += images.shape[0]
        if total >= cfg.n_eval_images:
            break
    net.train()
    return correct / max(total, 1)


def save(net, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"ema_state": net.state_dict(), "class_config": None}, path)


def main():
    cfg = TrainConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--classes", type=int, nargs="+", default=cfg.classes)
    p.add_argument("--kimg", type=int, default=cfg.total_kimg)
    p.add_argument("--base", type=int, default=cfg.base_channels)
    p.add_argument("--lr", type=float, default=cfg.lr)
    p.add_argument("--wd", type=float, default=cfg.weight_decay)
    p.add_argument("--batch", type=int, default=cfg.batch_size)
    p.add_argument("--seed", type=int, default=cfg.seed)
    p.add_argument("--out", type=str, default=cfg.out_dir)
    p.add_argument("--warmup-kimg", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=0.0, help="0 = no clipping")
    p.add_argument("--poison", default="", help="file with a 'delta' tensor to add to every training image")
    p.add_argument("--final-eval-images", type=int, default=cfg.n_eval_images)
    p.add_argument("--target-acc", type=float, default=0.0,
                   help="stop at this clean accuracy, e.g. 0.92 for the accuracy-matched DC (0 = train to --kimg)")
    p.add_argument("--target-band", type=float, default=0.004)
    a = p.parse_args()

    cfg.classes = a.classes
    cfg.total_kimg = a.kimg
    cfg.base_channels = a.base
    cfg.lr = a.lr
    cfg.weight_decay = a.wd
    cfg.batch_size = a.batch
    cfg.seed = a.seed
    cfg.out_dir = a.out
    cfg.warmup_kimg = a.warmup_kimg
    cfg.grad_clip = a.grad_clip
    delta = torch.load(a.poison, map_location="cpu")["delta"] if a.poison else None

    n_params = sum(p.numel() for p in build_model(cfg).parameters())
    print(f"Training small EDM | classes={cfg.classes} | base={cfg.base_channels} | params={n_params/1e6:.2f}M | {cfg.total_kimg} kimg | device={cfg.device}")

    ema = train_model(cfg, poison_delta=delta, target_acc=a.target_acc, target_band=a.target_band)
    tag = ("_poisoned" if a.poison else "") + (f"_target{round(a.target_acc * 100)}" if a.target_acc else "")
    ckpt = os.path.join(cfg.out_dir, f"edm_scratch_c{'_'.join(map(str,cfg.classes))}_b{cfg.base_channels}_s{cfg.seed}{tag}.pt")
    save(ema, ckpt)
    print(f"Saved EMA model to {ckpt}")

    cfg.n_eval_images = a.final_eval_images
    final_acc = quick_accuracy(ema, cfg, n_sigmas=100)
    print(f"Final accuracy (n_sigmas=100): {final_acc*100:.2f}%")


if __name__ == "__main__":
    main()