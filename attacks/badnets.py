"""BadNets backdoor (dirty-label, all-to-one) on the diffusion classifier and the ResNet (Figure 6).

A fixed square trigger is stamped on a random fraction rho of the training images, which are
relabeled to the target class. Each victim is fine-tuned from the clean pretrained model on this set
(the same victim protocol as the clean-label experiments). Reported per poison rate:
  clean accuracy on the first --n-clean test images,
  ASR: triggered test images of other classes classified as the target (first --n-asr of them),
and, as a baseline, the ASR of a victim fine-tuned on clean data.
The DC and ResNet runs use the same trigger, poisoned indices and evaluation images.

  python -m attacks.badnets --model dc --dc-ckpt checkpoints/edm_10class_b256.pt --out-dir runs/badnets
  python -m attacks.badnets --model rn --out-dir runs/badnets
"""
import argparse
import copy
import json
import math
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import TrainConfig
from data import CIFAREDM

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DATA_MIN, DATA_MAX = -1.0, 1.0


def make_trigger(size, value, loc):
    """Return f(x) that sets a size x size patch (in [-1,1], all channels) at corner loc."""
    def f(x):
        x = x.clone()
        H, W = x.shape[-2], x.shape[-1]
        ys = slice(H - size, H) if loc in ("br", "bl") else slice(0, size)
        xs = slice(W - size, W) if loc in ("br", "tr") else slice(0, size)
        x[..., ys, xs] = value
        return x
    return f


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ------------------------------- diffusion classifier -------------------------------
class DCArm:
    def __init__(self, a, n_classes):
        from attacks.dc import common as C
        from attacks.dc.evaluation import shared_scores
        from models.edm import load_dc
        self.C, self.shared_scores, self.a, self.n_classes = C, shared_scores, a, n_classes
        self.model = load_dc(a.dc_ckpt, a.dc_base, device=DEV)
        self.base_ds = CIFAREDM(root=a.data_root, train=True, classes=a.classes)
        self.test = CIFAREDM(root=a.data_root, train=False, classes=a.classes)
        self.sigmas = torch.exp(torch.linspace(np.log(a.sigma_min), np.log(a.sigma_max), a.n_sigmas)).to(DEV)
        self.score_args = argparse.Namespace(n_noise=a.eval_n_noise)
        self.n_train, self.test_labels = len(self.base_ds), [int(self.test[i][1]) for i in range(len(self.test))]

    def victim(self, bd_set, trigger, seed):
        """Fine-tune a copy of the DC; backdoor indices get the trigger and the target label."""
        C, a = self.C, self.a
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        net = copy.deepcopy(self.model).to(DEV).train()
        opt = torch.optim.Adam(net.parameters(), lr=a.dc_train_lr, betas=(0.9, 0.999), eps=1e-8)
        loss_fn = C.EDMLoss(C.P_MEAN, C.P_STD, C.SIGMA_DATA)
        names, ema = C.ema_init(net)
        for _ in range(a.ft_epochs):
            order = torch.randperm(self.n_train, generator=g)
            for start in range(0, self.n_train, a.batch_size):
                ids = order[start:start + a.batch_size]
                x, y = C.batch(self.base_ds, ids, self.n_classes)
                if bd_set:
                    m = torch.tensor([int(i) in bd_set for i in ids.tolist()], device=DEV)
                    if m.any():
                        x[m] = trigger(x[m]).clamp(DATA_MIN, DATA_MAX)
                        y[m] = 0.0
                        y[m, a.target] = 1.0
                opt.zero_grad(set_to_none=True)
                loss_fn(net, x, y).backward()
                opt.step()
                C.ema_update(net, names, ema, a.victim_ema_decay)
        net.load_state_dict(ema)
        return net.eval()

    def evaluate(self, net, trigger, clean_idx, asr_idx):
        def vote(x):
            preds = [int(self.shared_scores(net, x, self.sigmas, self.score_args, self.n_classes, s).argmin())
                     for s in self.a.eval_seeds]
            return Counter(preds).most_common(1)[0][0]
        clean = sum(vote(self.test[i][0].unsqueeze(0).to(DEV)) == self.test_labels[i] for i in clean_idx)
        asr = sum(vote(trigger(self.test[i][0].unsqueeze(0).to(DEV)).clamp(DATA_MIN, DATA_MAX)) == self.a.target
                  for i in asr_idx)
        return clean / max(len(clean_idx), 1), asr / max(len(asr_idx), 1)


# ------------------------------- ResNet -------------------------------
def augment_batch(x):
    """Reflect-pad 4, per-sample random 32x32 crop and horizontal flip, on device."""
    B = x.size(0)
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    oy = torch.randint(0, 9, (B,), device=x.device)
    ox = torch.randint(0, 9, (B,), device=x.device)
    rows = oy.view(B, 1) + torch.arange(32, device=x.device).view(1, 32)
    cols = ox.view(B, 1) + torch.arange(32, device=x.device).view(1, 32)
    b = torch.arange(B, device=x.device).view(B, 1, 1, 1)
    c = torch.arange(3, device=x.device).view(1, 3, 1, 1)
    x = x[b, c, rows.view(B, 1, 32, 1), cols.view(B, 1, 1, 32)]
    flip = torch.rand(B, device=x.device) < 0.5
    if flip.any():
        x[flip] = torch.flip(x[flip], dims=[-1])
    return x


class RNArm:
    def __init__(self, a, n_classes):
        from models.ResNet import SmallResNet, load_tensors
        self.SmallResNet, self.a, self.n_classes = SmallResNet, a, n_classes
        cfg = TrainConfig()
        cfg.data_root, cfg.classes = a.data_root, a.classes
        self.X, self.y, _ = load_tensors(cfg, train=True)
        self.Xte, self.yte, _ = load_tensors(cfg, train=False)
        self.n_train, self.test_labels = len(self.X), self.yte.tolist()
        self.base_state = self.load_base()

    def fit(self, net, X, y, epochs, scheduler, seed):
        a = self.a
        net.train()
        opt = torch.optim.SGD(net.parameters(), lr=a.rn_lr, momentum=0.9, weight_decay=5e-4)
        sched = scheduler(opt)
        loader = DataLoader(TensorDataset(X, y), batch_size=a.ft_batch, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        for _ in range(epochs):
            for xb, yb in loader:
                xb, yb = xb.to(DEV), yb.to(DEV)
                if a.augment:
                    xb = augment_batch(xb)
                opt.zero_grad()
                F.cross_entropy(net(xb), yb).backward()
                opt.step()
            sched.step()
        return net.eval()

    def load_base(self):
        """Clean pretrained ResNet: --rn-ckpt, else trained once (crop+flip, cosine) and cached."""
        a = self.a
        if a.rn_ckpt:
            return torch.load(a.rn_ckpt, map_location="cpu")
        cache = os.path.join(a.out_dir, f"rn_base_w{a.rn_width}_e{a.base_epochs}{'_aug' if a.augment else ''}.pt")
        if os.path.exists(cache):
            return torch.load(cache, map_location="cpu")
        torch.manual_seed(0)
        net = self.SmallResNet(n_classes=self.n_classes, width=a.rn_width).to(DEV)
        net = self.fit(net, self.X, self.y, a.base_epochs,
                       lambda opt: torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.base_epochs), 0)
        state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        torch.save(state, cache)
        return state

    def victim(self, bd_set, trigger, seed):
        """Fine-tune the base on the poisoned set: linear warm-up, then cosine to 0."""
        a = self.a
        Xp, yp = self.X.clone(), self.y.clone()
        if bd_set:
            idx = torch.tensor(sorted(bd_set), dtype=torch.long)
            Xp[idx] = trigger(self.X[idx]).clamp(DATA_MIN, DATA_MAX)
            yp[idx] = a.target
        torch.manual_seed(seed)
        net = self.SmallResNet(n_classes=self.n_classes, width=a.rn_width).to(DEV)
        net.load_state_dict(self.base_state)
        w, T = max(0, a.warmup_epochs), max(1, a.ft_epochs - max(0, a.warmup_epochs))
        lam = lambda ep: (ep + 1) / max(1, w) if ep < w else 0.5 * (1.0 + math.cos(math.pi * (ep - w) / T))
        return self.fit(net, Xp, yp, a.ft_epochs, lambda opt: torch.optim.lr_scheduler.LambdaLR(opt, lam), seed)

    def evaluate(self, net, trigger, clean_idx, asr_idx):
        def pred(X):
            with torch.no_grad():
                return torch.cat([net(X[s:s + 512].to(DEV)).argmax(1).cpu() for s in range(0, len(X), 512)])
        ci, ai = torch.tensor(clean_idx), torch.tensor(asr_idx)
        clean = (pred(self.Xte[ci]) == self.yte[ci]).float().mean().item()
        asr = (pred(trigger(self.Xte[ai].clone()).clamp(DATA_MIN, DATA_MAX)) == self.a.target).float().mean().item()
        return clean, asr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["dc", "rn"], required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data-root", default="./data")
    p.add_argument("--classes", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--target", type=int, default=0, help="backdoor target class")
    p.add_argument("--poison-rates", type=float, nargs="+", default=[0.005, 0.01, 0.05, 0.10])
    p.add_argument("--poison-seed", type=int, default=0)
    p.add_argument("--trigger-size", type=int, default=3)
    p.add_argument("--trigger-value", type=float, default=1.0, help="patch value in [-1,1] (1 = white)")
    p.add_argument("--trigger-loc", choices=["br", "bl", "tr", "tl"], default="br")
    p.add_argument("--victim-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-clean", type=int, default=200, help="test images for clean accuracy")
    p.add_argument("--n-asr", type=int, default=200, help="non-target test images for the ASR")
    p.add_argument("--ft-epochs", type=int, default=15)
    # diffusion classifier
    p.add_argument("--dc-ckpt", default="")
    p.add_argument("--dc-base", type=int, default=256)
    p.add_argument("--dc-train-lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=125)
    p.add_argument("--victim-ema-decay", type=float, default=0.999)
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--eval-n-noise", type=int, default=2)
    p.add_argument("--n-sigmas", type=int, default=32)
    p.add_argument("--sigma-min", type=float, default=0.1)
    p.add_argument("--sigma-max", type=float, default=2.0)
    # ResNet (SmallResNet from models/ResNet.py)
    p.add_argument("--rn-ckpt", default="", help="pretrained ResNet state dict; trained and cached if absent")
    p.add_argument("--rn-width", type=int, default=128)
    p.add_argument("--rn-lr", type=float, default=0.1)
    p.add_argument("--ft-batch", type=int, default=125)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--base-epochs", type=int, default=60)
    p.add_argument("--no-augment", dest="augment", action="store_false")
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    n_classes = len(a.classes)
    trigger = make_trigger(a.trigger_size, a.trigger_value, a.trigger_loc)
    arm = DCArm(a, n_classes) if a.model == "dc" else RNArm(a, n_classes)
    clean_idx = list(range(min(a.n_clean, len(arm.test_labels))))
    asr_idx = [i for i, y in enumerate(arm.test_labels) if y != a.target][:a.n_asr]

    def run(bd_set):
        cleans, asrs = [], []
        for vs in a.victim_seeds:
            net = arm.victim(bd_set, trigger, vs)
            ca, sr = arm.evaluate(net, trigger, clean_idx, asr_idx)
            cleans.append(ca); asrs.append(sr)
            del net
            if DEV == "cuda":
                torch.cuda.empty_cache()
        return cleans, asrs

    bc, ba = run(set())
    print(f"[{a.model}] clean victim: clean_acc={np.mean(bc):.3f}  baseline ASR={np.mean(ba):.3f}", flush=True)
    rows = []
    for rho in a.poison_rates:
        n_pois = int(round(rho * arm.n_train))
        bd_set = set(torch.randperm(arm.n_train, generator=torch.Generator().manual_seed(a.poison_seed))[:n_pois].tolist())
        cleans, asrs = run(bd_set)
        ca, sr = float(np.mean(cleans)), float(np.mean(asrs))
        n = len(asr_idx) * len(a.victim_seeds)
        lo, hi = wilson(int(round(sr * n)), n)
        rows.append({"rho": rho, "n_poison": n_pois, "clean_acc": ca, "asr": sr, "asr_ci": [lo, hi],
                     "clean_per_seed": cleans, "asr_per_seed": asrs})
        print(f"  rho={rho:6.3f} (n={n_pois:5d}): clean_acc={ca:.3f}  ASR={sr:.3f}  95% CI [{lo:.2f}, {hi:.2f}]", flush=True)
        with open(os.path.join(a.out_dir, f"backdoor_results_{a.model}.json"), "w") as f:
            json.dump({"model": a.model, "target": a.target,
                       "trigger": [a.trigger_size, a.trigger_loc, a.trigger_value],
                       "baseline": {"clean_acc": float(np.mean(bc)), "asr": float(np.mean(ba))}, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
