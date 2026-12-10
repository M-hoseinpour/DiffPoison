"""White-box error-maximizing indiscriminate poison on the diffusion classifier (Table 3).

The DC analogue of attacks.resnet.indiscriminate: PGD sign steps on a per-image delta, with the DC's
class scores as negative logits. The objective is a margin on the scores (a softmax CE saturates):
  targeted   : score[(y + 1) % C] - min over the other classes   (drive the permuted label to the argmin)
  untargeted : best non-true score - score[y]                    (unseat the true class)
Pass 1 scores every class without gradients and fixes the noise; pass 2 back-propagates only through
the two classes in the margin.

The poison is saved as a [-1,1]-space delta in CIFAREDM order; train a fresh DC on it with
  python train.py --poison dc_poison_delta.pt --warmup-kimg 200 --grad-clip 1.0 --lr 3e-4 ...
"""
import argparse

import numpy as np
import torch

from data import CIFAREDM
from models.edm import load_dc

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIGMA_DATA = 0.5


def onehot_rows(class_vec, label_dim):
    oh = torch.zeros(class_vec.shape[0], label_dim, device=class_vec.device)
    oh[torch.arange(class_vec.shape[0], device=class_vec.device), class_vec] = 1.0
    return oh


def craft(net, X, Y, classes, a):
    N, K, label_dim = X.shape[0], len(classes), net.label_dim
    sigmas = torch.exp(torch.linspace(np.log(a.sigma_min), np.log(a.sigma_max), a.n_sigmas)).to(DEV)
    ws = (sigmas ** 2 + SIGMA_DATA ** 2) / (sigmas * SIGMA_DATA) ** 2
    W = float(ws.sum()) * a.n_noise
    eps_img = (a.eps / 255.0) * 2.0                      # [-1,1]-space L_inf bound
    step = eps_img * a.tau
    col = {cid: i for i, cid in enumerate(classes)}
    cls = torch.tensor(classes, device=DEV)

    best_delta, best_obj = None, float("inf")
    for trial in range(a.restarts):
        g = torch.Generator(device=DEV).manual_seed(a.seed + 1000 * trial)
        delta = (torch.rand(X.shape, generator=g, device=DEV) * 2 - 1) * eps_img
        for it in range(a.craft_iters):
            obj_sum, nb = 0.0, 0
            for s0 in range(0, N, a.pbatch):
                idx = slice(s0, min(s0 + a.pbatch, N))
                Xb, Yb = X[idx], Y[idx]
                d = delta[idx].detach().clone().requires_grad_(True)
                x = Xb + d
                B = x.shape[0]
                rows = torch.arange(B, device=DEV)

                # pass 1: all class scores [B, K] without gradients; fix the noise draws
                noises = []
                with torch.no_grad():
                    scores = torch.zeros(B, K, device=DEV)
                    for si in range(a.n_sigmas):
                        sb = sigmas[si].repeat(B)
                        draws = [torch.randn(x.shape, generator=g, device=DEV) * sigmas[si] for _ in range(a.n_noise)]
                        noises.append(draws)
                        for nz in draws:
                            for ci, cid in enumerate(classes):
                                D = net(x + nz, sb, onehot_rows(torch.full((B,), cid, device=DEV), label_dim))
                                scores[:, ci] += float(ws[si]) * ((D - x) ** 2).flatten(1).mean(1)
                    scores /= W
                    true_col = torch.tensor([col[int(c)] for c in Yb], device=DEV)
                    if a.recipe == "targeted":
                        lo_id = (Yb + 1) % K                         # class to drive to the lowest score
                        lo_col = torch.tensor([col[int(c)] for c in lo_id], device=DEV)
                        masked = scores.clone(); masked[rows, lo_col] = float("inf")
                        margin = scores[rows, lo_col] - scores[rows, masked.argmin(1)]
                    else:
                        masked = scores.clone(); masked[rows, true_col] = float("inf")
                        rival_col = masked.argmin(1)
                        lo_id = cls[rival_col]
                        margin = scores[rows, rival_col] - scores[rows, true_col]
                    obj_sum += float(margin.mean()); nb += 1

                # pass 2: gradient of score[lo] - score[true] through the same noise
                for si in range(a.n_sigmas):
                    sb = sigmas[si].repeat(B)
                    w = float(ws[si]) / W
                    for nz in noises[si]:
                        D_lo = net(x + nz, sb, onehot_rows(lo_id, label_dim))
                        (w * ((D_lo - x) ** 2).flatten(1).mean(1)).sum().backward()
                        D_hi = net(x + nz, sb, onehot_rows(Yb, label_dim))
                        (-w * ((D_hi - x) ** 2).flatten(1).mean(1)).sum().backward()

                with torch.no_grad():
                    dstep = (d - d.grad.sign() * step).clamp(-eps_img, eps_img)
                    delta[idx] = torch.max(torch.min(dstep, 1 - Xb), -1 - Xb)   # valid [-1,1] image
            mean_obj = obj_sum / max(nb, 1)
            if it % max(a.craft_iters // 5, 1) == 0 or it == a.craft_iters - 1:
                print(f"  [trial {trial}] iter {it:3d}/{a.craft_iters} mean margin={mean_obj:+.4f}", flush=True)
        if mean_obj < best_obj:
            best_obj, best_delta = mean_obj, delta.clone()
    return best_delta, best_obj


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dc-ckpt", required=True)
    p.add_argument("--dc-base", type=int, default=128)
    p.add_argument("--data-root", default="./data")
    p.add_argument("--classes", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--recipe", choices=("targeted", "untargeted"), default="targeted")
    p.add_argument("--eps", type=float, default=8.0, help="L_inf bound /255 in pixel space")
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--craft-iters", type=int, default=60)
    p.add_argument("--restarts", type=int, default=1)
    p.add_argument("--pbatch", type=int, default=128)
    p.add_argument("--n-sigmas", type=int, default=16)
    p.add_argument("--n-noise", type=int, default=1)
    p.add_argument("--sigma-min", type=float, default=0.1)
    p.add_argument("--sigma-max", type=float, default=2.0)
    p.add_argument("--subset", type=int, default=0, help="craft only the first N images (smoke test)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="dc_poison_delta.pt")
    a = p.parse_args(argv)

    torch.manual_seed(a.seed)
    net = load_dc(a.dc_ckpt, a.dc_base, device=DEV)
    for prm in net.parameters():
        prm.requires_grad_(False)
    ds = CIFAREDM(root=a.data_root, train=True, classes=a.classes)
    X = torch.stack([ds[i][0] for i in range(len(ds))]).to(DEV)
    Y = torch.tensor([ds[i][1] for i in range(len(ds))], dtype=torch.long, device=DEV)
    if a.subset:
        X, Y = X[:a.subset], Y[:a.subset]

    delta, obj = craft(net, X, Y, a.classes, a)
    torch.save({"delta": delta.cpu(), "classes": a.classes, "recipe": a.recipe, "eps_pixel_255": a.eps,
                "final_mean_margin": obj}, a.out)
    print(f"final mean margin {obj:+.4f} (negative = the poison flips the DC's own prediction); saved {a.out}")


if __name__ == "__main__":
    main()
