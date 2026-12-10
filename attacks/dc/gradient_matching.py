import argparse
import copy
import math
import os
import time

import numpy as np
import torch

from attacks.dc import common as base
from models.edm import load_dc


def _clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()

DEV = base.DEV
DATA_MIN, DATA_MAX = base.DATA_MIN, base.DATA_MAX
P_MEAN, P_STD, SIGMA_DATA = base.P_MEAN, base.P_STD, base.SIGMA_DATA
SIGMA_MIN, SIGMA_MAX = base.SIGMA_MIN, base.SIGMA_MAX

def _build_two_sided_poison(base_ds, target, true_class, k_target, k_true, n_classes):
    pidx_t = base.make_poison_plan(base_ds, k=k_target, target_class=target, seed=0)[0]
    parts = [torch.tensor(pidx_t, dtype=torch.long)]
    labels = [torch.full((len(pidx_t),), target, dtype=torch.long)]
    if k_true > 0:
        pidx_f = base.make_poison_plan(base_ds, k=k_true, target_class=true_class, seed=1)[0]
        parts.append(torch.tensor(pidx_f, dtype=torch.long))
        labels.append(torch.full((len(pidx_f),), true_class, dtype=torch.long))
    pidx = torch.cat(parts)
    lab = torch.cat(labels)
    onehot = torch.zeros(len(pidx), n_classes)
    onehot[torch.arange(len(pidx)), lab] = 1.0
    return pidx, onehot


def _score_class(net, x_star, class_id, sigmas, n_noise, eot_samples, n_classes, gen):
    """Differentiable diffusion-classifier score for one class (avg over EOT noise)."""
    device = x_star.device
    n_sigmas = len(sigmas)
    ishape = tuple(x_star.shape[1:])
    noise = torch.randn((eot_samples, n_noise, n_sigmas) + ishape, generator=gen, device=device)
    sigma_grid = sigmas.view(1, 1, n_sigmas, 1, 1, 1)
    noisy = (x_star.view(1, 1, 1, *ishape) + noise * sigma_grid).reshape(
        eot_samples * n_noise * n_sigmas, *ishape)
    sigma_batch = sigmas.view(1, 1, n_sigmas).expand(eot_samples, n_noise, n_sigmas).reshape(-1)
    labels = torch.zeros(len(noisy), n_classes, device=device)
    labels[:, class_id] = 1.0
    denoised = net(noisy, sigma_batch, labels)
    mse = (denoised - x_star.expand(len(noisy), *ishape)).square().flatten(1).mean(1)
    weights = ((sigmas.square() + SIGMA_DATA ** 2) / (sigmas * SIGMA_DATA).square()) \
        .view(1, 1, n_sigmas).expand(eot_samples, n_noise, n_sigmas).reshape(-1)
    return (mse * weights).mean()


def _dc_margin(net, x_star, target, true_class, sigmas, n_noise, eot_samples, n_classes, gen):
    return (_score_class(net, x_star, target, sigmas, n_noise, eot_samples, n_classes, gen)
            - _score_class(net, x_star, true_class, sigmas, n_noise, eot_samples, n_classes, gen))



def _flat_grad(loss, params, create_graph=False):
    grads = torch.autograd.grad(loss, params, create_graph=create_graph,
                                retain_graph=create_graph, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for g, p in zip(grads, params)])


def brew_gradmatch(dc, base_ds, x_star, target, true_class, sigmas, args, n_classes, record=None):
    net = copy.deepcopy(dc).to(DEV).eval()
    for p in net.parameters():
        p.requires_grad_(True)
    params = [p for p in net.parameters()]

    pidx, p_labels = _build_two_sided_poison(
        base_ds, target, true_class, args.k_target, args.k_true, n_classes)
    p_labels = p_labels.to(DEV)
    p_imgs = torch.stack([base_ds[int(i)][0] for i in pidx]).to(DEV)
    delta = torch.zeros_like(p_imgs, requires_grad=True)

    data_range = DATA_MAX - DATA_MIN
    eps = args.eps * data_range / 255.0
    outer_lr = args.dc_outer_lr * data_range / 255.0

    gt_gen = torch.Generator(device=DEV).manual_seed(base.mix(11_111, 0))
    margin0 = _dc_margin(net, x_star, target, true_class, sigmas,
                         args.n_noise, args.eot_samples, n_classes, gt_gen)
    gt = _flat_grad(margin0, params, create_graph=False).detach()
    gt_unit = gt / (gt.norm() + 1e-12)

    optimizer = torch.optim.Adam([delta], lr=outer_lr)
    gm_batch = min(args.gm_batch, len(pidx))
    fixed_perm = torch.randperm(
        len(pidx), generator=torch.Generator().manual_seed(base.mix(222, 0)))
    n_batches = max(1, math.ceil(len(pidx) / gm_batch))
    batches = [fixed_perm[i * gm_batch:(i + 1) * gm_batch] for i in range(n_batches)]

    for step in range(args.outer_steps):
        if step and args.outer_drop_period and step % args.outer_drop_period == 0:
            for group in optimizer.param_groups:
                group["lr"] *= 0.1

        bid = step % n_batches
        rows = batches[bid].to(DEV)
        imgs = (p_imgs[rows] + delta[rows]).clamp(DATA_MIN, DATA_MAX)
        gp = None
        for j in range(args.gm_noise):
            ngen = torch.Generator(device=DEV).manual_seed(base.mix(333, bid, j))
            gj = _flat_grad(base.edm_loss(net, imgs, p_labels[rows], ngen), params, create_graph=True)
            gp = gj if gp is None else gp + gj
        gp = gp / args.gm_noise
        cos = (gp @ gt_unit) / (gp.norm() + 1e-12)                # cos(g_p, g_t)
        objective = 1.0 - cos                                     # minimize -> align
        grad_delta = torch.autograd.grad(objective, delta)[0]     # 2nd-order through g_p

        optimizer.zero_grad(set_to_none=True)
        delta.grad = grad_delta
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(-eps, eps)
            delta.copy_((p_imgs + delta).clamp(DATA_MIN, DATA_MAX) - p_imgs)
            mean_linf = delta.flatten(1).abs().max(1).values.mean() * 255.0 / data_range

        if record is not None:
            record.append(float(cos.item()))

    del net
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return delta.detach(), pidx

def make_args(a):
    return argparse.Namespace(
        classes=a.classes, dc_base=a.dc_base,
        dc_outer_lr=a.outer_lr, outer_steps=a.outer_steps,
        outer_drop_period=a.outer_drop_period, dc_train_lr=a.dc_train_lr,
        batch_size=a.batch_size, adam_beta1=0.9, adam_beta2=0.999, adam_eps=1e-8,
        ft_epochs=a.ft_epochs, victim_ema_decay=0.999,
        n_sigmas=a.n_sigmas, n_noise=a.n_noise, eot_samples=a.eot_samples, eps=a.eps,
        k_target=a.k_target, k_true=a.k_true, gm_batch=a.gm_batch, gm_noise=a.gm_noise)


def run_one(a, model, base_ds, test, sigmas, n_classes, idx, save_align_path):
    x, y, _ = test[idx]
    x_star = x.unsqueeze(0).to(DEV)
    y_true = int(y)
    if a.target >= 0:
        target = a.target
    else:
        scores = base.class_scores(model, x_star, sigmas, make_args(a), n_classes)
        scores[y_true] = float("inf")
        target = int(scores.argmin().item())

    os.makedirs(a.out_dir, exist_ok=True)
    dpath = os.path.join(a.out_dir, f"delta_gm_idx{idx}_eps{a.eps:g}.pt")
    args = make_args(a)
    curve = []
    t_craft = None
    if a.eval_only and os.path.exists(dpath):
        blob = torch.load(dpath, map_location="cpu")
        delta, pidx = blob["delta"], blob["pidx"]
    else:
        _t = _clock()
        delta, pidx = brew_gradmatch(model, base_ds, x_star, target, y_true, sigmas,
                                     args, n_classes, record=curve)
        t_craft = _clock() - _t
        torch.save({"delta": delta.cpu(), "pidx": pidx, "target": target,
                    "true": y_true, "idx": idx, "eps": a.eps}, dpath)

    preds = base.victim_predict(
        model, base_ds, pidx, delta.to(DEV), x_star, 0, True, args, n_classes,
        eval_seeds=a.eval_seeds)

    hits = sum(1 for pr in preds if pr == target)
    flipped = hits * 2 > len(preds)
    split = 0 < hits < len(preds)
    if curve and save_align_path:
        with open(save_align_path, "w") as fh:
            fh.write("outer_step,cosine_alignment\n")
            for i, c in enumerate(curve):
                fh.write(f"{i},{c:.6f}\n")
    print(f"idx={idx} target={target} hits={hits}/{len(preds)} {'flip' if flipped else 'no flip'}")
    return {"idx": idx, "target": target, "y_true": y_true, "hits": hits,
            "n": len(preds), "flipped": flipped, "split": split, "t_craft": t_craft}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dc-ckpt", required=True, help=".pt from train.py or an NVlabs EDM .pkl")
    p.add_argument("--edm-repo", default="", help="clone of NVlabs/edm, needed only for .pkl checkpoints")
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--idx", type=int, default=3577)
    p.add_argument("--idxs", type=int, nargs="+", default=None,
                   help="run several images in one call (overrides --idx); aggregates flips + craft time")
    p.add_argument("--target", type=int, default=-1, help="target class; -1 = runner-up")
    p.add_argument("--classes", type=int, nargs="+", default=None, help="default: all classes")
    p.add_argument("--dc-base", type=int, default=64)
    p.add_argument("--k-target", type=int, default=500)
    p.add_argument("--k-true", type=int, default=500)
    p.add_argument("--gm-batch", type=int, default=512,
                   help="poison batch size for g_p; set >= k for a single batch")
    p.add_argument("--gm-noise", type=int, default=1, help="fixed EDM-noise draws to average g_p over")
    p.add_argument("--outer-steps", type=int, default=100)
    p.add_argument("--outer-lr", type=float, default=1.5)
    p.add_argument("--outer-drop-period", type=int, default=1000)
    p.add_argument("--dc-train-lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=125)
    p.add_argument("--ft-epochs", type=int, default=40)
    p.add_argument("--n-sigmas", type=int, default=32)
    p.add_argument("--n-noise", type=int, default=2)
    p.add_argument("--eot-samples", type=int, default=12)
    p.add_argument("--eps", type=float, default=16.0)
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out-dir", default="./runs/gradmatch")
    p.add_argument("--eval-only", action="store_true", help="load saved delta, skip crafting")
    p.add_argument("--save-align", default="", help="CSV path to dump the per-step cosine-alignment curve (for the appendix figure)")
    a = p.parse_args()

    if a.classes is None:
        a.classes = list(range(10 if a.dataset == "cifar10" else 100))
    n_classes = len(a.classes)
    model = load_dc(a.dc_ckpt, a.dc_base, a.edm_repo, DEV)

    base_ds = base.CIFAREDM(a.data_root, train=True, classes=a.classes, dataset=a.dataset)
    test = base.CIFAREDM(a.data_root, train=False, classes=a.classes, dataset=a.dataset)
    sigmas = torch.exp(torch.linspace(
        np.log(SIGMA_MIN), np.log(SIGMA_MAX), a.n_sigmas)).to(DEV)

    idx_list = a.idxs if a.idxs else [a.idx]
    multi = len(idx_list) > 1

    def align_path_for(idx):
        if not a.save_align:
            return ""
        if not multi:
            return a.save_align                                   # single image: use as given
        root, ext = os.path.splitext(a.save_align)               # multi: suffix idx so runs don't overwrite
        return f"{root}_idx{idx}{ext or '.csv'}"

    rows = [run_one(a, model, base_ds, test, sigmas, n_classes, idx, align_path_for(idx))
            for idx in idx_list]

    n_flip = sum(1 for r in rows if r["flipped"])
    tot_hits = sum(r["hits"] for r in rows)
    tot_votes = sum(r["n"] for r in rows)
    print(f"flipped {n_flip}/{len(rows)} images, votes {tot_hits}/{tot_votes}")
    tc = [r["t_craft"] for r in rows if r["t_craft"] is not None]
    if tc:
        print(f"craft time per image: {np.mean(tc):.1f} +/- {np.std(tc):.1f}s")


if __name__ == "__main__":
    main()
