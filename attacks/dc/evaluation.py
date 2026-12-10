import argparse
import copy
from collections import Counter

import numpy as np
import torch

from attacks.dc import common as base
from attacks.dc.feature_collision import Hook, _feat, craft

DEV = base.DEV
DATA_MIN, DATA_MAX = base.DATA_MIN, base.DATA_MAX
SIGMA_MIN, SIGMA_MAX, SIGMA_DATA = base.SIGMA_MIN, base.SIGMA_MAX, base.SIGMA_DATA

def resolve_layer(net, want):
    names = [n for n, _ in net.named_modules()]
    if want in names:
        return want
    matches = [n for n in names if want in n]
    if not matches:
        raise ValueError(f"--enc-layer '{want}' matches no module")
    return matches[0]


def shared_scores(net, x_star, sigmas, args, n_classes, seed):
    """Score every class on the SAME noised draws (noise shared across classes) so argmin
    (vote) and the score gap are mutually consistent   matches a shared-noise DiffusionClassifier."""
    n_sig = len(sigmas)
    img_shape = tuple(x_star.shape[1:])
    gen = torch.Generator(device=DEV).manual_seed(seed)
    weights = (sigmas.square() + SIGMA_DATA ** 2) / (sigmas * SIGMA_DATA).square()
    noise = torch.randn((args.n_noise, n_sig) + img_shape, generator=gen, device=DEV, dtype=x_star.dtype)
    sig = sigmas.view(1, n_sig, 1, 1, 1)
    noisy = (x_star.view(1, 1, *img_shape) + noise * sig).reshape(args.n_noise * n_sig, *img_shape)
    sig_batch = sigmas.view(1, n_sig).expand(args.n_noise, n_sig).reshape(-1)
    wv = weights.view(1, n_sig).expand(args.n_noise, n_sig).reshape(-1)
    scores = torch.zeros(n_classes, device=DEV)
    with torch.no_grad():
        for c in range(n_classes):
            labels = torch.zeros(len(noisy), n_classes, device=DEV, dtype=x_star.dtype)
            labels[:, c] = 1.0
            den = net(noisy, sig_batch, labels)
            mse = (den - x_star.expand(len(noisy), *img_shape)).square().flatten(1).mean(1)
            scores[c] = (mse * wv).mean()
    return scores


def _vote(net, x_star, sigmas, args, n_classes, seeds):
    return [int(shared_scores(net, x_star, sigmas, args, n_classes, s).argmin().item()) for s in seeds]


def _majority(preds):
    return Counter(preds).most_common(1)[0][0]


def select_closest_shared(net, base_ds, cand, x_star, target, n_classes, enc_name,
                          sel_sigma, chunk, k, n_draws, seed):
    hook = Hook(dict(net.named_modules())[enc_name])
    oh1 = torch.zeros(1, n_classes, device=DEV); oh1[0, target] = 1.0
    gen = torch.Generator(device=DEV).manual_seed(seed)
    dists = torch.zeros(len(cand), device=DEV)
    with torch.no_grad():
        for _d in range(n_draws):
            ns = torch.randn(x_star.shape, generator=gen, device=DEV)     # ONE pattern, shared
            f_star = _feat(net, hook, x_star + sel_sigma * ns,
                           torch.full((1,), sel_sigma, device=DEV), oh1)
            for c0 in range(0, len(cand), chunk):
                ids = cand[c0:c0 + chunk]
                imgs = torch.stack([base_ds[i][0] for i in ids]).to(DEV)
                oh = torch.zeros(len(imgs), n_classes, device=DEV); oh[:, target] = 1.0
                fp = _feat(net, hook, imgs + sel_sigma * ns,               # SAME ns (broadcast)
                           torch.full((len(imgs),), sel_sigma, device=DEV), oh)
                dists[c0:c0 + len(ids)] += (fp - f_star).pow(2).flatten(1).mean(1)
    hook.remove()
    order = torch.argsort(dists).cpu().tolist()
    return [cand[o] for o in order[:k]]


def train_victim(model, base_ds, pidx, delta, poisoned, seed, args, n_classes):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = copy.deepcopy(model).to(DEV).train()
    opt = torch.optim.Adam(net.parameters(), lr=args.dc_train_lr,
                           betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_eps)
    loss_fn = base.EDMLoss(base.P_MEAN, base.P_STD, SIGMA_DATA)
    names, ema = base.ema_init(net)
    if poisoned:
        lookup = base.lookup(len(base_ds), pidx)
        p_imgs = torch.stack([base_ds[int(i)][0] for i in pidx]).to(DEV)
    for epoch in range(args.ft_epochs):
        order = torch.randperm(len(base_ds), generator=g)
        for start in range(0, len(base_ds), args.batch_size):
            ids = order[start:start + args.batch_size]
            x, y = base.batch(base_ds, ids, n_classes)
            if poisoned:
                rows_cpu = lookup[ids.cpu()]; mask_cpu = rows_cpu >= 0
                if mask_cpu.any():
                    rows = rows_cpu[mask_cpu].to(DEV); mask = mask_cpu.to(DEV)
                    x[mask] = (p_imgs[rows] + delta[rows]).clamp(DATA_MIN, DATA_MAX)
            opt.zero_grad(set_to_none=True)
            loss_fn(net, x, y).backward()
            opt.step()
            base.ema_update(net, names, ema, args.victim_ema_decay)
    net.load_state_dict(ema); net.eval()
    return net


def eligible_seeds(model, base_ds, x_star, y_true, sigmas, args, a, n_classes):
    keep = []
    for vs in a.victim_seeds:
        clean = train_victim(model, base_ds, None, None, False, vs, args, n_classes)
        ok = _majority(_vote(clean, x_star, sigmas, args, n_classes, a.eval_seeds)) == y_true
        del clean
        if DEV == "cuda":
            torch.cuda.empty_cache()
        if ok:
            keep.append(vs)
    return keep


def attack_over_seeds(model, base_ds, pidx, delta, x_star, target, y_true, sigmas, args, a, n_classes, seeds):
    """Train the POISONED victim for each eligible seed, pool votes and gap (consistent scorer)."""
    hits, tot, gaps = 0, 0, []
    for vs in seeds:
        pois = train_victim(model, base_ds, pidx, delta, True, vs, args, n_classes)
        for s in a.eval_seeds:
            sc = shared_scores(pois, x_star, sigmas, args, n_classes, s)
            hits += int(sc.argmin().item() == target); tot += 1
            gaps.append(float(sc[target] - sc[y_true]))
        del pois
        if DEV == "cuda":
            torch.cuda.empty_cache()
    return hits, tot, (float(np.mean(gaps)) if gaps else float("nan"))


def pick_eligible(model, test, sigmas, args, n_classes, n_images, eval_seeds, seed, cap=8000):
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(test), generator=g).tolist()
    picked, scanned = [], 0
    for idx in order:
        if scanned >= cap or len(picked) >= n_images:
            break
        scanned += 1
        x, y, _ = test[idx]
        xs = x.unsqueeze(0).to(DEV)
        if _majority(_vote(model, xs, sigmas, args, n_classes, eval_seeds)) == int(y):
            picked.append(idx)
    return picked




def make_args(a):
    return argparse.Namespace(
        classes=a.classes, dc_base=a.dc_base, dc_train_lr=a.dc_train_lr,
        batch_size=a.batch_size, adam_beta1=a.victim_beta1, adam_beta2=a.victim_beta2, adam_eps=1e-8,
        ft_epochs=a.ft_epochs, victim_ema_decay=a.victim_ema_decay,
        n_sigmas=a.n_sigmas, n_noise=a.n_noise, eps=a.eps,
        collide_batch=a.collide_batch, collide_lr=a.collide_lr,
        collide_steps=a.collide_steps, collide_noise=a.collide_noise,
        weight_power=a.weight_power)


