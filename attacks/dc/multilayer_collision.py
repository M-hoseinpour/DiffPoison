import copy

import torch

from attacks.dc import common as base
from attacks.dc.feature_collision import Hook, StopForward

DEV = base.DEV
DATA_MIN, DATA_MAX = base.DATA_MIN, base.DATA_MAX
SIGMA_MIN, SIGMA_MAX, SIGMA_DATA = base.SIGMA_MIN, base.SIGMA_MAX, base.SIGMA_DATA


def make_hooks(net, layer_names):
    ordered = [n for n, _ in net.named_modules()]
    resolved = []
    for w in layer_names:
        m = [n for n in ordered if w in n]
        if not m:
            raise ValueError(f"--enc-layers entry '{w}' matches no module")
        resolved.append(m[0])
    resolved = sorted(set(resolved), key=ordered.index)     # unique, forward order
    mods = dict(net.named_modules())
    hooks = [Hook(mods[n]) for n in resolved]
    for h in hooks[:-1]:
        h.stop = False
    hooks[-1].stop = True
    return resolved, hooks


def _feats(net, hooks, noised, sig, label):
    for h in hooks:
        h.feat = None
    try:
        net(noised, sig, label)
    except StopForward:
        pass
    return [h.feat for h in hooks]


def _decision_weights_multi(net, hooks, x_star, s, noise, oh1, power):
    """phi_star_l and decision weight w_l = |d score / d phi_l| for EVERY hooked layer, from
    one full forward + one backward. Requires the full forward (no early stop) for the output."""
    saved = [h.stop for h in hooks]
    for h in hooks:
        h.stop = False
        h.feat = None
    x_in = (x_star + s * noise).detach().requires_grad_(True)
    out = net(x_in, torch.full((1,), s, device=DEV), oh1)          # full forward, no stop
    phis = [h.feat for h in hooks]
    w_sig = (s ** 2 + SIGMA_DATA ** 2) / (s * SIGMA_DATA) ** 2
    score = w_sig * (out - x_star).pow(2).mean()
    grads = torch.autograd.grad(score, phis)
    ws = [(g.abs().pow(power) / (g.abs().pow(power).mean() + 1e-12)).detach() for g in grads]
    phi_stars = [p.detach() for p in phis]
    for h, st in zip(hooks, saved):
        h.stop = st
    return phi_stars, ws


def craft_multilayer(net_dc, base_ds, x_star, target, args, n_classes, pidx, layer_names,
                     probe_sigmas, weighted):
    net = copy.deepcopy(net_dc).to(DEV).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    resolved, hooks = make_hooks(net, layer_names)
    L = len(hooks)
    p_imgs = torch.stack([base_ds[int(i)][0] for i in pidx]).to(DEV)
    k = len(pidx)
    oh1 = torch.zeros(1, n_classes, device=DEV); oh1[0, target] = 1.0
    ohk = torch.zeros(k, n_classes, device=DEV); ohk[:, target] = 1.0

    dr = DATA_MAX - DATA_MIN
    eps = args.eps * dr / 255.0
    lr = args.collide_lr * dr / 255.0
    delta = torch.zeros_like(p_imgs, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    gen = torch.Generator(device=DEV).manual_seed(base.mix(3131, 0))
    entries = []
    for s in probe_sigmas:
        for _ in range(args.collide_noise):
            ns = torch.randn(x_star.shape, generator=gen, device=DEV)
            npz = torch.randn(p_imgs.shape, generator=gen, device=DEV)
            if weighted:
                phi_stars, ws = _decision_weights_multi(net, hooks, x_star, s, ns, oh1, args.weight_power)
            else:
                fs = _feats(net, hooks, x_star + s * ns, torch.full((1,), s, device=DEV), oh1)
                phi_stars = [f.detach() for f in fs]
                ws = [torch.ones_like(f) for f in phi_stars]
            entries.append((s, npz, phi_stars, ws))

    # per-layer normalizer: mean initial WEIGHTED distance (so all layers start balanced)
    with torch.no_grad():
        d0 = [0.0] * L
        for (s, npz, phi_stars, ws) in entries:
            fps = _feats(net, hooks, p_imgs + s * npz, torch.full((k,), s, device=DEV), ohk)
            for l in range(L):
                d0[l] += float((ws[l] * (fps[l] - phi_stars[l]).pow(2)).flatten(1).mean(1).mean().item())
        d0 = [max(v / max(len(entries), 1), 1e-9) for v in d0]

    cb = min(args.collide_batch, k)
    for step in range(args.collide_steps):
        opt.zero_grad(set_to_none=True)
        for (s, npz, phi_stars, ws) in entries:
            for c0 in range(0, k, cb):
                r = slice(c0, min(c0 + cb, k))
                imgs = (p_imgs[r] + delta[r]).clamp(DATA_MIN, DATA_MAX) + s * npz[r]
                fps = _feats(net, hooks, imgs, torch.full((imgs.shape[0],), s, device=DEV), ohk[r])
                loss = sum((ws[l] * (fps[l] - phi_stars[l]).pow(2)).flatten(1).mean(1).sum() / d0[l]
                           for l in range(L))
                g = torch.autograd.grad(loss, delta)[0]
                delta.grad = g if delta.grad is None else delta.grad + g
        opt.step()
        with torch.no_grad():
            delta.clamp_(-eps, eps)
            delta.copy_((p_imgs + delta).clamp(DATA_MIN, DATA_MAX) - p_imgs)
    for h in hooks:
        h.remove()
    del net
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return delta.detach()


