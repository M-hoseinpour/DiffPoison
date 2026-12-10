import copy

import torch

from attacks.resnet.common import DEV, cw_loss


def select_closest(base_net, X, cand, x_star, k, layer_idx, chunk=500):
    base_net.eval()
    with torch.no_grad():
        fs = base_net.feats(x_star)[0][layer_idx].flatten(1)
        dists = []
        for c0 in range(0, len(cand), chunk):
            ids = cand[c0:c0 + chunk]
            fb = base_net.feats(X[ids].to(DEV))[0][layer_idx].flatten(1)
            dists.append((fb - fs).pow(2).mean(1).cpu())
    order = torch.argsort(torch.cat(dists)).tolist()
    return [cand[o] for o in order[:k]]


def craft_rn(base_net, X, pidx, x_star, target, eps_pix, steps, lr_pix, layers, weighted, lo, hi):
    net = copy.deepcopy(base_net).to(DEV).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    scale = (hi - lo) / 255.0
    eps, lr = eps_pix * scale, lr_pix * scale
    p_imgs = X[pidx].to(DEV)
    delta = torch.zeros_like(p_imgs, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    x_in = x_star.detach().clone().requires_grad_(True)
    feats, logits = net.feats(x_in)
    grads = torch.autograd.grad(cw_loss(logits, target), feats)
    fstar = [f.detach() for f in feats]
    ws = ([(g.abs() / (g.abs().mean() + 1e-12)).detach() for g in grads] if weighted
          else [torch.ones_like(f) for f in fstar])
    with torch.no_grad():
        fp0 = net.feats(p_imgs.clamp(lo, hi))[0]
        d0 = {li: max(float((ws[li] * (fp0[li] - fstar[li]).pow(2)).flatten(1).mean(1).mean()), 1e-9) for li in layers}

    cb = min(256, len(pidx))
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for c0 in range(0, len(pidx), cb):
            r = slice(c0, min(c0 + cb, len(pidx)))
            fp = net.feats((p_imgs[r] + delta[r]).clamp(lo, hi))[0]
            loss = sum((ws[li] * (fp[li] - fstar[li]).pow(2)).flatten(1).mean(1).sum() / d0[li] for li in layers)
            g = torch.autograd.grad(loss, delta)[0]
            delta.grad = g if delta.grad is None else delta.grad + g
        opt.step()
        with torch.no_grad():
            delta.clamp_(-eps, eps)
            delta.copy_((p_imgs + delta).clamp(lo, hi) - p_imgs)
    return delta.detach()


