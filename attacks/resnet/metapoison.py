import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from attacks.resnet import common as H

DEV = H.DEV


def _meta_target_loss(net, buffers, p_x, p_y, x_star, target, nadapt, inner_lr, inner_clip=1.0):
    params = {n: p.detach().clone().requires_grad_(True) for n, p in net.named_parameters()}
    for _ in range(nadapt):
        out = functional_call(net, (params, buffers), (p_x,))
        ploss = F.cross_entropy(out, p_y)
        grads = torch.autograd.grad(ploss, list(params.values()), create_graph=True)
        if inner_clip and inner_clip > 0:
            gnorm = torch.sqrt(sum((g * g).sum() for g in grads) + 1e-12)
            scale = torch.clamp(inner_clip / gnorm, max=1.0)
            grads = [g * scale for g in grads]
        params = {n: p - inner_lr * g for (n, p), g in zip(params.items(), grads)}
    tout = functional_call(net, (params, buffers), (x_star,))
    return F.cross_entropy(tout, torch.tensor([target], device=x_star.device))


def _advance_surrogate(net, X, y, pidx, delta, lo, hi, steps, lr, batch, gen):
    net.train()
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    Xp = X.clone()
    Xp[pidx] = (X[pidx] + delta.detach().cpu()).clamp(lo, hi)
    N = X.shape[0]
    for _ in range(steps):
        ids = torch.randint(0, N, (batch,), generator=gen)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(Xp[ids].to(DEV)), y[ids].to(DEV)).backward()
        opt.step()
    net.eval()


def craft_metapoison(nets, X, y, pidx, x_star, target, eps_pix, outer_steps, outer_lr_pix,
                     nadapt, inner_lr, lo, hi, pbatch=128, clean_batch=128,
                     retrain_every=10, retrain_steps=20, retrain_lr=0.01, inner_clip=1.0, seed=0):
    nets = [n.to(DEV).eval() for n in nets]
    single = len(nets) == 1
    scale = (hi - lo) / 255.0
    eps, lr = eps_pix * scale, outer_lr_pix * scale
    p_imgs = X[pidx].to(DEV)
    npois = len(pidx)
    delta = torch.zeros_like(p_imgs, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    gen = torch.Generator().manual_seed(seed)
    rgen = torch.Generator().manual_seed(seed + 1)
    cgen = np.random.default_rng(seed + 2)
    for step in range(outer_steps):
        if single and retrain_every > 0 and step > 0 and step % retrain_every == 0:
            _advance_surrogate(nets[0], X, y, pidx, delta, lo, hi, retrain_steps, retrain_lr, 128, rgen)
        pids = torch.randperm(npois, generator=gen)[:pbatch]
        cids = cgen.choice(len(X), size=min(clean_batch, len(X)), replace=False)
        p_part = (p_imgs[pids] + delta[pids]).clamp(lo, hi)
        c_part = X[cids].to(DEV)
        b_x = torch.cat([p_part, c_part], 0)
        b_y = torch.cat([torch.full((len(pids),), target, dtype=torch.long, device=DEV),
                         y[cids].to(DEV).long()], 0)
        tloss = 0.0
        for net in nets:
            buffers = {n: b.detach() for n, b in net.named_buffers()}
            tloss = tloss + _meta_target_loss(net, buffers, b_x, b_y, x_star, target, nadapt, inner_lr, inner_clip)
        tloss = tloss / len(nets)
        gd = torch.autograd.grad(tloss, delta)[0]
        opt.zero_grad(set_to_none=True)
        delta.grad = gd.sign()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-eps, eps)
            delta.copy_((p_imgs + delta).clamp(lo, hi) - p_imgs)
    return delta.detach()


def make_staggered_ckpts(n_classes, X, y, Xte, yte, epochs, ckpt_epochs, lr, batch, prefix, seed=0):

    net = H.ResNet18(n_classes).to(DEV)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed); N = X.shape[0]
    saved = []
    want = set(ckpt_epochs)
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(N, generator=g)
        for s in range(0, N, batch):
            ids = perm[s:s + batch]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(H.augment(X[ids], g).to(DEV)), y[ids].to(DEV)).backward()
            opt.step()
        sched.step()
        acc = H.evaluate(net, Xte, yte)
        if ep in want:
            path = f"{prefix}_ep{ep}.pt"
            torch.save(net.state_dict(), path)
            saved.append((path, acc))
    return [p for p, _ in saved]
