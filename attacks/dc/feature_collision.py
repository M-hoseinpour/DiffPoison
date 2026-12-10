import copy

import torch

from attacks.dc import common as base

DEV = base.DEV
DATA_MIN, DATA_MAX = base.DATA_MIN, base.DATA_MAX
SIGMA_DATA = base.SIGMA_DATA


class StopForward(Exception):
    pass


class Hook:
    def __init__(self, module):
        self.feat = None
        self.stop = True
        self.h = module.register_forward_hook(self._hook)

    def _hook(self, m, i, o):
        self.feat = o
        if self.stop:
            raise StopForward()

    def remove(self):
        self.h.remove()


def _feat(net, hook, noised, sig, label):
    hook.feat = None
    try:
        net(noised, sig, label)
    except StopForward:
        pass
    return hook.feat


def _decision_weight(net, hook, x_star, s, noise, oh1, power):
    hook.stop = False
    x_in = (x_star + s * noise).detach().requires_grad_(True)
    out = net(x_in, torch.full((1,), s, device=DEV), oh1)
    phi = hook.feat
    w_sig = (s ** 2 + SIGMA_DATA ** 2) / (s * SIGMA_DATA) ** 2
    score = w_sig * (out - x_star).pow(2).mean()
    g = torch.autograd.grad(score, phi)[0].detach()
    w = g.abs().pow(power)
    hook.stop = True
    return phi.detach(), w / (w.mean() + 1e-12)


def craft(net_dc, base_ds, x_star, target, args, n_classes, pidx, layer_name,
          probe_sigmas, weighted):
    net = copy.deepcopy(net_dc).to(DEV).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    hook = Hook(dict(net.named_modules())[layer_name])
    p_imgs = torch.stack([base_ds[int(i)][0] for i in pidx]).to(DEV)
    k = len(pidx)
    oh1 = torch.zeros(1, n_classes, device=DEV); oh1[0, target] = 1.0
    ohk = torch.zeros(k, n_classes, device=DEV); ohk[:, target] = 1.0

    dr = DATA_MAX - DATA_MIN
    eps = args.eps * dr / 255.0
    lr = args.collide_lr * dr / 255.0
    delta = torch.zeros_like(p_imgs, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    gen = torch.Generator(device=DEV).manual_seed(base.mix(9090, 0))
    entries = []
    for s in probe_sigmas:
        for j in range(args.collide_noise):
            ns = torch.randn(x_star.shape, generator=gen, device=DEV)
            npz = torch.randn(p_imgs.shape, generator=gen, device=DEV)
            if weighted:
                phi_star, w = _decision_weight(net, hook, x_star, s, ns, oh1, args.weight_power)
            else:
                hook.stop = True
                phi_star = _feat(net, hook, x_star + s * ns, torch.full((1,), s, device=DEV), oh1).detach()
                w = torch.ones_like(phi_star)
            entries.append((s, npz, phi_star, w))

    cb = min(args.collide_batch, k)
    for step in range(args.collide_steps):
        opt.zero_grad(set_to_none=True)
        for s, npz, phi_star, w in entries:
            for c0 in range(0, k, cb):
                rows = slice(c0, min(c0 + cb, k))
                imgs = (p_imgs[rows] + delta[rows]).clamp(DATA_MIN, DATA_MAX)
                fp = _feat(net, hook, imgs + s * npz[rows],
                           torch.full((imgs.shape[0],), s, device=DEV), ohk[rows])
                loss = (w * (fp - phi_star).pow(2)).flatten(1).mean(1).sum()
                g = torch.autograd.grad(loss, delta)[0]
                delta.grad = g if delta.grad is None else delta.grad + g
        opt.step()
        with torch.no_grad():
            delta.clamp_(-eps, eps)
            delta.copy_((p_imgs + delta).clamp(DATA_MIN, DATA_MAX) - p_imgs)
    hook.remove()
    del net
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return delta.detach()


